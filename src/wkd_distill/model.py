"""YOLO26 student adapter (protocol v4): ``yolo26s.pt`` primary student, ``yolo26n.pt`` capacity ablation.

The detector and its supervised loss are native Ultralytics (``DetectionModel`` + ``E2ELoss``: one-to-many and
one-to-one branches).  This module only exposes what response KD needs (decoded, differentiable outputs of both
branches) and the shared inference protocol ``yolo26-end2end-topk-v1``.  Deployment uses the student alone:
teachers, weather encoder and gate never take part in inference.
"""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from wkd_data.detect_protocol import (
    DETECTOR_FAMILY,
    INFERENCE_PROTOCOL,
    check_pretrained_weights,
    decode_branch,
    end2end_detections,
)

KD_BRANCHES = ("one2many", "one2one")


class IncompatibleCheckpointError(RuntimeError):
    pass


def is_yolo26(model) -> bool:
    head = model.model[-1]
    yaml_file = str((getattr(model, "yaml", {}) or {}).get("yaml_file", ""))
    return getattr(head, "one2one_cv2", None) is not None and "yolo26" in yaml_file.lower()


def _hyp(loss_gains: dict | None, epochs: int):
    from ultralytics.cfg import get_cfg

    gains = {"box": 7.5, "cls": 0.5, "dfl": 1.5, **(loss_gains or {})}
    return get_cfg(overrides={**gains, "epochs": int(epochs)})


class YoloStudent(nn.Module):
    """Thin wrapper around an Ultralytics YOLO26 ``DetectionModel`` with ``nc`` classes."""

    def __init__(self, det_model, arch: str, loss_gains: dict | None = None, epochs: int = 1):
        super().__init__()
        if not is_yolo26(det_model):
            raise IncompatibleCheckpointError(f"{arch} is not a YOLO26 end-to-end detector")
        self.det = det_model
        self.arch = arch
        self.det.args = _hyp(loss_gains, epochs)
        self.det.criterion = None

    # ------------------------------------------------------------------ properties
    @property
    def head(self):
        return self.det.model[-1]

    @property
    def strides(self) -> list[float]:
        return self.head.stride.tolist()

    @property
    def reg_max(self) -> int:
        return int(self.head.reg_max)

    @property
    def nc(self) -> int:
        return int(self.head.nc)

    # ------------------------------------------------------------------ training
    def forward(self, x: torch.Tensor) -> dict:
        """Raw branch dict {"one2many": {...}, "one2one": {...}} (train and eval mode)."""
        out = self.det(x)
        return out[1] if isinstance(out, (list, tuple)) else out

    def detection_loss(self, preds: dict, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Native YOLO26 loss; returns (per-image loss, detached [box, cls, dfl])."""
        if self.det.criterion is None:
            self.det.criterion = self.det.init_criterion()
        loss, items = self.det.criterion(preds, batch)
        bs = batch["img"].shape[0]
        items = torch.stack([v for v in items.values()]) if isinstance(items, dict) else items
        return loss.sum() / bs, items.detach()

    def ensure_criterion(self) -> None:
        if self.det.criterion is None:
            self.det.criterion = self.det.init_criterion()

    def end_epoch(self) -> None:
        """Advance the native one-to-many -> one-to-one loss schedule (as the Ultralytics trainer does)."""
        if self.det.criterion is not None and hasattr(self.det.criterion, "update"):
            self.det.criterion.update()

    def decoded(self, preds: dict, branch: str) -> dict:
        return decode_branch(preds[branch], self.strides, self.reg_max)

    # ------------------------------------------------------------------ inference (shared protocol)
    @torch.no_grad()
    def predict(self, x: torch.Tensor, conf_min: float = 0.05, max_det: int = 100) -> list[dict]:
        return end2end_detections(self.forward(x), self.strides, self.reg_max, conf_min, max_det)


def build_student(scfg: dict, num_classes: int, class_names: list[str], epochs: int = 1, smoke: bool = False) -> YoloStudent:
    """``student.arch``: yolo26s.pt / yolo26n.pt (pinned COCO-pretrained) or yolo26{n,s}.yaml (smoke only)."""
    from ultralytics.nn.tasks import DetectionModel

    arch = str(scfg["arch"])
    weights = check_pretrained_weights(arch, scfg.get("pretrained_weights_sha256"), smoke=smoke)
    if weights["random_init"]:
        det = DetectionModel(arch, nc=num_classes, verbose=False)
    else:
        from ultralytics import YOLO

        src = YOLO(weights["path"]).model
        det = DetectionModel(copy.deepcopy(src.yaml), nc=num_classes, verbose=False)
        det.load(src, verbose=False)  # transfers every tensor whose shape matches (backbone/neck/box branches)
    det.names = {i: c for i, c in enumerate(class_names)}
    model = YoloStudent(det, arch, scfg.get("loss_gains"), epochs)
    model.pretrained = weights
    return model


def save_student(path, model: YoloStudent, meta: dict) -> None:
    """Deployable checkpoint: the bare YOLO26 student (no teacher / encoder / gate)."""
    det = copy.deepcopy(model.det).cpu().float().eval()
    det.criterion = None
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": det, "train_args": {"imgsz": meta.get("input_size")},
                "wkd_meta": {**meta, "family": DETECTOR_FAMILY, "arch": model.arch,
                             "inference_protocol": INFERENCE_PROTOCOL}}, path)


def load_student(path, map_location="cpu") -> tuple[YoloStudent, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    meta = ck.get("wkd_meta") if isinstance(ck, dict) else None
    if meta is None or meta.get("family") != DETECTOR_FAMILY or meta.get("inference_protocol") != INFERENCE_PROTOCOL:
        raise IncompatibleCheckpointError(
            f"{path} is not a protocol-v4 YOLO26 student checkpoint (FCOS/MobileNet v1 checkpoints are rejected)")
    model = YoloStudent(ck["model"].float(), meta["arch"])
    return model.eval(), meta
