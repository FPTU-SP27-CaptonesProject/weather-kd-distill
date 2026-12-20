"""Student dataset: letterboxed image + GT + per-teacher cached detections + weather + reliability + targets.

Cached-target augmentation policy (protocol v4): the only online transforms are the deterministic letterbox
and a horizontal flip that is applied *identically* to the GT boxes and to every cached teacher box.  No
Mosaic / MixUp / crop / perspective / photometric weather, and no weather synthesis of any kind: fog-ablation
variants are separate offline manifests produced by Module 1 (``student_train_fog_{none,random,depth}``).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from wkd_data.caches import DetectionCache
from wkd_data.constants import WEATHER_LABELS
from wkd_data.metrics import box_iou
from wkd_data.preprocess import boxes_to_letterbox, letterbox
from wkd_data.reader import DataRelease

from .gate import lambda_target

ALLOWED_AUGMENTATIONS = {"hflip"}
FOG_VARIANT_MANIFESTS = {"depth": "student_train", "random": "student_train_fog_random",
                         "none": "student_train_fog_none",
                         "box_depth": "student_train"}   # data-v6: box-aware fog, the only variant (no F0-F2)
NOMIX_MANIFEST = "student_train_nomix"   # E0: student_train without rain+fog / snow+fog assets


def train_manifest_for(dcfg: dict) -> str:
    """Training manifest selected by ``distill.fog_variant`` and ``distill.mixed_weather`` (offline, Module 1)."""
    variant = dcfg.get("fog_variant", "depth")
    if variant not in FOG_VARIANT_MANIFESTS:
        raise ValueError(f"distill.fog_variant must be one of {sorted(FOG_VARIANT_MANIFESTS)}")
    if not dcfg.get("mixed_weather", True):
        if variant == "box_depth":
            raise ValueError("data-v6 has no synthetic mixed weather: E0 is merged into E1 (mixed_weather must be true)")
        if variant != "depth":
            raise ValueError("distill.mixed_weather=false (E0) is only defined for fog_variant=depth")
        return NOMIX_MANIFEST
    return FOG_VARIANT_MANIFESTS[variant]


def check_augmentations(aug: dict | None) -> dict:
    aug = dict(aug or {})
    bad = sorted(set(aug) - ALLOWED_AUGMENTATIONS)
    if bad:
        raise ValueError(f"augmentations {bad} are not allowed with cached teacher targets (allowed: hflip)")
    return aug


def hflip_boxes(boxes: np.ndarray, width: float) -> np.ndarray:
    """Mirror xyxy boxes inside an image of the given width."""
    out = boxes[:, [2, 1, 0, 3]].copy()
    out[:, [0, 2]] = width - out[:, [0, 2]]
    return out


def teacher_utility(det: dict, gt_boxes, gt_labels, conf: float, iou_thr: float = 0.5) -> float:
    """F1@IoU0.5 of a teacher's confident detections against this image's GT (1.0 if both empty)."""
    keep = det["scores"] >= conf
    pb, pl, ps = det["boxes"][keep], det["labels"][keep], det["scores"][keep]
    gb = np.asarray(gt_boxes, np.float64).reshape(-1, 4)
    gl = np.asarray(gt_labels, np.int64).reshape(-1)
    if len(gb) == 0 and len(pb) == 0:
        return 1.0
    if len(gb) == 0 or len(pb) == 0:
        return 0.0
    iou = box_iou(pb, gb)
    iou[pl[:, None] != gl[None, :]] = 0
    taken = np.zeros(len(gb), bool)
    tp = 0
    for i in np.argsort(-ps, kind="mergesort"):
        row = np.where(taken, -1, iou[i])
        j = int(row.argmax())
        if row[j] >= iou_thr:
            taken[j] = True
            tp += 1
    return 2 * tp / (len(pb) + len(gb))


class StudentDataset(Dataset):
    def __init__(self, release: DataRelease, rows: list[dict], input_size: int, train: bool,
                 teacher_names: list[str] | None = None, teacher_caches: dict[str, DetectionCache] | None = None,
                 reliability: np.ndarray | None = None, weather: np.ndarray | None = None,
                 teacher_min_score: float = 0.05, utility_conf: float = 0.25, hflip: float = 0.5, seed: int = 0):
        self.release = release
        self.rows = rows
        self.size = int(input_size)
        self.train = train
        self.teachers = teacher_names or []
        self.caches = teacher_caches or {}
        self.k = len(self.teachers)
        self.reliability = reliability
        self.weather = weather
        self.min_score = teacher_min_score
        self.hflip = hflip if train else 0.0
        self.seed = seed
        self.epoch = 0
        self.pad = int(release.preprocessing.get("pad_value", 114))
        # per-image teacher utility vs GT (alpha supervision); geometry-invariant so computed once
        self.utility = np.zeros((len(rows), self.k), np.float32)
        for i, r in enumerate(rows):
            for k, t in enumerate(self.teachers):
                self.utility[i, k] = teacher_utility(self.caches[t].get(r["sample_id"]), r["boxes"], r["labels"],
                                                     utility_conf)
        # lambda_kd supervision: the best available teacher utility on this image (protocol v4)
        self.lam_t, self.lam_m = lambda_target(self.utility)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def _rng(self, i: int) -> np.random.Generator:
        return np.random.default_rng((self.seed, self.epoch, i))

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        rng = self._rng(i)
        img = self.release.load_image(row)
        lb, info = letterbox(img, self.size, self.pad)
        gt = boxes_to_letterbox(np.asarray(row["boxes"], np.float32).reshape(-1, 4), info)
        flip = bool(self.train and rng.uniform() < self.hflip)
        if flip:
            lb = lb[:, ::-1]
            gt = hflip_boxes(gt, self.size)
        x = lb.astype(np.float32) / 255.0
        sample = {
            "image": torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            "boxes": torch.from_numpy(gt.astype(np.float32)),
            "labels": torch.as_tensor(row["labels"], dtype=torch.long),
            "index": i,
            "flipped": flip,
            "meta": {"sample_id": row["sample_id"], "weather": row["weather"],
                     "weather_protocol": row.get("weather_protocol", row["weather"]), "is_synthetic": row["is_synthetic"]},
            "lambda_target": torch.tensor(self.lam_t[i]),
            "lambda_mask": torch.tensor(self.lam_m[i]),
        }
        if self.k:
            tdets = []
            for t in self.teachers:
                d = self.caches[t].get(row["sample_id"])
                keep = d["scores"] >= self.min_score
                tb = boxes_to_letterbox(d["boxes"][keep], info)
                if flip:
                    tb = hflip_boxes(tb, self.size)
                ok = (tb[:, 2] - tb[:, 0] > 1) & (tb[:, 3] - tb[:, 1] > 1)
                bq = d.get("box_quality")
                bq = np.ones(len(d["scores"]), np.float32) if bq is None else bq
                tdets.append({"boxes": torch.from_numpy(tb[ok].astype(np.float32)),
                              "probs": torch.from_numpy(d["probs"][keep][ok].astype(np.float32)),
                              "quality": torch.from_numpy(d["quality"][keep][ok].astype(np.float32)),
                              "box_quality": torch.from_numpy(bq[keep][ok].astype(np.float32))})
            sample["teachers"] = tdets
            sample["utility"] = torch.from_numpy(self.utility[i])
            sample["reliability"] = torch.from_numpy(self.reliability[i]) if self.reliability is not None \
                else torch.zeros(self.k, 1)
        w = self.weather[i] if self.weather is not None else np.zeros(len(WEATHER_LABELS), np.float32)
        sample["weather"] = torch.from_numpy(np.asarray(w, np.float32))
        return sample


def collate(batch: list[dict]) -> dict:
    out = {"image": torch.stack([b["image"] for b in batch]),
           "boxes": [b["boxes"] for b in batch], "labels": [b["labels"] for b in batch],
           "index": torch.as_tensor([b["index"] for b in batch]), "meta": [b["meta"] for b in batch],
           "weather": torch.stack([b["weather"] for b in batch]),
           "lambda_target": torch.stack([b["lambda_target"] for b in batch]),
           "lambda_mask": torch.stack([b["lambda_mask"] for b in batch])}
    if "teachers" in batch[0]:
        out["teachers"] = [b["teachers"] for b in batch]
        out["utility"] = torch.stack([b["utility"] for b in batch])
        out["reliability"] = torch.stack([b["reliability"] for b in batch])
    return out


def yolo_batch(images: torch.Tensor, boxes: list[torch.Tensor], labels: list[torch.Tensor]) -> dict:
    """GT in the Ultralytics loss format: batch_idx (N,), cls (N,1), bboxes (N,4) normalised xywh."""
    size = torch.tensor([images.shape[3], images.shape[2]] * 2, dtype=torch.float32, device=images.device)
    idx, cls, bb = [], [], []
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        if len(b) == 0:
            continue
        b = b.to(images.device).float()
        xywh = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
        bb.append(xywh / size)
        cls.append(lab.to(images.device).float().view(-1, 1))
        idx.append(torch.full((len(b),), float(i), device=images.device))
    if not bb:
        z = torch.zeros(0, device=images.device)
        return {"img": images, "batch_idx": z, "cls": z.view(0, 1), "bboxes": z.view(0, 4)}
    return {"img": images, "batch_idx": torch.cat(idx), "cls": torch.cat(cls), "bboxes": torch.cat(bb)}
