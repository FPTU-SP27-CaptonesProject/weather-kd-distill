"""Evaluation and efficiency benchmarking of a trained student (teacher-free inference)."""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import torch

from wkd_data.metrics import evaluate_grouped, flatten_metrics
from wkd_data.reader import DataRelease

from .model import YoloStudent, load_student
from .train import predict_rows, resolve_device


def evaluate_checkpoint(ckpt: str | Path, release: DataRelease, manifests: list[str], device: str = "auto",
                        limit: int | None = None, batch_size: int = 16, workers: int = 0,
                        pr_score_threshold: float = 0.25, save_preds: Path | None = None,
                        group_key: str = "weather_protocol") -> list[dict]:
    """Per manifest: overall metrics plus one group per protocol weather (benign / rain / fog / snow ...)."""
    dev = resolve_device(device)
    model, meta = load_student(ckpt)
    model.to(dev)
    if meta["class_map_version"] != release.class_map["version"]:
        raise RuntimeError("checkpoint class map does not match the data release")
    rows_out = []
    for name in manifests:
        rows = release.manifest(name, limit=limit)
        if not rows:
            continue
        preds = predict_rows(model, release, rows, meta["input_size"], dev, meta["decode"]["conf_min"],
                             meta["decode"]["max_det"], batch_size, workers)
        if save_preds is not None:
            save_preds.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_preds / f"{name}.npz", **_pack(preds))
        res = evaluate_grouped(rows, preds, release.num_classes, group_key=group_key, class_names=release.classes,
                               pr_score_threshold=pr_score_threshold)
        for group, m in res.items():
            rows_out.append({"manifest": name, "group": group, **flatten_metrics(m),
                             "per_class_recall": {k: v["recall_op"] for k, v in m["per_class"].items()}})
    return rows_out


def _pack(preds: dict[str, dict]) -> dict:
    ids = list(preds)
    counts = [len(preds[i]["scores"]) for i in ids]
    cat = lambda k, shape: np.concatenate([np.asarray(preds[i][k]).reshape(shape) for i in ids]) if ids else np.zeros(0)  # noqa: E731
    return {"sample_ids": np.array(ids), "offsets": np.concatenate([[0], np.cumsum(counts)]),
            "boxes": cat("boxes", (-1, 4)), "scores": cat("scores", (-1,)), "labels": cat("labels", (-1,))}


def model_size(model: torch.nn.Module) -> dict:
    """Parameters of the deployable student (the one-to-many branch is training-only but kept in the file)."""
    n = sum(p.numel() for p in model.parameters())
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return {"params": int(n), "params_M": n / 1e6, "size_mb_fp32": buf.getbuffer().nbytes / 2**20}


@torch.no_grad()
def benchmark(model: YoloStudent, input_size: int, device: str = "auto", batch: int = 1, warmup: int = 20,
              iters: int = 100, half: bool = False, include_postprocess: bool = True) -> dict:
    """Latency of the deployable student alone (forward + end-to-end top-k selection, no NMS), FPS, peak memory."""
    dev = resolve_device(device)
    model = model.to(dev).eval()
    use_half = half and dev.type == "cuda"
    if use_half:
        model = model.half()
    x = torch.rand(batch, 3, input_size, input_size, device=dev)
    x = x.half() if use_half else x

    def step():
        if include_postprocess:
            model.predict(x)
        else:
            model(x)

    for _ in range(warmup):
        step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    t = np.asarray(times)
    res = {"device": str(dev) if dev.type != "cuda" else torch.cuda.get_device_name(dev),
           "batch": batch, "input_size": input_size, "half": use_half, "includes_postprocess": include_postprocess,
           "latency_ms_mean": float(t.mean()), "latency_ms_p50": float(np.percentile(t, 50)),
           "latency_ms_p90": float(np.percentile(t, 90)), "fps": float(1000.0 * batch / t.mean()),
           "peak_memory_mb": (torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else None,
           "torch": torch.__version__, "threads": torch.get_num_threads()}
    if use_half:
        model.float()
    return res
