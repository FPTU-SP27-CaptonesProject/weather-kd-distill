"""Fixture teacher/weather artifacts in the REAL cache format, derived from GT with noise.

Used by the smoke test so that this repository can be verified without running
Repos 02/03.  The produced directories have exactly the layout of the uploaded
artifacts (release.json + caches) and are flagged as smoke artifacts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wkd_data.caches import CACHE_FORMAT_VERSION, save_detection_cache, save_reliability, save_weather_cache
from wkd_data.constants import PROTOCOL_VERSION, TEACHERS
from wkd_data.detect_protocol import DETECTOR_FAMILY, INFERENCE_PROTOCOL
from wkd_data.reader import DataRelease
from wkd_data.release import build_release, write_release
from wkd_data.utils import write_json

# how good each fake teacher is per protocol weather (detection keep-probability)
SKILL = {
    "T_benign": {"default": 0.5, "benign": 0.95},
    "T_rain": {"default": 0.5, "rain": 0.95, "rain+fog": 0.8},
    "T_fog": {"default": 0.5, "fog": 0.95, "rain+fog": 0.8, "snow+fog": 0.8},
    "T_snow": {"default": 0.5, "snow": 0.95, "snow+fog": 0.8},
}
FEATURES = ["mean_quality_top5", "log_num_confident", "mean_class_entropy", "cross_teacher_agreement", "has_confident",
            "mean_box_quality_top5"]


def _fake_dets(row: dict, skill: float, rng: np.random.Generator, nc: int) -> dict:
    boxes, labels, scores = [], [], []
    for b, c in zip(row["boxes"], row["labels"]):
        if rng.uniform() < skill:
            w, h = b[2] - b[0], b[3] - b[1]
            jit = rng.normal(0, 0.05, 4) * [w, h, w, h]
            boxes.append(np.clip(np.asarray(b) + jit, 0, [row["width"], row["height"]] * 2))
            labels.append(c)
            scores.append(float(np.clip(rng.normal(0.4 + 0.5 * skill, 0.1), 0.06, 0.99)))
    for _ in range(int(rng.integers(0, 3))):  # false positives
        x, y = rng.uniform(0, row["width"] - 40), rng.uniform(0, row["height"] - 40)
        boxes.append(np.array([x, y, x + 40, y + 40]))
        labels.append(int(rng.integers(0, nc)))
        scores.append(float(rng.uniform(0.06, 0.4)))
    n = len(scores)
    probs = np.full((n, nc), 0.01, np.float32)
    for i, (c, s) in enumerate(zip(labels, scores)):
        probs[i, c] = s
    return {"boxes": np.asarray(boxes, np.float32).reshape(-1, 4), "labels": np.asarray(labels, np.int64),
            "scores": np.asarray(scores, np.float32), "probs": probs, "quality": np.asarray(scores, np.float32),
            "box_quality": np.clip(rng.normal(0.8, 0.1, n), 0, 1).astype(np.float32)}


def make_fixture_artifacts(release: DataRelease, out_root: str | Path, manifests: list[str],
                           seed: int = 0) -> tuple[Path, Path]:
    """Fixture teacher (exactly T_benign/T_rain/T_fog/T_snow) and weather artifacts in the real v4 formats."""
    out_root = Path(out_root)
    teachers = list(TEACHERS)
    rng = np.random.default_rng(seed)
    mv = release.manifest_version
    t_dir, w_dir = out_root / "teachers", out_root / "weather"
    for man in manifests:
        rows = release.manifest(man)
        ids = [r["sample_id"] for r in rows]
        per = {}
        for t in teachers:
            dets = [_fake_dets(r, SKILL[t].get(r["weather_protocol"], SKILL[t]["default"]), rng, release.num_classes)
                    for r in rows]
            save_detection_cache(t_dir / "teacher_targets" / mv / man / f"{t}.npz", ids, dets, teacher_id=t)
            per[t] = dets
        feats = np.zeros((len(rows), len(teachers), len(FEATURES)), np.float32)
        for i in range(len(rows)):
            for k, t in enumerate(teachers):
                d = per[t][i]
                feats[i, k] = [d["scores"].mean() if len(d["scores"]) else 0, np.log1p(len(d["scores"])) / np.log1p(100),
                               0.5, rng.uniform(0.3, 1.0), float(len(d["scores"]) > 0),
                               float(d["box_quality"].mean()) if len(d["scores"]) else 0.0]
        save_reliability(t_dir / "teacher_targets" / mv / man / "reliability.npz", ids, feats, teachers, FEATURES)
        write_json(t_dir / "teacher_targets" / mv / man / "index.json",
                   {"manifest": man, "manifest_sha256": release.manifest_sha256(man), "teachers": teachers,
                    "n_images": len(ids), "fixture": True, "inference_protocol": INFERENCE_PROTOCOL,
                    "detector_family": DETECTOR_FAMILY, "cache_format": CACHE_FORMAT_VERSION})
        mh = np.asarray([r["weather_multihot"] for r in rows], np.float32).reshape(-1, len(release.weather_labels))
        probs = np.where(mh < 0, 0.3, np.clip(mh * 0.8 + 0.1 + rng.normal(0, 0.05, mh.shape), 0.01, 0.99))
        save_weather_cache(w_dir / "weather_probabilities" / mv / f"{man}.npz", ids, probs.astype(np.float32),
                           np.log(probs / (1 - probs)).astype(np.float32), release.weather_labels)
    write_json(w_dir / "weather_probabilities" / mv / "index.json",
               {"manifests": {m: {"manifest_sha256": release.manifest_sha256(m)} for m in manifests}, "fixture": True})
    inp = [release.as_input_artifact()]
    write_release(t_dir / "release.json", build_release(
        "teachers", "fixture", inp, "fixture", seed,
        extra={"is_smoke": True, "protocol": PROTOCOL_VERSION, "family": DETECTOR_FAMILY, "teacher_order": teachers,
               "inference_protocol": INFERENCE_PROTOCOL, "cache_format": CACHE_FORMAT_VERSION}))
    write_release(w_dir / "release.json", build_release("weather_encoder", "fixture", inp, "fixture", seed,
                                                        extra={"is_smoke": True, "protocol": PROTOCOL_VERSION}))
    return t_dir, w_dir
