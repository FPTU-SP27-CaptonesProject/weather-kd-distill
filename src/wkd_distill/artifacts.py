"""Load the frozen teacher-target cache and weather-probability cache, with contract checks.

Each artifact lives in a Hugging Face MODEL repo pinned by commit SHA (or, for smoke
tests, a local directory with the same layout):

    <teachers_path>/release.json, teacher_targets/<manifest_version>/<manifest>/{T_*.npz, reliability.npz, index.json}
    <weather_path>/release.json,  weather_probabilities/<manifest_version>/{<manifest>.npz, index.json}
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from wkd_data.caches import (
    CACHE_FORMAT_VERSION,
    DetectionCache,
    load_detection_cache,
    load_reliability,
    load_weather_cache,
)
from wkd_data.constants import TEACHERS
from wkd_data.detect_protocol import DETECTOR_FAMILY, INFERENCE_PROTOCOL
from wkd_data.hub import DataRepo
from wkd_data.reader import DataRelease
from wkd_data.release import validate_release_dict
from wkd_data.utils import read_json

LOG = logging.getLogger("wkd.distill.artifacts")


class ContractError(RuntimeError):
    pass


def _repo(repo_id, revision, local_dir, allow_unpinned) -> DataRepo:
    return DataRepo(repo_id=repo_id, revision=revision, local_dir=local_dir, repo_type="model",
                    allow_unpinned=allow_unpinned)


class _Artifact:
    kind = ""
    expected_type = ""

    def __init__(self, repo: DataRepo, path: str, release: DataRelease):
        self.repo = repo
        self.path = path.strip("/")
        self.data = release
        self.release_json = read_json(self.file("release.json"))
        validate_release_dict(self.release_json)
        if self.release_json["artifact_type"] != self.expected_type:
            raise ContractError(f"{self.kind}: artifact_type {self.release_json['artifact_type']} != {self.expected_type}")
        if self.release_json.get("protocol") != release.release.get("protocol"):   # v4 artifacts on data-v4, v6 on v6
            raise ContractError(f"{self.kind}: artifact protocol {self.release_json.get('protocol')!r} != data "
                                f"release protocol {release.release.get('protocol')!r} (older artifacts are not accepted)")
        if self.release_json["class_map_version"] != release.class_map["version"]:
            raise ContractError(f"{self.kind}: class map {self.release_json['class_map_version']} != data release")
        data_inputs = [a for a in self.release_json["input_artifacts"] if a.get("repo_type", "dataset") == "dataset"]
        if not data_inputs or data_inputs[0]["revision"] != release.revision:
            raise ContractError(f"{self.kind} was built from data revision "
                                f"{data_inputs[0]['revision'] if data_inputs else None}, not {release.revision}")

    def file(self, rel: str) -> Path:
        p = f"{self.path}/{rel}" if self.path else rel
        return self.repo.file_path(p)

    def describe(self) -> dict:
        d = self.repo.describe()
        d["path"] = self.path
        return d


class TeacherTargets(_Artifact):
    kind = "teachers"
    expected_type = "teachers"

    def __init__(self, repo: DataRepo, path: str, release: DataRelease):
        super().__init__(repo, path, release)
        rj = self.release_json
        if rj.get("teacher_order") != TEACHERS:
            raise ContractError(f"teachers artifact holds {rj.get('teacher_order')}, protocol v4 needs exactly {TEACHERS}")
        if rj.get("family") != DETECTOR_FAMILY:
            raise ContractError(f"teachers artifact family {rj.get('family')!r} != {DETECTOR_FAMILY!r} (YOLO11 rejected)")
        if rj.get("inference_protocol") != INFERENCE_PROTOCOL:
            raise ContractError(f"teacher inference protocol {rj.get('inference_protocol')!r} != {INFERENCE_PROTOCOL!r}")
        if rj.get("cache_format") != CACHE_FORMAT_VERSION:
            raise ContractError(f"teacher cache format {rj.get('cache_format')!r} != {CACHE_FORMAT_VERSION!r}")

    def load(self, manifest: str, teacher_names: list[str], rows: list[dict], allow_subset: bool = False):
        mv = self.data.manifest_version
        base = f"teacher_targets/{mv}/{manifest}"
        if not self.repo.is_local:
            pat = f"{self.path}/{base}/*" if self.path else f"{base}/*"
            self.repo.snapshot([pat, f"{self.path}/release.json"])
        index = read_json(self.file(f"{base}/index.json"))
        if index["manifest_sha256"] != self.data.manifest_sha256(manifest):
            raise ContractError(f"teacher cache for {manifest} was built from a different manifest")
        if index["teachers"] != TEACHERS:
            raise ContractError(f"teacher cache layout {index['teachers']} != exactly {TEACHERS}")
        if index.get("inference_protocol") != INFERENCE_PROTOCOL:
            raise ContractError(f"teacher cache inference protocol {index.get('inference_protocol')!r} != {INFERENCE_PROTOCOL!r}")
        missing = [t for t in teacher_names if t not in index["teachers"]]
        if missing:
            raise ContractError(f"teacher cache has no {missing}; available {index['teachers']}")
        caches: dict[str, DetectionCache] = {t: load_detection_cache(self.file(f"{base}/{t}.npz")) for t in teacher_names}
        rel = load_reliability(self.file(f"{base}/reliability.npz"))
        ids = [r["sample_id"] for r in rows]
        for t, c in caches.items():
            cached = [str(s) for s in c.sample_ids]
            if cached != ids and not (allow_subset and set(ids) <= set(cached)):
                raise ContractError(f"{t} cache does not cover exactly the {manifest} rows "
                                    f"({len(cached)} cached vs {len(ids)} rows)")
        order = [rel["teachers"].index(t) for t in teacher_names]
        pos = {str(s): i for i, s in enumerate(rel["sample_ids"])}
        feats = np.stack([rel["features"][pos[s]][order] for s in ids]) if ids else np.zeros((0, len(order), len(rel["feature_names"])), np.float32)
        return caches, feats.astype(np.float32), rel["feature_names"]


class WeatherProbs(_Artifact):
    kind = "weather"
    expected_type = "weather_encoder"

    def load(self, manifest: str, rows: list[dict], allow_subset: bool = False) -> np.ndarray:
        mv = self.data.manifest_version
        rel_path = f"weather_probabilities/{mv}/{manifest}.npz"
        c = load_weather_cache(self.file(rel_path))
        if c["labels"] != self.data.weather_labels:
            raise ContractError(f"weather labels {c['labels']} != data release {self.data.weather_labels}")
        index = read_json(self.file(f"weather_probabilities/{mv}/index.json"))
        if index["manifests"][manifest]["manifest_sha256"] != self.data.manifest_sha256(manifest):
            raise ContractError(f"weather cache for {manifest} was built from a different manifest")
        pos = {str(s): i for i, s in enumerate(c["sample_ids"])}
        ids = [r["sample_id"] for r in rows]
        if not allow_subset and [str(s) for s in c["sample_ids"]] != ids:
            raise ContractError(f"weather cache does not cover exactly the {manifest} rows")
        return np.stack([c["probs"][pos[s]] for s in ids]).astype(np.float32) if ids else np.zeros((0, len(self.data.weather_labels)), np.float32)


def load_artifacts(cfg: dict, release: DataRelease, need_teachers: bool, need_weather: bool):
    m = cfg["models"]
    allow = bool(m.get("allow_unpinned", False))
    teachers = weather = None
    if need_teachers:
        teachers = TeacherTargets(_repo(m.get("teachers_repo_id"), m.get("teachers_revision"),
                                        m.get("teachers_local_dir"), allow), m.get("teachers_path", ""), release)
    if need_weather:
        weather = WeatherProbs(_repo(m.get("weather_repo_id"), m.get("weather_revision"),
                                     m.get("weather_local_dir"), allow), m.get("weather_path", ""), release)
    return teachers, weather
