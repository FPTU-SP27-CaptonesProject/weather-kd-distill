"""End-to-end smoke test of the KD framework: every --distill-mode (incl. the E6 oracle), the no-mix E0 run,
both offline fog variants and the YOLO26s capacity counterpart, 1 epoch, CPU.

    python scripts/smoke_test.py --config configs/smoke-v4.yaml
Uses fixture caches in the real format; to test with the real outputs of the teacher/weather smoke runs:
    python scripts/smoke_test.py --config configs/smoke-v4.yaml \
        --set models.teachers_local_dir=<teachers-smoke>/artifact --set models.weather_local_dir=<weather-smoke>/artifact
"""
import copy
import json
import sys
from pathlib import Path

from wkd_data.fixtures import build_fixture_release
from wkd_data.manifests import ACDC_MANIFEST, EVAL_MANIFESTS, OOD_MANIFEST
from wkd_data.reader import DataRelease
from wkd_data.utils import write_json
from wkd_distill.cli import parse
from wkd_distill.evaluate import benchmark, evaluate_checkpoint, model_size
from wkd_distill.fixtures import make_fixture_artifacts
from wkd_distill.model import load_student
from wkd_distill.train import train


def main() -> int:
    cfg = parse(__doc__)
    build_fixture_release(Path(cfg["data"]["local_dir"]))
    rel = DataRelease.from_config(cfg)
    m = cfg["models"]
    if not Path(m["teachers_local_dir"], "release.json").exists():
        make_fixture_artifacts(rel, Path(m["teachers_local_dir"]).parent, [cfg["manifests"]["train"]],
                               seed=int(cfg["seed"]))
    base = Path(cfg["output"]["path"])
    report = {"runs": {}}
    arch = cfg["student"]["arch"]
    jobs = [(mode, "depth", arch, True) for mode in cfg["smoke_modes"]]
    if cfg.get("smoke_nomix"):
        jobs.append(("none", "depth", arch, False))
    jobs += [("none", f, arch, True) for f in cfg.get("smoke_fog_variants", [])]
    jobs += [(mode, "depth", a, True) for a in cfg.get("smoke_capacity_archs", []) for mode in ("none", "combined")]
    rel_tests = [m for m in [*EVAL_MANIFESTS, ACDC_MANIFEST, OOD_MANIFEST] if rel.has_manifest(m)]
    for mode, fog, a, mixed in jobs:
        c = copy.deepcopy(cfg)
        c["distill"]["mode"], c["distill"]["fog_variant"], c["student"]["arch"] = mode, fog, a
        c["distill"]["mixed_weather"] = mixed
        name = mode if fog == "depth" else f"none_fog-{fog}"
        if not mixed:
            name = "none_nomix"
        if a != arch:
            name = f"{Path(a).stem}_{mode}"
        c["output"]["path"] = str(base / "runs" / name)
        s = train(c)
        ev = evaluate_checkpoint(Path(c["output"]["path"]) / "best.pt", rel,
                                 rel_tests, "cpu")
        report["runs"][name] = {"best_val_mAP50_95": s["best_val_mAP50_95"], "n_train": s["n_train"],
                                "weather_input": s["weather_input"], "lambda_rule": s["lambda_rule"],
                                "student_arch": s["student_arch"], "train_manifest": s["train_manifest"],
                                "gate_collapse_events": len(s["gate_collapse"]["events"]),
                                "eval": {f"{r['manifest']}/{r['group']}": r["mAP50"] for r in ev}}
    model, meta = load_student(base / "runs" / "combined" / "best.pt")
    report["efficiency"] = {**model_size(model), **benchmark(model, meta["input_size"], "cpu", iters=5, warmup=2)}
    write_json(base / "smoke_report.json", report)
    print(json.dumps({k: v["best_val_mAP50_95"] for k, v in report["runs"].items()}, indent=1))
    print(f"SMOKE OK: report {base / 'smoke_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
