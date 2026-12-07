"""Evaluate a student checkpoint on data-v4 manifests (per-weather groups).

    python scripts/evaluate_student.py --config configs/distill-v4.yaml --checkpoint runs/E5/best.pt \
        --manifests bdd_test synthetic_fog_test undefined_weather_ood_test
"""
import json
import sys

from wkd_data.reader import DataRelease
from wkd_distill.cli import parse
from wkd_distill.evaluate import evaluate_checkpoint


def _extra(ap):
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifests", nargs="+", required=True)


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    rel = DataRelease.from_config(cfg)
    rows = evaluate_checkpoint(a["checkpoint"], rel, a["manifests"], cfg["train"].get("device", "auto"),
                               limit=cfg.get("max_samples_per_manifest"))
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "per_class_recall"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
