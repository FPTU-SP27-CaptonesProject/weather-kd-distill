"""Train one student run.

    python scripts/train_student.py --config configs/distill-v4.yaml --distill-mode combined --output-path runs/E5
    python scripts/train_student.py --config configs/distill-v4.yaml --distill-mode none --no-mixed-weather --output-path runs/E0
"""
import json
import sys

from wkd_distill.cli import parse
from wkd_distill.gate import MODES
from wkd_distill.train import train


def _extra(ap):
    ap.add_argument("--distill-mode", choices=MODES, help="overrides distill.mode")
    ap.add_argument("--fog-variant", choices=["depth", "random", "none"],
                    help="offline fog-ablation manifest (overrides distill.fog_variant)")
    ap.add_argument("--student-arch", help="yolo26s.pt (primary) | yolo26n.pt (capacity ablation)")
    ap.add_argument("--no-mixed-weather", action="store_true",
                    help="train on student_train_nomix (E0: no rain+fog / snow+fog assets)")


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    if a.get("distill_mode"):
        cfg["distill"]["mode"] = a["distill_mode"]
    if a.get("fog_variant"):
        cfg["distill"]["fog_variant"] = a["fog_variant"]
    if a.get("no_mixed_weather"):
        cfg["distill"]["mixed_weather"] = False
    if a.get("student_arch"):
        cfg["student"]["arch"] = a["student_arch"]
    if cfg["dry_run"]:
        print(json.dumps({"mode": cfg["distill"]["mode"], "output": cfg["output"]["path"]}))
        return 0
    s = train(cfg)
    print(json.dumps({k: s[k] for k in ("run", "mode", "best_epoch", "best_val_mAP50_95")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
