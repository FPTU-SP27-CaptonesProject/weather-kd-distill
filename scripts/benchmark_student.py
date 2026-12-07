"""Latency / FPS / peak memory / model size of the deployable student alone.

    python scripts/benchmark_student.py --checkpoint runs/E5/best.pt --device cuda --iters 200
"""
import argparse
import json
import sys

from wkd_distill.evaluate import benchmark, model_size
from wkd_distill.model import load_student


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--half", action="store_true")
    a = ap.parse_args()
    model, meta = load_student(a.checkpoint)
    res = {**model_size(model), **benchmark(model, meta["input_size"], a.device, a.batch, a.warmup, a.iters, a.half)}
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
