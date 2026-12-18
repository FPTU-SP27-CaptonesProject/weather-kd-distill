"""Verify, upload and hand off a finished student run (Member 4 -> Member 5).

    python scripts/publish_handoff.py --config configs/distill-v4.yaml --run-dir /workspace/weather-kd-distill/runs/E5-ref \
        --input-lock /workspace/handoffs/handoff-data-v4.yaml --input-lock /workspace/handoffs/handoff-teachers-v4.yaml \
        --input-lock /workspace/handoffs/handoff-weather-v4.yaml

Checks before publishing:
* the run finished (summary.json, best.pt, release.json) and was trained on exactly the given handoff revisions;
* best.pt is a student-only YOLO26 export (no teacher / WeatherNet / gate weights) and runs teacher-free inference;
* gate statistics are sane: alpha rows are a softmax over the four teachers, lambda_KD stays in [0, 1].
Uploads best.pt, gate.pt, config.yaml, summary.json, metrics.jsonl, gate_stats.jsonl and release.json to
<publish.repo_id>:<publish.path_prefix>/<run name>, then writes and uploads handoff-distill-v4.yaml.
"""
import json
import sys
from pathlib import Path

import torch

from wkd_data.constants import TEACHERS
from wkd_data.handoff import handoff_name, HandoffError, publish_handoff
from wkd_data.hub import upload_folder
from wkd_data.utils import read_json, sha256_file, write_json
from wkd_distill.cli import parse
from wkd_distill.model import load_student

FILES = ["best.pt", "gate.pt", "config.yaml", "summary.json", "metrics.jsonl", "gate_stats.jsonl", "release.json"]


def check_run(run: Path, cfg: dict) -> list[str]:
    errs = []
    for f in ("summary.json", "best.pt", "release.json"):
        if not (run / f).exists():
            errs.append(f"{f} missing: the run did not finish")
    if errs:
        return errs
    s = read_json(run / "summary.json")
    given = {k: h["artifact"]["revision"] for k, h in (cfg.get("_handoffs") or {}).items()}
    used = s.get("input_handoffs") or {}
    for k in ("data", "teachers", "weather"):
        if k in given and used.get(k) not in (None, given[k]):
            errs.append(f"run was trained on {k}@{used.get(k)}, but handoff {k}@{given[k]} was given")
        if k in given and used.get(k) is None and not cfg.get("smoke"):
            errs.append(f"run was not trained from a {k} handoff (--input-lock)")
    model, meta = load_student(run / "best.pt")
    names = [n for n, _ in model.named_parameters()]
    if any(x in n.lower() for n in names for x in ("teacher", "gate", "weather")):
        errs.append("best.pt contains non-student parameters")
    with torch.no_grad():
        dets = model.eval().predict(torch.rand(1, 3, meta["input_size"], meta["input_size"]))
    if not dets or not {"boxes", "scores", "labels"} <= set(dets[0]):
        errs.append("teacher-free inference of best.pt failed")
    gs = run / "gate_stats.jsonl"
    if s.get("mode") != "none" and gs.exists():
        for line in gs.read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            tot = sum(g["mean_alpha"].values())
            if sorted(g["mean_alpha"]) != sorted(TEACHERS) or abs(tot - 1) > 1e-3:
                errs.append(f"epoch {g['epoch']}: alpha is not a softmax over {TEACHERS} (sum {tot:.4f})")
            if not 0.0 <= g["mean_lambda_kd"] <= 1.0:
                errs.append(f"epoch {g['epoch']}: lambda_KD {g['mean_lambda_kd']} outside [0, 1]")
    return errs


def _extra(ap):
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", help="local path of the handoff (default <run-dir>/handoff-distill-v4.yaml)")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="verify the run and exit (no upload, no handoff)")


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    run = Path(a["run_dir"])
    errs = check_run(run, cfg)
    if errs:
        print("run NOT publishable:\n  - " + "\n  - ".join(errs))
        return 2
    if a.get("check_only"):
        print(f"run {run.name} verified: student-only export, teacher-free inference, alpha/lambda_KD ranges, inputs")
        return 0
    s = read_json(run / "summary.json")
    smoke = bool(cfg.get("smoke"))
    pub = cfg["publish"]
    upload = not a.get("no_upload") and not smoke
    receipt = upload_folder(run, pub["repo_id"], f"{pub['path_prefix']}/{run.name}", repo_type="model",
                            commit_message=f"student run {run.name} ({s['mode']}, {s['student_arch']})",
                            dry_run=not upload, allow_patterns=FILES)
    write_json(run / "upload_receipt.json", receipt)
    out = Path(a.get("out") or run / handoff_name("distill", cfg["data"].get("profile", "v4")))
    try:
        h = publish_handoff(
            "distill", run, receipt, cfg, [f for f in FILES if f.endswith((".pt", ".json", ".yaml"))], out,
            extra={"run": run.name, "mode": s["mode"], "student_arch": s["student_arch"],
                   "best_val_mAP50_95": s["best_val_mAP50_95"], "student_sha256": sha256_file(run / "best.pt"),
                   "resume_fingerprint": s.get("resume_fingerprint"), "smoke": smoke},
            upload=upload, repo_dir=Path(__file__).resolve().parents[1])
    except HandoffError as e:
        print(f"handoff NOT published: {e}")
        return 2
    print(f"handoff written: {out}  ({h.get('_published_as', 'local only')})")
    print("give this file (with the data / teachers / weather handoffs) to the owner of weather-kd-experiments")
    return 0


if __name__ == "__main__":
    sys.exit(main())
