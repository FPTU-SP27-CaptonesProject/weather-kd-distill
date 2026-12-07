#!/usr/bin/env bash
# Status of weather-kd-distill on this volume: every run (input-lock hashes, last step, git commit), the exact resume
# command of unfinished runs, published handoffs and output directories.
#
#   ./scripts/status.sh
WKD_MODULE=weather-kd-distill
source "$(dirname "$0")/vast_common.sh"
echo "== runs ($WKD_RUNS_DIR)"
PY -m wkd_data.runlog status --runs-dir "$WKD_RUNS_DIR" --module "$WKD_MODULE"
echo "== handoffs ($WKD_HANDOFF_DIR)"
if compgen -G "$WKD_HANDOFF_DIR/*.yaml" >/dev/null; then
  for f in "$WKD_HANDOFF_DIR"/*.yaml; do PY -m wkd_data.handoff show --input "$f" | tr -d '\n' | cut -c1-220; echo; done
else
  echo "  none"
fi
echo "== outputs ($WKD_ROOT/out, one directory per input-lock set)"
if compgen -G "$WKD_ROOT/out/*" >/dev/null; then du -sh "$WKD_ROOT"/out/* 2>/dev/null | sed 's/^/  /'; else echo "  none"; fi
echo "== student runs (resume.pt = last completed epoch)"
for d in "$WKD_ROOT"/out/*/*/; do
  [[ -f "$d/resume.pt" || -f "$d/summary.json" ]] && echo "  $d $( [[ -f "$d/summary.json" ]] && echo finished || echo resumable)"
done
