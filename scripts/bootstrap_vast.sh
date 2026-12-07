#!/usr/bin/env bash
# Prepare a Vast.ai instance for weather-kd-distill (idempotent).
#
#   ./scripts/bootstrap_vast.sh [--dry-run] [--recreate-env]
#
# 1. creates $WKD_ROOT/{hf-cache,torch-cache,runs,handoffs} on the persistent volume;
# 2. checks nvidia-smi, python (3.10-3.12), git and free disk;
# 3. creates $WKD_ROOT/.venv (--system-site-packages: reuses the template's CUDA PyTorch) unless it exists;
# 4. installs this repository + weather-kd-data@v4.0.0 (requirements-org.txt);
# 5. runs an import test and prints the next commands.
# An existing .venv, runs/ and handoffs/ are never overwritten; --recreate-env rebuilds only .venv.
WKD_MODULE=weather-kd-distill
source "$(dirname "$0")/vast_common.sh"

DRY=0; RECREATE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --recreate-env) RECREATE=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done
run() { if [[ $DRY -eq 1 ]]; then echo "[dry-run] $*"; else "$@"; fi; }
PYBIN="${PYBIN:-python3}"

log "module=$WKD_MODULE repo=$REPO_DIR root=$WKD_ROOT"
run mkdir -p "$WKD_ROOT" "$HF_HOME" "$HF_HUB_CACHE" "$TORCH_HOME" "$WKD_RUNS_DIR" "$WKD_HANDOFF_DIR"

# ---- system checks (report, do not abort: a CPU-only instance can still run the smoke test)
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  gpu: /'
else
  log "WARNING: nvidia-smi not found: no GPU visible (smoke tests still run on CPU)"
fi
command -v git >/dev/null 2>&1 || die "git is required"
command -v "$PYBIN" >/dev/null 2>&1 || die "$PYBIN not found (set PYBIN=/path/to/python3.1x)"
PYV="$("$PYBIN" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
case "$PYV" in 3.10|3.11|3.12) log "python $PYV" ;; *) die "python $PYV is not supported (3.10-3.12)";; esac
df -h "$WKD_ROOT" | tail -1 | awk '{print "  disk: " $4 " free on " $6}'

# ---- environment
if [[ -d "$VENV" && $RECREATE -eq 0 ]]; then
  log "reusing $VENV (pass --recreate-env to rebuild it)"
else
  [[ -d "$VENV" ]] && run rm -rf "$VENV"
  run "$PYBIN" -m venv --system-site-packages "$VENV"
fi
if [[ $DRY -eq 1 ]]; then VPY="$VENV/bin/python"; else VPY="$(wkd_python)"; fi
run "$VPY" -m pip install --upgrade pip
[[ -n "${WKD_GITHUB_ORG:-}" ]] || die "export WKD_GITHUB_ORG=<GitHub org hosting weather-kd-data> first (see .env.example)"
run "$VPY" -m pip install -r "$REPO_DIR/requirements-org.txt"
run "$VPY" -m pip install -e "$REPO_DIR[dev]"
# ---- import test
run "$VPY" - <<'PY'
import torch
import wkd_data, wkd_distill, ultralytics
assert ultralytics.__version__ == "8.4.228", ultralytics.__version__
print(f"import OK | torch {torch.__version__} cuda={torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
PY

cat <<EOF

Bootstrap done.  Next:
  export HF_TOKEN=...            # in this shell only; never commit it
  ./scripts/run_smoke.sh         # offline fixture, no real data
  ./scripts/preflight.sh --input-lock .../handoff-data-v4.yaml --input-lock .../handoff-teachers-v4.yaml --input-lock .../handoff-weather-v4.yaml
  ./scripts/run_real.sh  (same three --input-lock) --mode combined --arch yolo26s.pt --name E5-ref --publish
  ./scripts/status.sh            # runs, last step, resume command
EOF
