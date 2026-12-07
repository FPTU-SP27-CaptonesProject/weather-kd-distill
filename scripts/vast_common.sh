# shellcheck shell=bash
# Shared helpers of scripts/{bootstrap_vast,preflight,run_smoke,run_real,status}.sh  (identical in all five repos).
# Sourced, never executed.  Requires WKD_MODULE to be set by the caller (e.g. weather-kd-data).
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${WKD_MODULE:?caller must set WKD_MODULE}"

# Non-secret settings: .env (git-ignored copy of .env.example) is loaded if present.  Tokens should be exported
# in the shell instead; they are never printed.
if [[ -f "$REPO_DIR/.env" ]]; then
  set -a; # shellcheck disable=SC1091
  source "$REPO_DIR/.env"; set +a
fi
export WKD_ROOT="${WKD_ROOT:-/workspace/$WKD_MODULE}"
export HF_HOME="${HF_HOME:-$WKD_ROOT/hf-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_HOME="${TORCH_HOME:-$WKD_ROOT/torch-cache}"
export WKD_RUNS_DIR="${WKD_RUNS_DIR:-$WKD_ROOT/runs}"
export WKD_HANDOFF_DIR="${WKD_HANDOFF_DIR:-/workspace/handoffs}"   # handoff files received / published
export VENV="${VENV:-$WKD_ROOT/.venv}"
export PYTHONUNBUFFERED=1

log()  { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Python of the module environment (WKD_PYTHON overrides; Linux venv first, then Windows layout for local tests).
wkd_python() {
  if [[ -n "${WKD_PYTHON:-}" ]]; then echo "$WKD_PYTHON"
  elif [[ -x "$VENV/bin/python" ]]; then echo "$VENV/bin/python"
  elif [[ -x "$VENV/Scripts/python" ]]; then echo "$VENV/Scripts/python"
  else die "no environment at $VENV: run ./scripts/bootstrap_vast.sh first"; fi
}
PY() { "$(wkd_python)" "$@"; }

# ---- common CLI of preflight.sh / run_real.sh
INPUT_LOCKS=(); PROFILE="rtx-4090"; RESUME=0; NEW_RUN=0; DRY_RUN=0; EXTRA=()
parse_common() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --input-lock) INPUT_LOCKS+=("$2"); shift 2 ;;
      --profile)    PROFILE="$2"; shift 2 ;;
      --resume)     RESUME=1; shift ;;
      --new-run)    NEW_RUN=1; shift ;;
      --dry-run)    DRY_RUN=1; shift ;;
      *)            EXTRA+=("$1"); shift ;;
    esac
  done
  for f in "${INPUT_LOCKS[@]}"; do [[ -f "$f" ]] || die "input lock not found: $f"; done
  PROFILE_FILE="$REPO_DIR/configs/gpu-profiles/$PROFILE.yaml"
  [[ -f "$PROFILE_FILE" ]] || die "unknown --profile $PROFILE (no $PROFILE_FILE)"
}

# --overlay + --input-lock arguments for every python entry point
common_py_args() {
  local out=(--overlay "$PROFILE_FILE")
  for f in "${INPUT_LOCKS[@]}"; do out+=(--input-lock "$f"); done
  printf '%s\n' "${out[@]}"
}

# ---- run transaction (python -m wkd_data.runlog)
RUN_DIR=""
txn_start() {   # $1 = the command line to record
  local args=(start --module "$WKD_MODULE" --runs-dir "$WKD_RUNS_DIR" --cmd "$1" --profile "$PROFILE")
  [[ ${#INPUT_LOCKS[@]} -gt 0 ]] && args+=(--input-lock "${INPUT_LOCKS[@]}")
  [[ $RESUME -eq 1 ]] && args+=(--resume)
  [[ $NEW_RUN -eq 1 ]] && args+=(--new-run)
  RUN_DIR="$(cd "$REPO_DIR" && PY -m wkd_data.runlog "${args[@]}")"
  log "run directory: $RUN_DIR"
  trap 'txn_fail' ERR
}
txn_fail() {
  [[ -n "$RUN_DIR" ]] && PY -m wkd_data.runlog finish --run-dir "$RUN_DIR" --status failed || true
  printf '\nFAILED. Inspect %s/run.json, then resume with:\n  ./scripts/status.sh\n' "$RUN_DIR" >&2
}
# step NAME CMD... : skipped when --resume and NAME already completed in this run
step() {
  local name="$1"; shift
  if [[ $RESUME -eq 1 ]] && PY -m wkd_data.runlog done --run-dir "$RUN_DIR" --name "$name"; then
    log "step $name: already done (resume) -> skipped"; return 0
  fi
  log "step $name: $*"
  PY -m wkd_data.runlog step --run-dir "$RUN_DIR" --name "$name" --status started
  set +e
  (cd "$REPO_DIR" && "$@") 2>&1 | tee -a "$RUN_DIR/$name.log"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ $rc -ne 0 ]]; then
    PY -m wkd_data.runlog step --run-dir "$RUN_DIR" --name "$name" --status failed --detail "exit $rc"
    return "$rc"
  fi
  PY -m wkd_data.runlog step --run-dir "$RUN_DIR" --name "$name" --status done
}
txn_success() {
  trap - ERR
  PY -m wkd_data.runlog finish --run-dir "$RUN_DIR" --status success
  log "SUCCESS: $RUN_DIR"
}

# Output directory keyed by the input locks: same inputs -> same directory (resume across invocations),
# different inputs -> a different directory (artifacts of two input revisions are never mixed).
lock_id() {
  if [[ ${#INPUT_LOCKS[@]} -eq 0 ]]; then echo "nolock"; return; fi
  local h=""
  for f in $(printf '%s\n' "${INPUT_LOCKS[@]}" | sort); do h+="$(sha256sum "$f" | cut -c1-64)"; done
  printf '%s' "$h" | sha256sum | cut -c1-12
}
copy_handoff() {   # $1 = handoff file
  mkdir -p "$WKD_HANDOFF_DIR"
  cp "$1" "$WKD_HANDOFF_DIR/"
  cp "$1" "$RUN_DIR/"
  log "handoff: $WKD_HANDOFF_DIR/$(basename "$1")  (send this file to the next module owner)"
}
