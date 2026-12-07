#!/usr/bin/env bash
# Real run of Module 4 (Member 4): data + teachers + WeatherNet handoffs -> one YOLO26 student run (+ gate)
# -> verification -> (with --publish) upload + handoff-distill-v4.yaml for Module 5.
#
#   ./scripts/run_real.sh --input-lock /workspace/handoffs/handoff-data-v4.yaml \
#       --input-lock /workspace/handoffs/handoff-teachers-v4.yaml --input-lock /workspace/handoffs/handoff-weather-v4.yaml \
#       --mode combined [--arch yolo26s.pt|yolo26n.pt] [--name E5-ref] [--no-mixed-weather] [--fog-variant depth|random|none]
#       [--publish] [--profile rtx-4090] [--resume | --new-run] [--dry-run]
#
# --mode: none | equal | weather | reliability | combined | oracle.  --resume continues from <run>/resume.pt
# (student, gate, optimizer, scheduler, scaler, EMA, epoch, RNG), refused if the config or any handoff changed.
WKD_MODULE=weather-kd-distill
source "$(dirname "$0")/vast_common.sh"
MODE=""; ARCH="yolo26s.pt"; NAME=""; PUBLISH=0; TRAIN_OPTS=()
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --no-mixed-weather) TRAIN_OPTS+=(--no-mixed-weather); shift ;;
    --fog-variant) TRAIN_OPTS+=(--fog-variant "$2"); shift 2 ;;
    --publish) PUBLISH=1; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
parse_common ${ARGS[@]+"${ARGS[@]}"}
[[ -n "$MODE" ]] || die "--mode is required (none|equal|weather|reliability|combined|oracle)"
[[ ${#INPUT_LOCKS[@]} -ge 3 ]] || die "three --input-lock files are required: data, teachers and weather handoffs"
CONFIG="${WKD_CONFIG:-configs/distill-v4.yaml}"
NAME="${NAME:-$MODE-$(basename "$ARCH" .pt)}"
OUT="$WKD_ROOT/out/$(lock_id)/$NAME"
mapfile -t L < <(common_py_args)
RES=(); [[ $RESUME -eq 1 ]] && RES=(--set train.resume=true)

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module distill --config "$CONFIG" "${L[@]}") || true
  (cd "$REPO_DIR" && PY scripts/train_student.py --config "$CONFIG" "${L[@]}" --distill-mode "$MODE" --student-arch "$ARCH" \
     --output-path "$OUT" ${TRAIN_OPTS[@]+"${TRAIN_OPTS[@]}"} --dry-run)
  exit 0
fi

txn_start "./scripts/run_real.sh $*"
step preflight PY -m wkd_data.preflight --module distill --config "$CONFIG" "${L[@]}"
step "train-$NAME" PY scripts/train_student.py --config "$CONFIG" "${L[@]}" --distill-mode "$MODE" --student-arch "$ARCH" \
     --output-path "$OUT" ${TRAIN_OPTS[@]+"${TRAIN_OPTS[@]}"} ${RES[@]+"${RES[@]}"}
step "verify-$NAME" PY scripts/publish_handoff.py --config "$CONFIG" "${L[@]}" --run-dir "$OUT" --check-only
if [[ $PUBLISH -eq 1 ]]; then
  step "publish-$NAME" PY scripts/publish_handoff.py --config "$CONFIG" "${L[@]}" --run-dir "$OUT" --out "$OUT/handoff-distill-v4.yaml"
  copy_handoff "$OUT/handoff-distill-v4.yaml"
fi
txn_success
