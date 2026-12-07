#!/usr/bin/env bash
# Pre-flight for weather-kd-distill: python/git/CUDA, HF_TOKEN (never printed), every pinned revision of the effective
# config, READ access to every input (release.json sha256 at the pinned Hub revision) and free disk.
# Starts nothing and downloads only metadata.  Exit code 1 if any line is [FAIL].
#
#   ./scripts/preflight.sh --input-lock h-data.yaml --input-lock h-teachers.yaml --input-lock h-weather.yaml [--profile rtx-4090] [--check-write REPO]
WKD_MODULE=weather-kd-distill
source "$(dirname "$0")/vast_common.sh"
parse_common "$@"
mapfile -t PYARGS < <(common_py_args)
cd "$REPO_DIR"
PY -m wkd_data.preflight --module distill --config "${WKD_CONFIG:-configs/distill-v4.yaml}" "${PYARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
