# Handoff contract of weather-kd-distill (Module 4 — YOLO26 student + gate)

Artifacts move between members **only** through handoff manifests: small YAML files that pin a Hub repository at
an immutable commit, list checksums, and say `validated: true`. Local paths and shared folders are never used.
Schema: `wkd_data.handoff` (`wkd-handoff-v1`), identical in every repository.

## 1. Inputs

| Input | Artifact | Permission | How it enters the run |
|---|---|---|---|
| data release | `handoff-data-v4.yaml` (Member 1) | READ | `--input-lock` |
| teachers | `handoff-teachers-v4.yaml` (Member 2) | READ | `--input-lock` |
| WeatherNet | `handoff-weather-v4.yaml` (Member 3) | READ | `--input-lock` |
| YOLO26s / n init | `yolo26s.pt` / `yolo26n.pt` + sha256 | public | `set: student.pretrained_weights_sha256` |

A handoff is accepted only if its protocol is `weather-kd-protocol-v4`, its class map `bdd10-v1`, its Hub revision and producer commit are 40-hex commits (no `main`, branch or tag), its checksums are sha256 values, `validated` is true, and all handoffs passed together agree on the upstream revisions they were built from.

Check the inputs before renting a large GPU:

```bash
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-data-v4.yaml $WKD_HANDOFF_DIR/handoff-teachers-v4.yaml $WKD_HANDOFF_DIR/handoff-weather-v4.yaml --remote
./scripts/preflight.sh --input-lock $WKD_HANDOFF_DIR/handoff-data-v4.yaml --input-lock $WKD_HANDOFF_DIR/handoff-teachers-v4.yaml --input-lock $WKD_HANDOFF_DIR/handoff-weather-v4.yaml
```

`--remote` downloads `release.json` at the pinned revision and compares its sha256 (this also proves your token
can READ the input).

## 2. Output

* Artifact: `<HF_ORG>/weather-kd-students` (model) : `distill-v4/<run name>/`.
* Handoff: `handoff-distill-v4.yaml`, written to `$WKD_HANDOFF_DIR/`, to the run folder, and uploaded next to the
  artifact.
* Receiver: weather-kd-experiments (Member 5): pins `code.distill_commit` and checks the reference run.
* Checksums: `best.pt` (student only), `gate.pt`, `config.yaml`, `summary.json`, `release.json`.
* Published only after: the run finished on exactly the three given handoff revisions; `best.pt` is a student-only YOLO26 export with teacher-free inference; alpha is a softmax over the four teachers and lambda_KD stays in [0, 1] (`publish_handoff.py --check-only`).

Example:

```yaml
handoff_schema: wkd-handoff-v1
kind: distill
protocol: weather-kd-protocol-v4
producer: weather-kd-distill
producer_git_commit: <40-hex commit of this repository (clean checkout)>
class_map: bdd10-v1
artifact:
  repo_id: <repo>
  repo_type: model
  revision: <40-hex Hub commit of the upload>
  path: <path in repo>
  release_json_sha256: <sha256>
files_sha256:
  release.json: <sha256>
  ...
inputs:
  data: {kind: data, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
  teachers: {kind: teachers, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
  weather: {kind: weather, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
created_at: <UTC timestamp>
validated: true
extra:
  run: E5-ref
  mode: combined
  student_arch: yolo26s.pt
  student_sha256: <sha256>
  best_val_mAP50_95: <float>
```

## 3. Publish

`./scripts/run_real.sh` publishes the handoff as its last step. To publish (again) by hand from a clean checkout:

```bash
python scripts/publish_handoff.py --config <config> --input-lock ... --output-path $WKD_ROOT/out/<lock-id> --run-dir <run>
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-distill-v4.yaml --kind distill --remote
```

Send the file (or its Hub URL) to the receiver. Never edit a published handoff: publish a new one.
