# weather-kd-distill — Module 4: adaptive multi-teacher KD for YOLO26 students (protocol v4)

**Owner:** Member 4. Clone **only this repository**. You need three files from upstream:
`handoff-data-v4.yaml` (Member 1), `handoff-teachers-v4.yaml` (Member 2), `handoff-weather-v4.yaml` (Member 3).
Vast.ai details: [docs/VASTAI.md](docs/VASTAI.md). Handoff contract: [docs/HANDOFF.md](docs/HANDOFF.md).

```text
data-v4 ─┬─ teachers T_benign/T_rain/T_fog/T_snow (targets + reliability) ─┐
         └─ WeatherNet (p_weather, 4 probabilities) ─────────────────────────┴─> [YOLO26 student + gate] ──> handoff-distill-v4.yaml ──> Module 5
                                                                                  deploy: student only
```

## 0. data-v6 (protocol v6)

`configs/distill-v6.yaml` (base for M5 v6 experiment configs) runs the same student, KD and gate as v4 on
`releases/data-v6` (`data.profile: v6`, checked with `DataRelease.check_profile`), with the v6 teachers
(`teachers-v6`) and WeatherNet (`weather-v6`). Teacher / WeatherNet artifacts must carry the protocol of the data
release. `distill.fog_variant: box_depth` selects `student_train` (box-aware synthetic fog is the only variant:
no F0-F2); data-v6 has no synthetic mixed weather, so `mixed_weather: false` (E0) is refused and E0 is merged into E1.
Smoke tests still run on the v4 fixture.

## 1. Purpose and scope

The reusable student-training framework. Only the student and the gate are updated; the four teachers and
WeatherNet are frozen and seen only through their pinned caches. **No final scientific comparison is accepted
from this repository alone** — Module 5 runs the fixed matrix with the code commit you hand off.

| Part | Implementation |
|---|---|
| Student | Native Ultralytics YOLO26 `DetectionModel`. Primary `yolo26s.pt`, capacity ablation `yolo26n.pt`; both pinned COCO-pretrained (sha256 checked), re-headed to `bdd10-v1` |
| Supervised loss | Native YOLO26 end-to-end loss `L_det` on both branches (one-to-many → one-to-one schedule advances once per epoch) |
| Response KD | Per image and per teacher, on decoded `one2many` **and** `one2one` branches: temperature-softened class targets with a quality-focal weight, plus GIoU to teacher boxes weighted by calibrated quality × `box_quality` |
| Gate | `alpha` = softmax over **exactly** `[T_benign, T_rain, T_fog, T_snow]` with a 2 % floor, **soft routing only**; `lambda_KD = sigmoid(l)`. Gate inputs (`p_weather`, reliability) are stop-gradient; `alpha` and `lambda_KD` are detached inside the KD loss |
| Loss | `L = L_det + kd_weight · mean_i[ lambda_KD,i · Σ_k alpha_ik · L_KD(i, k) ]` |
| Gate supervision | `alpha`: KL to `softmax(u / τ)`, `u_k` = per-image teacher utility (F1@0.5 vs GT). `lambda_KD`: BCE to `max_k u_k` |
| Augmentation | `hflip` only, applied identically to GT and every cached teacher box. Mosaic, MixUp, crop, perspective, HSV and online fog are rejected |
| Training data | Offline Module-1 manifests only. `--fog-variant depth|random|none` → `student_train` / `student_train_fog_random` / `student_train_fog_none`; `--no-mixed-weather` → `student_train_nomix` (E0). Training and selection use `student_*` manifests only |
| Inference | `yolo26-end2end-topk-v1` (`wkd_data.detect_protocol`): one-to-one head, no NMS |

| `--mode` | alpha | lambda_KD | Experiment |
|---|---|---|---|
| `none` | – | 0 | E0 (with `--no-mixed-weather`), E1 |
| `equal` | 1/4 each | 1 | E2 |
| `weather` | learned from `p_weather` | learned | E3 |
| `reliability` | learned from teacher reliability | learned | E4 |
| `combined` | learned from `p_weather` + reliability | learned | E5 (main method) |
| `oracle` | learned from the manifest multi-hot + reliability | learned | E6 (diagnostic only) |

The v3 `single` mode and `distill.single_teacher` are rejected: hard selection is not part of v4.

## 2. Inputs and permissions

| Input | Exact value | Permission |
|---|---|---|
| Data handoff | `handoff-data-v4.yaml` → processed repo @ revision | HF READ |
| Teachers handoff | `handoff-teachers-v4.yaml` → teachers model repo @ revision (checkpoint + cache sha256) | HF READ |
| WeatherNet handoff | `handoff-weather-v4.yaml` → encoder repo @ revision (`oracle` / `reliability` modes do not read its caches) | HF READ |
| Student init | `yolo26s.pt` (and `yolo26n.pt` for the ablation), sha256 = `protocol-v4.yaml` value | public download |

`configs/input.local.yaml` (copy of [configs/input.example.yaml](configs/input.example.yaml), git-ignored)
lists the three handoff paths, the `yolo26s.pt` sha256 and `publish.repo_id`. The three handoffs must agree:
teachers and WeatherNet must both have been built from the data revision in `handoff-data-v4.yaml`, otherwise
the input lock is rejected before anything runs.

## 3. Outputs and receivers

| Output | Where | Receiver |
|---|---|---|
| Per run `out/<lock-id>/<name>/`: `best.pt` (deployable student, **no teacher / WeatherNet / gate**), `last.pt`, `gate.pt` (analysis), `resume.pt`, `metrics.jsonl`, `gate_stats.jsonl`, `config.yaml`, `summary.json`, `release.json` | local volume | you |
| Published reference run (`--publish`): best.pt, gate.pt, config, summary, metrics, gate stats, release.json | `publish.repo_id` (model repo, WRITE) : `distill-v4/<name>/` @ upload commit | — |
| `handoff-distill-v4.yaml`: this repository's git commit, the three input handoffs, run name, mode, arch, file sha256 | `/workspace/handoffs/`, run folder, Hub | **Member 5** (installs `weather-kd-distill` at exactly that commit) |

## 4. Vast.ai prerequisites

* Your own Linux GPU instance (PyTorch CUDA template; AMP + EMA), SSH, persistent volume at `/workspace` —
  see [docs/VASTAI.md](docs/VASTAI.md).
* `HF_TOKEN` in the shell: READ on the data, teachers and WeatherNet repos; WRITE on `publish.repo_id`.
* `WKD_GITHUB_ORG` exported: the bootstrap installs `weather-kd-data@v4.0.0` from it.

Environment (same matrix in every module README):

| Component | Version | Pinned in |
|---|---|---|
| Image | Vast.ai PyTorch (CUDA) template; record its digest in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17 (template CUDA build) | `pyproject.toml` |
| Ultralytics | 8.4.228 (Modules 2, 4, 5) — checked at run time; AGPL-3.0 | `pyproject.toml` |
| huggingface_hub | ≥ 0.24, < 2 | `pyproject.toml` |
| transformers (depth) | ≥ 4.45, < 5 (Module 1 only) | `[depth]` extra |
| `wkd_data` | `weather-kd-data` tag `v4.0.0` | `requirements-org.txt` |

## 5. Quick start (empty instance)

```bash
export WKD_GITHUB_ORG=...                 # GitHub org of the team
export HF_TOKEN=...                       # this shell only, never in a file
mkdir -p /workspace/weather-kd-distill && cd /workspace/weather-kd-distill
git clone https://github.com/$WKD_GITHUB_ORG/weather-kd-distill.git && cd weather-kd-distill
git checkout v4.0.0                       # or the commit your team pinned
cp .env.example .env
./scripts/bootstrap_vast.sh               # venv, weather-kd-data@v4.0.0, ultralytics==8.4.228, import test
mkdir -p /workspace/handoffs && cp <received>/handoff-{data,teachers,weather}-v4.yaml /workspace/handoffs/
cp configs/input.example.yaml configs/input.local.yaml && nano configs/input.local.yaml
```

## 6. Smoke test (before any real run)

```bash
./scripts/run_smoke.sh
```

Runs `pytest` (includes an interrupted-run test: resume from the full state, refusal on a changed config),
then `scripts/smoke_test.py`: builds the data-v4 fixture and fixture teacher / WeatherNet caches **in the real
format**, trains 1 epoch at 160 px for every mode on `yolo26n.yaml`, the no-mix E0 run, the `none` / `random`
fog variants and the `yolo26s.yaml` counterpart, evaluates every run on all protocols + OOD and benchmarks the
student. CPU is enough; no token needed.

## 7. Real run, checkpoint / resume, upload

```bash
L="--input-lock configs/input.local.yaml"
./scripts/preflight.sh $L                     # three handoffs (protocol, revisions, mutual consistency, read access), CUDA, pins
./scripts/run_real.sh  $L --mode combined --dry-run
# reference run of the main method, verified and handed off to Member 5:
./scripts/run_real.sh  $L --mode combined --arch yolo26s.pt --name E5-ref --publish [--profile rtx-4090]
# other single runs (verified, not published):
./scripts/run_real.sh  $L --mode none  --no-mixed-weather --name E0
./scripts/run_real.sh  $L --mode equal --name E2
./scripts/run_real.sh  $L --mode combined --arch yolo26n.pt --name N5
./scripts/run_real.sh  $L --mode none  --fog-variant random --name F1
```

Transaction (`/workspace/weather-kd-distill/runs/<run-id>/run.json`): `preflight` → `train-<name>` →
`verify-<name>` → (`--publish`) `publish-<name>` → `SUCCESS`. Output of a run: `out/<lock-id>/<name>/`.

* **Resume:** run the same command with `--resume`. After every epoch the run writes `resume.pt` with the
  student, gate, optimizer, scheduler, AMP scaler, EMA, epoch, best score, loader and RNG state, plus a
  fingerprint of the config and of the three handoffs. A changed config or handoff is refused
  (`ResumeMismatchError`): start over with `--new-run`.
* `./scripts/status.sh` prints the open run, the last step, each student run (finished / resumable) and the
  resume command.
* `--profile rtx-4090` applies [configs/gpu-profiles/rtx-4090.yaml](configs/gpu-profiles/rtx-4090.yaml);
  its values are **not benchmarked**.

Manual tools (same input lock): `python scripts/evaluate_student.py --checkpoint <run>/best.pt --manifests
bdd_test bdd_real_fog_test synthetic_rain_fog_test synthetic_snow_fog_test`,
`python scripts/benchmark_student.py --checkpoint <run>/best.pt --device cuda`,
`python scripts/demo.py --checkpoint <run>/best.pt --inputs some.jpg --out /workspace/weather-kd-distill/demo`.

## 8. Verify and hand off

`verify-<name>` (and again before publishing) checks: the run finished; it was trained on exactly the
revisions of the three handoffs; `best.pt` is student-only and runs teacher-free inference; every `alpha` row
of `gate_stats.jsonl` is a softmax over the four teachers and `lambda_KD` stays in [0, 1]. Cache alignment
(every training image id present in the teacher and WeatherNet caches, built from the same data revision) is
enforced when training starts. Then:

```bash
python -m wkd_data.handoff validate --input /workspace/handoffs/handoff-distill-v4.yaml --kind distill --remote
```

Send `handoff-distill-v4.yaml` to Member 5. Publish only from a clean, committed checkout: the handoff records
the commit Member 5 will install.

## 9. Troubleshooting and safe cleanup

| Symptom | Fix |
|---|---|
| `input lock rejected: ... inconsistent` | teachers / WeatherNet built from another data revision: ask the owner for a matching handoff |
| `distill.teachers must be exactly [T_benign, T_rain, T_fog, T_snow]` | old config (`T_clear`, `T_all`): migrate it |
| `hard teacher selection (mode 'single') was removed in v4` | remove `mode: single` / `single_teacher` |
| `manifests.val=... is not a student_* manifest` | test, OOD and teacher manifests never train or select a student |
| `synthetic_fog_mode ... was removed` | use `--fog-variant` (offline Module-1 manifest) |
| `ContractError: ... built from data revision X, not Y` | artifacts of different revisions: re-pin via new handoffs |
| `ResumeMismatchError` | the config or a handoff changed: `--new-run` |
| `repository is dirty` at publish | commit (and push) your code first |
| gate-collapse warning | not automatically a bug: inspect `gate_stats.jsonl` and document or fix it |

Cleanup: after `SUCCESS` and the remote validation, `resume.pt` and `last.pt` of finished runs may be deleted.
Keep the published run folder until Member 5 confirms the handoff.
