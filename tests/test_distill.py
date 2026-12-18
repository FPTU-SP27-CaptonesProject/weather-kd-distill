import copy
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from wkd_data.caches import load_detection_cache
from wkd_data.constants import TEACHERS
from wkd_distill.data import StudentDataset, check_augmentations, hflip_boxes, teacher_utility
from wkd_distill.gate import (LAMBDA_RULE, MODES, WEATHER_INPUT, GateMonitor, TeacherGate, gate_loss, lambda_loss,
                              lambda_target)
from wkd_distill.losses import fcos_assign
from wkd_distill.model import IncompatibleCheckpointError, load_student
from wkd_distill.train import DistillConfigError, kd_batch_loss, select_fog_manifest, train, validate_distill_config

SRC = Path(__file__).resolve().parents[1] / "src" / "wkd_distill"


# ----------------------------------------------------------------------------- plan-required tests (v4)
def test_lambda_kd_is_utility_supervised_and_can_switch_kd_off():
    # target = best available teacher utility per image
    tgt, mask = lambda_target(np.array([[0.1, 0.9, 0.0, 0.2], [0.0, 0.0, 0.0, 0.0], [0.3, 0.3, 0.3, 0.3]]))
    np.testing.assert_allclose(tgt, [0.9, 0.0, 0.3])
    assert mask.tolist() == [1, 1, 1]
    # learned head (combined): lambda learns to switch KD off where no teacher is useful
    torch.manual_seed(0)
    g = TeacherGate(TEACHERS, 4, 2, "combined")
    opt = torch.optim.Adam(g.parameters(), lr=1e-2)
    n = 256
    useful = torch.rand(n) < 0.5
    rel = torch.rand(n, len(TEACHERS), 2) * 0.1
    rel[useful] += 0.8
    w = torch.rand(n, 4)
    t, m = useful.float(), torch.ones(n)
    for _ in range(300):
        _, lam = g(w, rel)
        loss = lambda_loss(lam, t, m)
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, lam = g(w, rel)
    assert lam[~useful].mean() < 0.1 and lam[useful].mean() > 0.9
    # lambda = 0 removes the KD term completely (no gradient into the student from teachers)
    preds_dummy = {"one2many": None}

    class _M:
        def decoded(self, preds, br):
            return {"logits": torch.ones(2, 4, 3, requires_grad=True)}
    kd = kd_batch_loss(_M(), preds_dummy, {"teachers": [[{}] * 4] * 2}, torch.full((2, 4), 1 / 4),
                       torch.zeros(2), {"kd_branches": ["one2many"]}, 1.0, "cpu")
    assert float(kd.detach()) == 0.0


def test_alpha_is_soft_over_exactly_four_teachers():
    k = len(TEACHERS)
    assert TEACHERS == ["T_benign", "T_rain", "T_fog", "T_snow"]
    assert "single" not in MODES and set(MODES) == {"none", "equal", "weather", "reliability", "combined", "oracle"}
    for mode in MODES:
        g = TeacherGate(TEACHERS, 4, 6, mode)
        alpha, lam = g(torch.rand(5, 4), torch.rand(5, k, 6))
        assert alpha.shape == (5, k) and torch.allclose(alpha.sum(1), torch.ones(5)) and lam.shape == (5,)
        assert float(alpha.detach().min()) > 0, f"{mode}: hard selection is not allowed"
    assert LAMBDA_RULE["equal"] == "one" and LAMBDA_RULE["none"] == "zero"
    assert all(LAMBDA_RULE[m] == "learned" for m in ("weather", "reliability", "combined", "oracle"))
    assert WEATHER_INPUT == {"weather": "weathernet", "combined": "weathernet", "oracle": "manifest"}
    with pytest.raises(ValueError):
        TeacherGate(TEACHERS + ["T_all"], 4, 6, "equal")
    with pytest.raises(ValueError):
        TeacherGate(TEACHERS, 4, 6, "single")


def test_gate_inputs_are_stop_gradient():
    g = TeacherGate(TEACHERS, 4, 3, "combined")
    w = torch.rand(3, 4, requires_grad=True)
    rel = torch.rand(3, len(TEACHERS), 3, requires_grad=True)
    alpha, lam = g(w, rel)
    (alpha.sum() + lam.sum()).backward()
    assert w.grad is None and rel.grad is None
    assert all(p.grad is not None for p in g.parameters())


def test_oracle_mode_uses_manifest_weather(smoke_cfg):
    cfg = copy.deepcopy(smoke_cfg)
    cfg["distill"]["mode"] = "oracle"
    cfg["student"]["input_size"] = 128
    s = train(cfg)
    assert s["weather_input"] == "manifest" and s["weather_artifact"] is None and s["lambda_rule"] == "learned"


@pytest.mark.parametrize("arch", ["yolo26n.yaml", "yolo26s.yaml"])
def test_yolo26s_and_yolo26n_load_and_train_on_fixture(smoke_cfg, arch):
    cfg = copy.deepcopy(smoke_cfg)
    cfg["student"]["arch"] = arch
    cfg["student"]["input_size"] = 128
    s = train(cfg)
    assert s["student_arch"] == arch and s["teachers"] == TEACHERS and s["lambda_rule"] == "learned"
    assert np.isfinite(s["best_val_mAP50_95"])
    model, meta = load_student(Path(cfg["output"]["path"]) / "best.pt")
    assert meta["arch"] == arch and meta["inference_protocol"] == "yolo26-end2end-topk-v1"
    dets = model.predict(torch.rand(1, 3, 128, 128))
    assert set(dets[0]) >= {"boxes", "scores", "labels"}


def test_hflip_transforms_gt_and_cached_teacher_boxes_identically(release, artifacts):
    rows = [r for r in release.manifest("student_train") if r["boxes"]][:4]
    d = artifacts / "teachers" / "teacher_targets" / release.manifest_version / "student_train"
    caches = {t: load_detection_cache(d / f"{t}.npz") for t in TEACHERS}
    kw = dict(teacher_names=TEACHERS, teacher_caches=caches, teacher_min_score=0.0)
    plain = StudentDataset(release, rows, 160, train=True, hflip=0.0, **kw)
    flip = StudentDataset(release, rows, 160, train=True, hflip=1.0, **kw)
    for i in range(len(rows)):
        a, b = plain[i], flip[i]
        assert b["flipped"] and not a["flipped"]
        assert torch.equal(b["image"], a["image"].flip(-1))
        np.testing.assert_allclose(b["boxes"].numpy(), hflip_boxes(a["boxes"].numpy(), 160), atol=1e-4)
        for ta, tb in zip(a["teachers"], b["teachers"]):
            np.testing.assert_allclose(tb["boxes"].numpy(), hflip_boxes(ta["boxes"].numpy(), 160), atol=1e-4)
            assert torch.equal(ta["probs"], tb["probs"]) and torch.equal(ta["box_quality"], tb["box_quality"])
    with pytest.raises(ValueError):
        check_augmentations({"hflip": 0.5, "mosaic": 1.0})


def test_module4_has_no_online_weather_synthesis():
    banned = re.compile(r"random_fog\b|RandomFog|apply_fog|add_fog|synthesize|depth_fog|albumentations|import cv2|"
                        r"atmospheric|transmission", re.I)
    hits = [f"{p.name}:{i}" for p in SRC.glob("*.py") for i, line in enumerate(p.read_text("utf-8").splitlines(), 1)
            if banned.search(line)]
    assert not hits, hits


# ----------------------------------------------------------------------------- config / artifact contract
def _cfg(**kw):
    cfg = {"distill": {"mode": "combined", "teachers": list(TEACHERS), "fog_variant": "depth"},
           "student": {"family": "ultralytics-yolo26", "arch": "yolo26s.pt"},
           "manifests": {"train": "student_train", "val": "student_val"}, "train": {"augment": {"hflip": 0.5}}}
    for k, v in kw.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    return cfg


@pytest.mark.parametrize("bad", [
    {"distill__teachers": TEACHERS + ["T_all"]},
    {"distill__synthetic_fog_mode": "random"},
    {"student__arch": "yolo11n.pt"},
    {"student__arch": "mobilenet_v3"},
    {"train__mosaic": 1.0},
    {"train__augment": {"hflip": 0.5, "hsv": 0.2}},
    {"manifests__val": "undefined_weather_ood_test"},
    {"distill__mode": "single"},
    {"distill__single_teacher": "T_rain"},
    {"distill__teachers": ["T_clear", "T_rain", "T_fog", "T_snow"]},
    {"manifests__val": "teacher_benign_val"},
    {"manifests__val": "bdd_real_fog_test"},
    {"manifests__train": "student_train_nomix"},
    {"distill__mixed_weather": False, "distill__fog_variant": "random"},
])
def test_config_rejects_non_v4_constructs(bad):
    with pytest.raises((DistillConfigError, ValueError)):
        validate_distill_config(_cfg(**bad))


def test_fog_variant_and_mixed_weather_select_offline_manifest():
    for v, man in (("none", "student_train_fog_none"), ("random", "student_train_fog_random"), ("depth", "student_train")):
        cfg = select_fog_manifest(_cfg(distill__fog_variant=v))
        assert cfg["manifests"]["train"] == man
        validate_distill_config(cfg)
    cfg = select_fog_manifest(_cfg(distill__mixed_weather=False))       # E0
    assert cfg["manifests"]["train"] == "student_train_nomix"
    validate_distill_config(cfg)


def test_v1_checkpoint_rejected(tmp_path):
    p = tmp_path / "v1.pt"
    torch.save({"model": {}, "meta": {"arch": "fcos_mobilenet_v3"}}, p)
    with pytest.raises(IncompatibleCheckpointError):
        load_student(p)


# ----------------------------------------------------------------------------- unit behaviour
def test_fcos_assign_inside_and_smallest_area():
    pts = torch.tensor([[10.0, 10.0], [50.0, 50.0], [200.0, 200.0]])
    strides = torch.tensor([8.0, 8.0, 8.0])
    levels = torch.zeros(3, dtype=torch.long)
    boxes = torch.tensor([[0.0, 0.0, 60.0, 60.0], [0.0, 0.0, 20.0, 20.0]])
    m = fcos_assign(pts, strides, levels, boxes)
    assert m[0] == 1 and m[2] == -1


def test_weather_gate_learns_weather_to_teacher_mapping():
    torch.manual_seed(0)
    g = TeacherGate(TEACHERS, 4, 1, "weather")
    opt = torch.optim.Adam(g.parameters(), lr=1e-2)
    k = len(TEACHERS)                                         # [T_benign, T_rain, T_fog, T_snow]
    probe = torch.eye(4)                                      # p_weather = [benign, rain, fog, snow]
    w = probe.repeat(30, 1)
    util = torch.eye(k).repeat(30, 1)
    for _ in range(200):
        a, _ = g(w, torch.zeros(len(w), k, 1))
        loss = gate_loss(a, util, 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    a, _ = g(probe, torch.zeros(k, k, 1))
    assert a.argmax(1).tolist() == [0, 1, 2, 3]


def test_collapse_monitor():
    m = GateMonitor(TEACHERS)
    m.add(torch.tensor([[0.94, 0.02, 0.02, 0.02]] * 10), [{"weather": "benign"}] * 10, torch.zeros(10))
    s = m.summary()
    assert s["collapse"]["collapsed"] and s["per_weather_mean_alpha"]["benign"]["lambda_kd"] == 0.0


def test_teacher_utility():
    det = {"boxes": np.array([[0, 0, 10, 10]], float), "labels": np.array([1]), "scores": np.array([0.9])}
    assert teacher_utility(det, [[0, 0, 10, 10]], [1], conf=0.25) == 1.0
    assert teacher_utility(det, [[0, 0, 10, 10]], [2], conf=0.25) == 0.0
    empty = {"boxes": np.zeros((0, 4)), "labels": np.zeros(0, int), "scores": np.zeros(0)}
    assert teacher_utility(empty, [], [], conf=0.25) == 1.0


# ----------------------------------------------------------------------------- Vast.ai resume
def test_interrupted_run_resumes_from_full_state_and_refuses_other_inputs(smoke_cfg, monkeypatch):
    import json

    import wkd_distill.train as T
    from wkd_data.resume import ResumeMismatchError

    cfg = copy.deepcopy(smoke_cfg)
    cfg["student"]["input_size"] = 128
    cfg["train"]["epochs"] = 2
    cfg["distill"]["mode"] = "combined"
    real, calls = T.predict_rows, {"n": 0}

    def preempted(*a, **k):                       # the instance dies during the 2nd epoch's validation
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated preemption")
        return real(*a, **k)

    monkeypatch.setattr(T, "predict_rows", preempted)
    with pytest.raises(KeyboardInterrupt):
        train(copy.deepcopy(cfg))
    out = Path(cfg["output"]["path"])
    st = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
    assert st["epoch"] == 0
    assert {"model", "gate", "optimizer", "scheduler", "scaler", "ema", "rng", "loader_rng", "fingerprint"} <= set(st)
    monkeypatch.setattr(T, "predict_rows", real)
    other = copy.deepcopy(cfg)
    other["train"]["resume"] = True
    other["distill"]["kd_weight"] = 2.0              # a different run must not continue this state
    with pytest.raises(ResumeMismatchError):
        train(other)
    good = copy.deepcopy(cfg)
    good["train"]["resume"] = True
    s = train(good)
    epochs = [json.loads(x)["epoch"] for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert epochs == [0, 1] and s["epochs"] == 2 and s["resume_fingerprint"] == st["fingerprint"]


def test_v6_box_depth_manifest():
    from wkd_distill.data import train_manifest_for

    assert train_manifest_for({"fog_variant": "box_depth"}) == "student_train"
    assert train_manifest_for({"fog_variant": "depth", "mixed_weather": False}) == "student_train_nomix"
    with pytest.raises(ValueError):   # data-v6: no mixed weather, E0 merged into E1
        train_manifest_for({"fog_variant": "box_depth", "mixed_weather": False})
