"""YOLO26 student training for every --distill-mode (one code path, protocol v4).

    L = L_det (native YOLO26) + kd_weight * mean_i[ lambda_kd_i * sum_k alpha_ik * L_kd(i, k) ]
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from wkd_data.config import config_sha256
from wkd_data.constants import TEACHERS, WEATHER_LABELS
from wkd_data.detect_protocol import DETECTOR_FAMILY, INFERENCE_PROTOCOL
from wkd_data.metrics import evaluate_grouped, flatten_metrics
from wkd_data.reader import DataRelease
from wkd_data.release import build_release, installed_vcs_commit, package_versions, write_release
from wkd_data.resume import fingerprint, load_resume, rng_state, save_atomic, set_rng_state, truncate_jsonl
from wkd_data.utils import seed_everything, write_json

from .artifacts import load_artifacts
from .data import FOG_VARIANT_MANIFESTS, StudentDataset, train_manifest_for, check_augmentations, collate, yolo_batch
from .gate import MODES, WEATHER_INPUT, GateMonitor, TeacherGate, gate_loss, lambda_loss
from .losses import kd_loss_per_image
from .model import KD_BRANCHES, build_student, save_student

LOG = logging.getLogger("wkd.distill")
STUDENT_ARCHS = {"yolo26s.pt": "primary", "yolo26n.pt": "capacity_ablation"}


class DistillConfigError(ValueError):
    pass


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def validate_distill_config(cfg: dict) -> None:
    """Refuse every construct outside protocol v4: other teacher sets, hard teacher selection, non-YOLO26
    students, online weather synthesis, geometric augmentations that cached teacher boxes cannot follow, and
    test / OOD / teacher manifests in training or selection."""
    d, s = cfg["distill"], cfg["student"]
    if d.get("mode") not in MODES:
        raise DistillConfigError(f"distill.mode must be one of {MODES}")
    if list(d.get("teachers", [])) != TEACHERS:
        raise DistillConfigError(f"distill.teachers must be exactly {TEACHERS} (no T_all)")
    if "single_teacher" in d or d.get("mode") == "single":
        raise DistillConfigError("hard teacher selection (mode 'single') was removed in v4: the gate routes softly")
    if "synthetic_fog_mode" in d:
        raise DistillConfigError("distill.synthetic_fog_mode (online fog) was removed in v2: use distill.fog_variant "
                                 "to select an offline Module-1 manifest")
    try:
        expected = train_manifest_for(d)
    except ValueError as e:
        raise DistillConfigError(str(e)) from None
    if cfg["manifests"]["train"] != expected:
        raise DistillConfigError(f"fog_variant {d.get('fog_variant', 'depth')!r} / mixed_weather "
                                 f"{d.get('mixed_weather', True)} trains on {expected}, not {cfg['manifests']['train']}")
    for k in ("train", "val"):
        if not cfg["manifests"][k].startswith("student_"):
            raise DistillConfigError(f"manifests.{k}={cfg['manifests'][k]} is not a student_* manifest "
                                     "(locked test / OOD / teacher manifests never train or select a student)")
    if s.get("family") != DETECTOR_FAMILY or "yolo26" not in str(s.get("arch", "")).lower():
        raise DistillConfigError(f"student must be {DETECTOR_FAMILY} (yolo26s.pt / yolo26n.pt), got {s.get('arch')}")
    if not cfg.get("smoke") and s["arch"] not in STUDENT_ARCHS:
        raise DistillConfigError(f"student.arch must be one of {sorted(STUDENT_ARCHS)}")
    check_augmentations(cfg["train"].get("augment"))
    for key in ("mosaic", "mixup", "hsv", "random_crop", "perspective"):
        if cfg["train"].get(key):
            raise DistillConfigError(f"train.{key} is not allowed with cached teacher targets")


def select_fog_manifest(cfg: dict) -> dict:
    cfg["manifests"]["train"] = train_manifest_for(cfg["distill"])
    return cfg


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.9998, tau: float = 2000):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates, self.decay, self.tau = 0, decay, tau

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


@torch.no_grad()
def predict_rows(model, release: DataRelease, rows: list[dict], input_size: int, device, conf_min: float = 0.05,
                 max_det: int = 100, batch_size: int = 16, workers: int = 0) -> dict[str, dict]:
    """Student predictions (shared end-to-end protocol) in ORIGINAL image coordinates, keyed by sample_id."""
    from wkd_data.preprocess import boxes_from_letterbox, letterbox

    ds = StudentDataset(release, rows, input_size, train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate)
    model.eval()
    out = {}
    pad = int(release.preprocessing.get("pad_value", 114))
    for batch in dl:
        dets = model.predict(batch["image"].to(device), conf_min, max_det)
        for d, idx in zip(dets, batch["index"].tolist()):
            r = rows[idx]
            info = letterbox(np.zeros((r["height"], r["width"], 3), np.uint8), input_size, pad)[1]
            out[r["sample_id"]] = {"boxes": boxes_from_letterbox(d["boxes"].float().cpu().numpy(), info),
                                   "scores": d["scores"].float().cpu().numpy(),
                                   "labels": d["labels"].cpu().numpy()}
    return out


def kd_batch_loss(model, preds: dict, batch: dict, alpha: torch.Tensor, lam: torch.Tensor, dcfg: dict,
                  size_scale: float, device) -> torch.Tensor:
    """mean_i lambda_i * sum_k alpha_ik * L_kd(i, k), averaged over the distilled branches (alpha/lambda detached)."""
    temp, box_w = float(dcfg.get("temperature", 2.0)), float(dcfg.get("box_weight", 1.0))
    branches = [b for b in dcfg.get("kd_branches", list(KD_BRANCHES)) if b in preds]
    decs = [{k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
             for k, v in model.decoded(preds, br).items()} for br in branches]
    a, lam = alpha.detach(), lam.detach()
    per_img = []
    for b in range(a.shape[0]):
        if float(lam[b]) <= 0.0:
            per_img.append(decs[0]["logits"][b].sum() * 0.0)
            continue
        terms = []
        for k in range(a.shape[1]):
            if float(a[b, k]) <= 0.0:
                continue
            td = batch["teachers"][b][k]
            lk = torch.stack([kd_loss_per_image(dec, b, td["boxes"].to(device), td["probs"].to(device),
                                                td["quality"].to(device), td["box_quality"].to(device), temp, box_w,
                                                size_scale=size_scale) for dec in decs]).mean()
            terms.append(a[b, k] * lk)
        per_img.append(lam[b] * torch.stack(terms).sum())
    return torch.stack(per_img).mean()


def train(cfg: dict) -> dict:
    """Train one student run; returns the run summary (also written to <output.path>/summary.json)."""
    seed = int(cfg["seed"])
    seed_everything(seed)
    smoke = bool(cfg.get("smoke", False))
    select_fog_manifest(cfg)
    validate_distill_config(cfg)
    out_dir = Path(cfg["output"]["path"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dcfg, tcfg, scfg, gcfg = cfg["distill"], cfg["train"], cfg["student"], cfg["gate"]
    mode = dcfg["mode"]
    release = DataRelease.from_config(cfg)
    input_size = int(scfg["input_size"])
    profile = cfg["data"].get("profile", "v4")                  # v4 (data-v4) or v6 (data-v6)
    release.check_profile(profile, input_size=None if smoke else input_size, allow_fixture=smoke)
    limit = cfg.get("max_samples_per_manifest")
    man = cfg["manifests"]
    train_rows = release.manifest(man["train"], limit=limit)
    val_rows = release.manifest(man["val"], limit=limit)
    if any(r.get("weather_protocol", r["weather"]) == "undefined" for r in train_rows + val_rows):
        raise DistillConfigError("undefined-weather (OOD) rows found in the training/selection manifests")
    teachers = list(TEACHERS) if mode != "none" else []
    need_weather = WEATHER_INPUT.get(mode) == "weathernet"   # frozen WeatherNet probabilities (cached)
    t_art, w_art = load_artifacts(cfg, release, need_teachers=bool(teachers), need_weather=need_weather)
    caches, rel_feats, feat_names = ({}, None, [])
    if teachers:
        caches, rel_feats, feat_names = t_art.load(man["train"], teachers, train_rows, allow_subset=bool(limit))
    weather = w_art.load(man["train"], train_rows, allow_subset=bool(limit)) if w_art else None
    if WEATHER_INPUT.get(mode) == "manifest":  # E6 oracle: ground-truth multi-hot from the manifest (diagnostic)
        weather = np.asarray([r["weather_multihot"] for r in train_rows], np.float32).clip(0, 1)
    train_ds = StudentDataset(
        release, train_rows, input_size, train=True, teacher_names=teachers, teacher_caches=caches,
        reliability=rel_feats, weather=weather, teacher_min_score=dcfg.get("teacher_min_score", 0.05),
        utility_conf=gcfg.get("utility_conf", 0.25), hflip=float((tcfg.get("augment") or {}).get("hflip", 0.0)),
        seed=seed)
    device = resolve_device(tcfg.get("device", "auto"))
    LOG.info("run %s | student=%s mode=%s fog_variant=%s | train=%d val=%d | device=%s", out_dir.name, scfg["arch"],
             mode, dcfg.get("fog_variant", "depth"), len(train_ds), len(val_rows), device)
    if teachers:
        LOG.info("mean per-image teacher utility (F1@0.5 vs GT): %s",
                 dict(zip(teachers, np.round(train_ds.utility.mean(0), 4).tolist())))

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=tcfg.get("workers", 0),
                        collate_fn=collate, drop_last=len(train_ds) > tcfg["batch_size"], generator=g,
                        pin_memory=device.type == "cuda")
    epochs = int(tcfg["epochs"])
    model = build_student(scfg, release.num_classes, release.classes, epochs, smoke).to(device)
    if list(release.weather_labels) != WEATHER_LABELS:
        raise DistillConfigError(f"release weather labels {release.weather_labels} != {WEATHER_LABELS}")
    gate = TeacherGate(TEACHERS, len(WEATHER_LABELS), len(feat_names) or 1, mode,
                       hidden=gcfg.get("hidden", 32), temperature=gcfg.get("temperature", 1.0),
                       floor=gcfg.get("floor", 0.02)).to(device)
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": tcfg["lr"]}]
    if gate.learned:
        params.append({"params": gate.parameters(), "lr": gcfg.get("lr", 1e-3), "weight_decay": 0.0})
    if tcfg.get("optimizer", "sgd") == "sgd":
        opt = torch.optim.SGD(params, lr=tcfg["lr"], momentum=tcfg.get("momentum", 0.937),
                              weight_decay=tcfg.get("weight_decay", 5e-4), nesterov=True)
    else:
        opt = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 5e-4))
    total = max(1, epochs * len(loader))
    warm = min(int(tcfg.get("warmup_iters", 500)), total // 3)
    mlr = tcfg.get("min_lr_ratio", 0.01)
    lr_lambda = lambda it: (it + 1) / max(1, warm) if it < warm else \
        0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * (1 - mlr) + mlr  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda" and tcfg.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model) if tcfg.get("ema", True) else None
    monitor = GateMonitor(TEACHERS)
    kd_w = float(dcfg.get("kd_weight", 1.0))
    size_scale = input_size / 640.0
    conf_min, max_det = float(scfg.get("conf_min", 0.05)), int(scfg.get("max_det", 100))
    best, best_epoch, it = -1.0, -1, 0
    collapse_events = []
    # ---- resume: full state + fingerprint of config and input handoffs (refused if they differ)
    resume_path, fp, start_epoch = out_dir / "resume.pt", fingerprint(cfg), 0
    st = load_resume(resume_path, fp) if tcfg.get("resume") else None
    if st is not None:
        model.load_state_dict(st["model"])
        gate.load_state_dict(st["gate"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        if ema and st.get("ema") is not None:
            ema.ema.load_state_dict(st["ema"])
            ema.updates = st["ema_updates"]
        best, best_epoch, it, collapse_events = st["best"], st["best_epoch"], st["iteration"], st["collapse_events"]
        g.set_state(st["loader_rng"])
        set_rng_state(st["rng"])
        start_epoch = int(st["epoch"]) + 1
        model.ensure_criterion()
        for _ in range(start_epoch):           # replay the one-to-many -> one-to-one loss schedule
            model.end_epoch()
        for name in ("metrics.jsonl", "gate_stats.jsonl"):
            truncate_jsonl(out_dir / name, start_epoch)
        LOG.info("resumed %s at epoch %d/%d (fingerprint %s)", out_dir.name, start_epoch, epochs, fp[:12])
    metrics_log = open(out_dir / "metrics.jsonl", "a" if st is not None else "w", encoding="utf-8")
    gate_log = open(out_dir / "gate_stats.jsonl", "a" if st is not None else "w", encoding="utf-8")
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, sort_keys=False)

    for epoch in range(start_epoch, epochs):
        model.train()
        gate.train()
        train_ds.set_epoch(epoch)
        monitor.reset()
        sums = {"det": 0.0, "kd": 0.0, "gate": 0.0, "lambda": 0.0, "n": 0}
        t0 = time.time()
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                preds = model(imgs)
                det, _ = model.detection_loss(preds, yolo_batch(imgs, batch["boxes"], batch["labels"]))
            loss = det
            kd_val = torch.zeros((), device=device)
            g_val = torch.zeros((), device=device)
            l_val = torch.zeros((), device=device)
            if teachers:
                rel = batch["reliability"].to(device)
                wth = batch["weather"].to(device)
                alpha, lam = gate(wth, rel)
                if gate.mlp is not None:
                    g_val = gate_loss(alpha, batch["utility"].to(device), gcfg.get("utility_temperature", 0.1),
                                      gcfg.get("entropy_weight", 0.0))
                if gate.lambda_head is not None:
                    l_val = lambda_loss(lam, batch["lambda_target"].to(device), batch["lambda_mask"].to(device))
                loss = loss + gcfg.get("loss_weight", 1.0) * g_val + gcfg.get("lambda_loss_weight", 1.0) * l_val
                kd_val = kd_batch_loss(model, preds, batch, alpha, lam, dcfg, size_scale, device)
                loss = loss + kd_w * kd_val
                monitor.add(alpha, batch["meta"], lam)
                sums["lambda"] += float(lam.detach().mean())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 10.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            it += 1
            sums["det"] += float(det.detach())
            sums["kd"] += float(kd_val.detach())
            sums["gate"] += float(g_val.detach() + l_val.detach())
            sums["n"] += 1
            if not np.isfinite(float(loss.detach())):
                raise FloatingPointError(f"non-finite loss at iteration {it}")
        model.end_epoch()
        n = max(1, sums["n"])
        rec = {"epoch": epoch, "iters": it, "lr": sched.get_last_lr()[0], "loss_det": sums["det"] / n,
               "loss_kd": sums["kd"] / n, "loss_gate": sums["gate"] / n, "mean_lambda_kd": sums["lambda"] / n,
               "time_s": round(time.time() - t0, 2)}
        if teachers:
            gs = monitor.summary(gcfg.get("collapse_alpha", 0.9), gcfg.get("collapse_frac", 0.95))
            gs["epoch"] = epoch
            gate_log.write(json.dumps(gs) + "\n")
            gate_log.flush()
            rec["gate_mean_alpha"] = gs["mean_alpha"]
            rec["gate_selection_histogram"] = gs["selection_histogram"]
            if gate.mlp is not None and gs["collapse"]["collapsed"]:
                collapse_events.append({"epoch": epoch, **gs["collapse"]})
        if (epoch + 1) % int(tcfg.get("eval_interval", 1)) == 0 or epoch == epochs - 1:
            eval_model = ema.ema if ema else model
            preds_v = predict_rows(eval_model, release, val_rows, input_size, device, conf_min, max_det,
                                   tcfg.get("eval_batch_size", 16), tcfg.get("workers", 0))
            res = evaluate_grouped(val_rows, preds_v, release.num_classes, group_key="weather_protocol",
                                   class_names=release.classes)
            rec["val"] = {grp: flatten_metrics(m) for grp, m in res.items()}
            score = res["all"]["mAP50_95"]
            score = -1.0 if not np.isfinite(score) else score
            if score > best or best_epoch < 0:
                best, best_epoch = score, epoch
                save_student(out_dir / "best.pt", eval_model, _student_meta(cfg, release, epoch, rec))
                if gate.learned:
                    torch.save({"state_dict": gate.state_dict(), "mode": mode, "teachers": teachers,
                                "feature_names": feat_names}, out_dir / "gate.pt")
        LOG.info("epoch %d: %s", epoch, {k: v for k, v in rec.items() if k != "val"} | (
            {"val_mAP50_95": rec["val"]["all"]["mAP50_95"]} if "val" in rec else {}))
        metrics_log.write(json.dumps(rec) + "\n")
        metrics_log.flush()
        save_atomic({"fingerprint": fp, "epoch": epoch, "iteration": it, "model": model.state_dict(),
                     "gate": gate.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), "ema": ema.ema.state_dict() if ema else None,
                     "ema_updates": ema.updates if ema else 0, "best": best, "best_epoch": best_epoch,
                     "collapse_events": collapse_events, "loader_rng": g.get_state(), "rng": rng_state(),
                     "handoffs": {k: v["artifact"]["revision"] for k, v in (cfg.get("_handoffs") or {}).items()}},
                    resume_path)
    save_student(out_dir / "last.pt", ema.ema if ema else model, _student_meta(cfg, release, epochs - 1, {}))
    metrics_log.close()
    gate_log.close()

    collapse = {"events": collapse_events, "action": gcfg.get("collapse_action", "warn"),
                "documented_reason": gcfg.get("collapse_reason")}
    final_collapsed = bool(collapse_events and collapse_events[-1]["epoch"] == epochs - 1)
    if final_collapsed and not gcfg.get("collapse_reason"):
        msg = (f"gate collapse: {collapse_events[-1]['frac_images_routed_confidently']:.1%} of images routed to "
               f"{collapse_events[-1]['dominant_teacher']} (set gate.collapse_reason to document it)")
        if collapse["action"] == "fail":
            raise RuntimeError(msg)
        LOG.warning(msg)
    summary = {
        "run": out_dir.name, "mode": mode, "teachers": teachers, "fog_variant": dcfg.get("fog_variant", "depth"),
        "train_manifest": man["train"], "student_arch": scfg["arch"],
        "student_role": STUDENT_ARCHS.get(scfg["arch"], "smoke"), "seed": seed,
        "best_epoch": best_epoch, "best_val_mAP50_95": best, "checkpoint": "best.pt", "epochs": epochs,
        "n_train": len(train_ds), "n_val": len(val_rows), "gate_collapse": collapse, "final_gate_collapsed": final_collapsed,
        "lambda_rule": gate.lambda_rule, "weather_input": WEATHER_INPUT.get(mode, "none"),
        "mixed_weather": bool(dcfg.get("mixed_weather", True)),
        "inference_protocol": INFERENCE_PROTOCOL, "pretrained_weights": getattr(model, "pretrained", None),
        "resume_fingerprint": fp, "input_handoffs": {k: v["artifact"]["revision"] for k, v in
                                                     (cfg.get("_handoffs") or {}).items()},
        "data": release.as_input_artifact(),
        "teachers_artifact": t_art.describe() if t_art else None,
        "weather_artifact": w_art.describe() if w_art else None,
        "distill_code_commit": installed_vcs_commit("weather-kd-distill"),
        "ultralytics_version": package_versions(["ultralytics"])["ultralytics"],
        "config_sha256": config_sha256({k: v for k, v in cfg.items() if not k.startswith("_")}),
    }
    write_json(out_dir / "summary.json", summary)
    inputs = [release.as_input_artifact()]
    for art in (t_art, w_art):
        if art:
            d = art.describe()
            inputs.append({"repo_id": d["repo_id"], "revision": d["revision"], "repo_type": "model", "path": d["path"]})
    write_release(out_dir / "release.json", build_release(
        "student", cfg.get("artifact_version", "v4"), inputs, summary["config_sha256"], seed,
        source_dir=Path(__file__).parent,
        extra={"protocol": release.release["protocol"], "family": DETECTOR_FAMILY, "student_arch": scfg["arch"], "mode": mode,
               "teachers": teachers, "fog_variant": summary["fog_variant"], "train_manifest": man["train"],
               "weather_input": summary["weather_input"], "diagnostic_only": mode == "oracle",
               "inference_protocol": INFERENCE_PROTOCOL,
               "smoke": smoke}, extra_packages=["ultralytics"]))
    return summary


def _student_meta(cfg: dict, release: DataRelease, epoch: int, rec: dict) -> dict:
    s = cfg["student"]
    return {"epoch": epoch, "classes": release.classes, "class_map_version": release.class_map["version"],
            "input_size": int(s["input_size"]), "preprocessing": release.preprocessing,
            "decode": {"conf_min": float(s.get("conf_min", 0.05)), "max_det": int(s.get("max_det", 100))},
            "distill_mode": cfg["distill"]["mode"], "fog_variant": cfg["distill"].get("fog_variant", "depth"),
            "data": release.as_input_artifact(), "val": rec.get("val", {}).get("all")}
