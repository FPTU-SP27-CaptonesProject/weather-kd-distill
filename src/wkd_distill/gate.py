"""Teacher weighting for every --distill-mode, through one code path (protocol v4).

There is no universal teacher and no hard selection.  The gate outputs, per image,

    alpha     = softmax over the four teachers [T_benign, T_rain, T_fog, T_snow]   (soft routing)
    lambda_kd = sigmoid(l) in [0, 1]                                              (how much KD at all)

and the student loss is ``L = L_det + kd_weight * lambda_kd * sum_k alpha_k * L_kd_k``.

    mode         alpha                                          lambda_kd
    none         -                                              0          (E0 / E1)
    equal        [1/4, 1/4, 1/4, 1/4]                           1          (E2)
    weather      learned gate(p_weather)                        learned    (E3)
    reliability  learned gate(reliability)                      learned    (E4)
    combined     learned gate(p_weather + reliability)          learned    (E5)
    oracle       learned gate(manifest multi-hot + reliability) learned    (E6, diagnostic only)

p_weather = [p_benign, p_rain, p_fog, p_snow] comes from the frozen WeatherNet (stop-gradient: it is a cached
input).  Learned alpha gates are utility-supervised: KL(softmax(u/tau) || alpha) with u the per-image teacher
utility (F1@0.5 of the teacher's confident detections vs GT).  Learned lambda heads are supervised by the best
available teacher utility (max_k u_k): KD is strong when some teacher is actually useful on that image.  Both
alpha and lambda_kd are detached inside the KD loss, so the gate cannot lower the KD loss by switching KD off or
by routing images to the easiest teacher.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from wkd_data.constants import TEACHERS

MODES = ("none", "equal", "weather", "reliability", "combined", "oracle")
LEARNED = ("weather", "reliability", "combined", "oracle")
LAMBDA_RULE = {"none": "zero", "equal": "one", "weather": "learned", "reliability": "learned",
               "combined": "learned", "oracle": "learned"}
WEATHER_INPUT = {"weather": "weathernet", "combined": "weathernet", "oracle": "manifest"}


def _mlp(in_dim: int, hidden: int, out: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


class TeacherGate(nn.Module):
    def __init__(self, teachers: list[str], num_weather: int, num_rel: int, mode: str, hidden: int = 32,
                 temperature: float = 1.0, floor: float = 0.02):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unknown distill mode {mode!r}; choose from {MODES}")
        if list(teachers) != TEACHERS:
            raise ValueError(f"alpha is defined over exactly {TEACHERS}, got {list(teachers)}")
        self.mode, self.teachers, self.k = mode, list(teachers), len(teachers)
        self.use_weather = mode in WEATHER_INPUT
        self.use_rel = mode in ("reliability", "combined", "oracle")
        self.temperature, self.floor = temperature, floor
        in_dim = (num_weather if self.use_weather else 0) + (num_rel if self.use_rel else 0) + self.k
        self.mlp = _mlp(in_dim, hidden) if mode in LEARNED else None
        self.lambda_rule = LAMBDA_RULE[mode]
        lam_dim = (num_weather if self.use_weather else 0) + (self.k * num_rel if self.use_rel else 0)
        self.lambda_head = _mlp(lam_dim, hidden) if self.lambda_rule == "learned" else None

    @property
    def learned(self) -> bool:
        return self.mlp is not None or self.lambda_head is not None

    def alpha(self, weather: torch.Tensor, reliability: torch.Tensor) -> torch.Tensor:
        b, dev = reliability.shape[0], reliability.device
        if self.mode in ("none", "equal"):
            return torch.full((b, self.k), 1.0 / self.k, device=dev)
        parts = []
        weather = weather.detach()  # stop-gradient: WeatherNet is frozen, probabilities are inputs
        reliability = reliability.detach()
        if self.use_weather:
            parts.append(weather[:, None, :].expand(b, self.k, weather.shape[1]))
        if self.use_rel:
            parts.append(reliability)
        parts.append(torch.eye(self.k, device=dev)[None].expand(b, self.k, self.k))
        logits = self.mlp(torch.cat(parts, -1)).squeeze(-1) / self.temperature
        return self.floor + (1 - self.k * self.floor) * torch.softmax(logits, -1)

    def kd_strength(self, weather: torch.Tensor, reliability: torch.Tensor) -> torch.Tensor:
        b, dev = reliability.shape[0], reliability.device
        if self.lambda_rule == "zero":
            return torch.zeros(b, device=dev)
        if self.lambda_rule == "one":
            return torch.ones(b, device=dev)
        parts = []
        if self.use_weather:
            parts.append(weather.detach())
        if self.use_rel:
            parts.append(reliability.detach().reshape(b, -1))
        return torch.sigmoid(self.lambda_head(torch.cat(parts, -1)).squeeze(-1))

    def forward(self, weather: torch.Tensor, reliability: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """weather (B, W), reliability (B, K, F) -> alpha (B, K) rows summing to 1, lambda_kd (B,) in [0, 1]."""
        return self.alpha(weather, reliability), self.kd_strength(weather, reliability)


def utility_target(utility: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(utility / temperature, -1)


def gate_loss(alpha: torch.Tensor, utility: torch.Tensor, temperature: float, entropy_weight: float = 0.0) -> torch.Tensor:
    tgt = utility_target(utility, temperature)
    kl = (tgt * (tgt.clamp_min(1e-8).log() - alpha.clamp_min(1e-8).log())).sum(-1).mean()
    ent = -(alpha * alpha.clamp_min(1e-8).log()).sum(-1).mean()
    return kl - entropy_weight * ent


def lambda_target(utility: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """KD-strength target from teacher utility: max_k u_k (B, K) -> (B,) in [0, 1]; images without GT boxes and
    without teacher detections carry no evidence and are masked."""
    u = np.asarray(utility, np.float32)
    if u.ndim != 2 or u.shape[1] == 0:
        return np.zeros(len(u), np.float32), np.zeros(len(u), np.float32)
    return u.max(1).clip(0, 1).astype(np.float32), np.ones(len(u), np.float32)


def lambda_loss(lam: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy(lam.clamp(1e-6, 1 - 1e-6), target, reduction="none")
    return (bce * mask).sum() / mask.sum().clamp_min(1.0)


class GateMonitor:
    """Per-epoch gate statistics: alpha / lambda_kd means, per-weather means, selection histogram, collapse check."""

    def __init__(self, teacher_names: list[str]):
        self.names = teacher_names
        self.reset()

    def reset(self) -> None:
        self.alphas: list[np.ndarray] = []
        self.lambdas: list[np.ndarray] = []
        self.weathers: list[str] = []

    def add(self, alpha: torch.Tensor, rows_meta: list[dict], lam: torch.Tensor | None = None) -> None:
        self.alphas.append(alpha.detach().float().cpu().numpy())
        lam = torch.ones(alpha.shape[0]) if lam is None else lam
        self.lambdas.append(lam.detach().float().cpu().numpy())
        self.weathers += [m.get("weather_protocol", m["weather"]) for m in rows_meta]

    def summary(self, collapse_alpha: float = 0.9, collapse_frac: float = 0.95) -> dict:
        if not self.alphas:
            return {}
        a = np.concatenate(self.alphas)
        lam = np.concatenate(self.lambdas)
        arg = a.argmax(1)
        hist = {self.names[k]: int((arg == k).sum()) for k in range(len(self.names))}
        ent = -(a * np.log(np.clip(a, 1e-8, 1))).sum(1)
        top = int(np.bincount(arg, minlength=len(self.names)).argmax())
        frac_top_confident = float(((arg == top) & (a.max(1) >= collapse_alpha)).mean())
        per_weather = {}
        weathers = np.asarray(self.weathers)
        for w in sorted(set(self.weathers)):
            m = weathers == w
            per_weather[w] = {self.names[k]: float(a[m, k].mean()) for k in range(len(self.names))} | {
                "lambda_kd": float(lam[m].mean()), "n": int(m.sum())}
        return {
            "n_images": int(len(a)),
            "mean_alpha": {self.names[k]: float(a[:, k].mean()) for k in range(len(self.names))},
            "std_alpha": {self.names[k]: float(a[:, k].std()) for k in range(len(self.names))},
            "mean_lambda_kd": float(lam.mean()),
            "mean_entropy": float(ent.mean()),
            "max_entropy": float(np.log(len(self.names))),
            "selection_histogram": hist,
            "per_weather_mean_alpha": per_weather,
            "collapse": {"dominant_teacher": self.names[top], "frac_images_routed_confidently": frac_top_confident,
                         "collapsed": frac_top_confident >= collapse_frac},
        }
