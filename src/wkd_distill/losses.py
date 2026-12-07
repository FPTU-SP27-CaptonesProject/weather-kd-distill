"""Response-level KD loss from cached teacher detections, on the decoded YOLO26 student branches.

The supervised detection loss is the native Ultralytics YOLO26 loss (see :mod:`wkd_distill.model`).
KD is computed *per image and per teacher* so that the gate weights ``lambda_kd[i] * alpha[i, k]`` can be
applied image by image.  A teacher detection supervises the student anchors chosen by an FCOS-style rule
(inside the box, centre sampling, level size range; smallest box wins):

* classification: soft targets = temperature-softened teacher class-score vector on assigned anchors,
  background elsewhere, with a quality-focal weight;
* box: GIoU to the teacher box, weighted by calibrated confidence x localisation quality.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss

SIZE_RANGES_640 = ((0.0, 64.0), (64.0, 128.0), (128.0, math.inf))


def fcos_assign(points: torch.Tensor, strides: torch.Tensor, levels: torch.Tensor, boxes: torch.Tensor,
                radius: float = 2.5, size_scale: float = 1.0) -> torch.Tensor:
    """For every anchor point, the index of its assigned box (smallest area wins) or -1."""
    n = points.shape[0]
    if boxes.numel() == 0:
        return torch.full((n,), -1, dtype=torch.long, device=points.device)
    x, y = points[:, 0:1], points[:, 1:2]
    x1, y1, x2, y2 = boxes[:, 0][None], boxes[:, 1][None], boxes[:, 2][None], boxes[:, 3][None]
    ltrb = torch.stack([x - x1, y - y1, x2 - x, y2 - y], -1)  # (N, M, 4)
    inside = ltrb.min(-1).values > 0
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rad = strides[:, None] * radius
    inside_c = (x > torch.maximum(cx - rad, x1)) & (x < torch.minimum(cx + rad, x2)) & \
               (y > torch.maximum(cy - rad, y1)) & (y < torch.minimum(cy + rad, y2))
    max_d = ltrb.max(-1).values
    n_lv = int(levels.max().item()) + 1 if levels.numel() else 1
    ranges = [SIZE_RANGES_640[min(i, 2)] for i in range(n_lv)]
    lo = torch.tensor([r[0] * size_scale for r in ranges], device=points.device)[levels][:, None]
    hi = torch.tensor([r[1] * size_scale for r in ranges], device=points.device)[levels][:, None]
    ok = inside & inside_c & (max_d >= lo) & (max_d <= hi)
    area = ((x2 - x1) * (y2 - y1)).expand(n, -1)
    area = torch.where(ok, area, torch.full_like(area, math.inf))
    best_area, idx = area.min(1)
    return torch.where(torch.isfinite(best_area), idx, torch.full_like(idx, -1))


def _soften(p: torch.Tensor, temperature: float) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.sigmoid(torch.log(p / (1 - p)) / temperature)


def kd_loss_per_image(dec: dict, b: int, tboxes: torch.Tensor, tprobs: torch.Tensor, tquality: torch.Tensor,
                      tbox_quality: torch.Tensor | None = None, temperature: float = 2.0, box_weight: float = 1.0,
                      gamma: float = 2.0, size_scale: float = 1.0) -> torch.Tensor:
    """KD from one teacher's detections on image ``b`` of one decoded student branch.

    ``dec`` = :func:`wkd_data.detect_protocol.decode_branch` output (boxes (B,A,4), logits (B,A,C), points,
    strides, levels); teacher boxes are in the same letterboxed input pixels.
    """
    logits = dec["logits"][b] / temperature
    m = fcos_assign(dec["points"], dec["strides"], dec["levels"], tboxes, size_scale=size_scale)
    pos = (m >= 0).nonzero().squeeze(1)
    target = torch.zeros_like(logits)
    if pos.numel():
        target[pos] = _soften(tprobs[m[pos]], temperature).to(target.dtype)
    s = torch.sigmoid(logits)
    w = (s - target).abs().pow(gamma).detach()
    loss_cls = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum()
    loss_cls = loss_cls * temperature**2 / max(1, pos.numel())
    if pos.numel():
        q = tquality[m[pos]]
        if tbox_quality is not None:
            q = q * tbox_quality[m[pos]]
        giou = generalized_box_iou_loss(dec["boxes"][b, pos], tboxes[m[pos]], reduction="none")
        loss_box = (giou * q).sum() / q.sum().clamp_min(1e-6)
    else:
        loss_box = dec["boxes"][b].sum() * 0.0
    return loss_cls + box_weight * loss_box
