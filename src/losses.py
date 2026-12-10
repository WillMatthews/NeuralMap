"""Loss functions and image quality metrics tailored for cartographic map tiles."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) * g.unsqueeze(0)
    return window_2d.view(1, 1, window_size, window_size).expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Compute mean SSIM in float32 for numerical stability. Returns scalar tensor."""
    pred_f = pred.float().clamp(0.0, 1.0)
    target_f = target.float().clamp(0.0, 1.0)
    channels = pred_f.size(1)
    window = _gaussian_window(window_size, sigma, channels, pred_f.device)
    pad = window_size // 2

    mu1 = F.conv2d(pred_f, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target_f, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (F.conv2d(pred_f * pred_f, window, padding=pad, groups=channels) - mu1_sq).clamp(min=0.0)
    sigma2_sq = (F.conv2d(target_f * target_f, window, padding=pad, groups=channels) - mu2_sq).clamp(min=0.0)
    sigma12 = F.conv2d(pred_f * target_f, window, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return ssim_map.mean()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute batch-mean PSNR (dB) on [0, 1] images."""
    pred_f = pred.float().clamp(0.0, 1.0)
    target_f = target.float().clamp(0.0, 1.0)
    mse = ((pred_f - target_f) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return (-10.0 * torch.log10(mse)).mean()


def gradient_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Multi-scale finite-difference edge loss to keep 1px roads and text sharp."""
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    loss_full = F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)

    # Half-resolution gradients for medium-scale strokes/borders
    p2 = F.avg_pool2d(pred, 2)
    t2 = F.avg_pool2d(target, 2)
    dx_p2 = p2[:, :, :, 1:] - p2[:, :, :, :-1]
    dx_t2 = t2[:, :, :, 1:] - t2[:, :, :, :-1]
    dy_p2 = p2[:, :, 1:, :] - p2[:, :, :-1, :]
    dy_t2 = t2[:, :, 1:, :] - t2[:, :, :-1, :]
    loss_half = F.l1_loss(dx_p2, dx_t2) + F.l1_loss(dy_p2, dy_t2)

    return 0.5 * (loss_full + loss_half)


def boundary_l1_loss(pred: torch.Tensor, target: torch.Tensor, border: int = 2) -> torch.Tensor:
    """Extra L1 supervision on tile edges to minimize visible seams in tile mosaics."""
    top = F.l1_loss(pred[:, :, :border, :], target[:, :, :border, :])
    bot = F.l1_loss(pred[:, :, -border:, :], target[:, :, -border:, :])
    left = F.l1_loss(pred[:, :, :, :border], target[:, :, :, :border])
    right = F.l1_loss(pred[:, :, :, -border:], target[:, :, :, -border:])
    return 0.25 * (top + bot + left + right)


class MapCompressionLoss(nn.Module):
    """Composite cartography reconstruction loss: L1 + MSE + SSIM + Gradient + Border."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        mse_weight: float = 0.5,
        ssim_weight: float = 0.2,
        grad_weight: float = 0.25,
        border_weight: float = 0.1,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.mse_weight = mse_weight
        self.ssim_weight = ssim_weight
        self.grad_weight = grad_weight
        self.border_weight = border_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_f = pred.float()
        target_f = target.float()

        l1 = F.l1_loss(pred_f, target_f)
        mse = F.mse_loss(pred_f, target_f)
        ssim_val = compute_ssim(pred_f, target_f)
        ssim_l = 1.0 - ssim_val
        grad_l = gradient_l1_loss(pred_f, target_f)
        border_l = boundary_l1_loss(pred_f, target_f)

        total = (
            self.l1_weight * l1
            + self.mse_weight * mse
            + self.ssim_weight * ssim_l
            + self.grad_weight * grad_l
            + self.border_weight * border_l
        )

        metrics = {
            "loss": float(total.detach()),
            "l1": float(l1.detach()),
            "ssim": float(ssim_val.detach()),
            "grad": float(grad_l.detach()),
        }
        return total, metrics
