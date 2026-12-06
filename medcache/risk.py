"""Latent-derived spatial risk map (paper Sec. 4.1) and guard helpers.

All functions take latents shaped [B, C, T, H, W] and return maps shaped
[B, 1, H, W]. They only use small fixed convolutions and reductions, so they
cost a negligible fraction of a network pass.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_SOBEL_X = ((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))
_SOBEL_Y = ((-1.0, -2.0, -1.0), (0.0, 0.0, 0.0), (1.0, 2.0, 1.0))
_LAPLACIAN = ((0.0, 1.0, 0.0), (1.0, -4.0, 1.0), (0.0, 1.0, 0.0))

_kernel_cache: dict[tuple, torch.Tensor] = {}


def _kernel(values: tuple, like: torch.Tensor) -> torch.Tensor:
    key = (values, like.device, like.dtype)
    kernel = _kernel_cache.get(key)
    if kernel is None:
        kernel = torch.tensor(values, device=like.device, dtype=like.dtype).view(1, 1, 3, 3)
        _kernel_cache[key] = kernel
    return kernel


def _collapse(latent: torch.Tensor) -> torch.Tensor:
    """[B, C, T, H, W] -> [B, C, H, W] (mean over time)."""
    if latent.ndim != 5:
        raise ValueError(f"Expected a [B, C, T, H, W] latent, got shape {tuple(latent.shape)}")
    return latent.mean(dim=2)


def minmax_normalize(values: torch.Tensor) -> torch.Tensor:
    """Min-max normalize each map over its spatial dimensions."""
    lo = values.amin(dim=(-2, -1), keepdim=True)
    hi = values.amax(dim=(-2, -1), keepdim=True)
    return (values - lo) / (hi - lo + 1e-6)


def spatial_cues(
    latent: torch.Tensor,
    previous_latent: torch.Tensor | None,
    downsample: int = 2,
) -> dict[str, torch.Tensor]:
    """Raw structural (S), high-frequency (F) and relative-motion (M) energies.

    The latent is averaged over time, average-pooled by ``downsample`` and
    averaged over channels. S is the Sobel gradient magnitude, F the absolute
    Laplacian, and M the absolute change from ``previous_latent`` (the previous
    pass of the same CFG branch) divided by its mean absolute value. M is zero
    when no previous latent exists.
    """
    current = _collapse(latent)
    previous = _collapse(previous_latent) if previous_latent is not None else None
    if downsample > 1:
        current = F.avg_pool2d(current, kernel_size=downsample, stride=downsample)
        if previous is not None:
            previous = F.avg_pool2d(previous, kernel_size=downsample, stride=downsample)

    x = current.mean(dim=1, keepdim=True)
    gx = F.conv2d(x, _kernel(_SOBEL_X, x), padding=1)
    gy = F.conv2d(x, _kernel(_SOBEL_Y, x), padding=1)
    structure = (gx * gx + gy * gy + 1e-6).sqrt()
    frequency = F.conv2d(x, _kernel(_LAPLACIAN, x), padding=1).abs()
    if previous is not None:
        prev = previous.mean(dim=1, keepdim=True)
        motion = (x - prev).abs() / (prev.abs().mean(dim=(-2, -1), keepdim=True) + 1e-6)
    else:
        motion = torch.zeros_like(structure)
    return {"structure": structure, "frequency": frequency, "motion": motion}


def risk_map(
    latent: torch.Tensor,
    previous_latent: torch.Tensor | None = None,
    *,
    structure_weight: float = 1.0,
    frequency_weight: float = 0.75,
    motion_weight: float = 1.25,
    downsample: int = 2,
) -> torch.Tensor:
    """Spatial risk map r in [0, 1] at latent resolution, shaped [B, 1, H, W].

    Each cue is min-max normalized, the cues are combined with the given
    weights, the sum is normalized again, and the map is upsampled (nearest
    neighbour) back to the latent's spatial size.
    """
    cues = spatial_cues(latent, previous_latent, downsample=downsample)
    combined = (
        structure_weight * minmax_normalize(cues["structure"])
        + frequency_weight * minmax_normalize(cues["frequency"])
        + motion_weight * minmax_normalize(cues["motion"])
    )
    risk = minmax_normalize(combined)
    if downsample > 1:
        risk = F.interpolate(risk, size=latent.shape[-2:], mode="nearest")
    return risk


def topk_mask(risk: torch.Tensor, ratio: float) -> torch.Tensor:
    """Mask of the ``ratio`` highest-risk locations of a [B, 1, H, W] map."""
    batch = risk.shape[0]
    flat = risk.reshape(batch, -1)
    k = max(1, int(flat.shape[1] * ratio))
    cutoff = torch.topk(flat, k=k, dim=1).values[:, -1].view(batch, 1, 1, 1)
    return (risk >= cutoff).to(risk.dtype)


def masked_laplacian_energy(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean |Laplacian| of a [B, 1, H, W] image inside ``mask``; returns [B]."""
    energy = F.conv2d(image, _kernel(_LAPLACIAN, image), padding=1).abs()
    mask = mask.to(energy.dtype)
    return (energy * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
