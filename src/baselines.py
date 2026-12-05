"""Honest classical baselines for KINETIC super-resolution & PSF deconvolution.

Provides:
  1. Flux-conserving bicubic upsampling from the native LR coarse grid (25×25 -> 100×100).
  2. Standard iterative Richardson–Lucy (RL) maximum-likelihood PSF deconvolution
     using the exact same DifferentiablePSFForwardOperator Moffat PSF kernel.
  3. Exact Wald-protocol synthetic degradation helper (convolve with 4.2" PSF + 4× sum pool
     + flux-conserving upsampling back to the HR grid).
"""

import torch
import torch.nn.functional as F

from src.psf_physics import DifferentiablePSFForwardOperator


def bicubic_upsample_flux_conserving(
    img_lr: torch.Tensor,
    scale_factor: int = 4,
) -> torch.Tensor:
    """Flux-conserving bicubic upsampling from LR grid [B, 1, H/s, W/s] to HR grid [B, 1, H, W].

    Divides by scale_factor^2 so flux per HR pixel integrates to the exact LR flux,
    and clamps negative bicubic overshoot to zero (physical non-negativity).
    """
    hr = F.interpolate(
        img_lr,
        scale_factor=scale_factor,
        mode="bicubic",
        align_corners=False,
    ) / float(scale_factor * scale_factor)
    hr = torch.clamp(hr, min=0.0)
    # Rescale to strictly conserve total positive LR flux after positivity clamp
    lr_pos_sum = torch.clamp(img_lr, min=0.0).sum(dim=(1, 2, 3), keepdim=True)
    hr_sum = hr.sum(dim=(1, 2, 3), keepdim=True)
    hr = hr * (lr_pos_sum / torch.clamp(hr_sum, min=1e-12))
    return hr


def richardson_lucy_deconvolve(
    img_hr_init: torch.Tensor,
    forward_op: DifferentiablePSFForwardOperator,
    n_iter: int = 15,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Standard Richardson–Lucy (1972/1974) iterative Poisson PSF deconvolution on the HR grid.

    Uses the exact same Moffat PSF kernel H (and its spatial adjoint H^T) as KINETIC's
    DifferentiablePSFForwardOperator, guaranteeing an apples-to-apples physics comparison.
    """
    obs = torch.clamp(img_hr_init, min=0.0)
    est = torch.clamp(obs.clone(), min=eps)
    k = forward_op.psf_kernel.to(obs.device, dtype=obs.dtype)
    k_flip = torch.flip(k, dims=[2, 3])
    pad = forward_op.pad

    for _ in range(n_iter):
        blurred = forward_op.convolve_hr(est).clamp(min=eps)
        ratio = obs / blurred
        padded_ratio = F.pad(ratio, (pad, pad, pad, pad), mode="reflect")
        correction = F.conv2d(padded_ratio, k_flip)
        est = est * correction

    return torch.clamp(est, min=0.0)


def wald_degrade_hr_to_init(
    img_hr_gt: torch.Tensor,
    forward_op: DifferentiablePSFForwardOperator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wald-protocol degradation: HR ground truth -> LR sensor observation -> HR init.

    Returns:
      - img_lr_obs: [B, 1, H//s, W//s] PSF-convolved and flux-pooled coarse observation
      - img_hr_init: [B, 1, H, W] flux-conserving bicubic upsampling of img_lr_obs
    """
    gt_pos = torch.clamp(img_hr_gt, min=0.0)
    img_lr_obs = forward_op(gt_pos)
    img_hr_init = bicubic_upsample_flux_conserving(
        img_lr_obs, scale_factor=forward_op.downsample_factor
    )
    return img_lr_obs, img_hr_init
