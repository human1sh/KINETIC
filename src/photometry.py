from typing import Dict
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_radial_masks(h: int, w: int, pixel_scale_arcsec: float = 0.396) -> np.ndarray:
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    return np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) * pixel_scale_arcsec


def compute_half_light_radius_arcsec(img: np.ndarray, r_map: np.ndarray, max_r: float = 20.0) -> float:
    aperture = r_map <= max_r
    total_flux = float(np.sum(np.maximum(img[aperture], 0.0)))
    if total_flux <= 1e-12:
        return 0.0
    radii = np.linspace(0.4, max_r, 80)
    for r in radii:
        enc = float(np.sum(np.maximum(img[r_map <= r], 0.0)))
        if enc >= 0.5 * total_flux:
            return float(r)
    return float(max_r)


def evaluate_galaxy_photometry(
    fuv_hr_init: np.ndarray,
    fuv_hr_pred: np.ndarray,
    fuv_lr_obs: np.ndarray,
    fuv_lr_forward: np.ndarray,
    pixel_scale_arcsec: float = 0.396,
    core_r: float = 4.0,
    outskirt_r_out: float = 18.0,
) -> Dict[str, float]:
    h, w = fuv_hr_pred.shape
    r_map = compute_radial_masks(h, w, pixel_scale_arcsec)

    total_mask = r_map <= outskirt_r_out
    outskirt_mask = (r_map > core_r) & (r_map <= outskirt_r_out)

    # Integrated flux conservation error on the common LR coarse grid.
    # FIX (BUG-PHOTOMETRY): Both sums must be on the same pixel grid.
    # We compare the PSF forward-model output (fuv_lr_forward, 25×25) against
    # the observed LR image (fuv_lr_obs, 25×25).
    #
    # Using np.sum(fuv_hr_pred) vs np.sum(fuv_lr_obs) is WRONG because:
    #   1. Different pixel grids (100×100 vs 25×25) → no dimensional consistency.
    #   2. The positivity clamp in KineticNet zeros out negative sky-subtracted
    #      background pixels in the HR prediction, adding spurious flux that inflates
    #      the HR sum relative to the LR obs sum (which retains negatives).
    # At epoch 1 (network ≈ identity) this produces ~44% spurious error.
    # Using fuv_lr_forward (= PSF(pred_hr)↓) gives ~0% at epoch 1 and accurately
    # tracks the PSF forward-model consistency that the physics loss optimises.
    obs_total  = float(np.sum(np.maximum(fuv_lr_obs, 0.0)))
    pred_total = float(np.sum(fuv_lr_forward))   # forward-model output on the same LR grid
    global_flux_err_pct = abs(pred_total - obs_total) / (abs(obs_total) + 1e-8) * 100.0

    # Outer-disk (annulus core_r < r <= outskirt_r_out) flux conservation on the common LR grid
    lr_h, lr_w = fuv_lr_obs.shape
    lr_scale = pixel_scale_arcsec * (h / lr_h)
    r_map_lr = compute_radial_masks(lr_h, lr_w, lr_scale)
    lr_outskirt_mask = (r_map_lr > core_r) & (r_map_lr <= outskirt_r_out)
    obs_outskirt = float(np.sum(np.maximum(fuv_lr_obs[lr_outskirt_mask], 0.0)))
    pred_outskirt = float(np.sum(np.maximum(fuv_lr_forward[lr_outskirt_mask], 0.0)))
    outskirt_flux_err_pct = abs(pred_outskirt - obs_outskirt) / (abs(obs_outskirt) + 1e-8) * 100.0

    # Core-to-outskirt flux redistribution ratio (tracks removal of PSF wing smearing)
    init_outskirt_frac = float(np.sum(np.maximum(fuv_hr_init[outskirt_mask], 0.0))) / (
        float(np.sum(np.maximum(fuv_hr_init[total_mask], 0.0))) + 1e-8
    )
    pred_outskirt_frac = float(np.sum(np.maximum(fuv_hr_pred[outskirt_mask], 0.0))) / (
        float(np.sum(np.maximum(fuv_hr_pred[total_mask], 0.0))) + 1e-8
    )

    # Effective half-light radius sharpening & peak boost
    re_init = compute_half_light_radius_arcsec(fuv_hr_init, r_map, max_r=outskirt_r_out)
    re_pred = compute_half_light_radius_arcsec(fuv_hr_pred, r_map, max_r=outskirt_r_out)
    re_sharpening_pct = (re_init - re_pred) / (re_init + 1e-8) * 100.0
    peak_boost = float(np.max(fuv_hr_pred)) / (float(np.max(np.maximum(fuv_hr_init, 0.0))) + 1e-8)

    # Forward-model consistency on native coarse grid (PSNR & SSIM)
    dr = max(float(np.max(fuv_lr_obs) - np.min(fuv_lr_obs)), 1e-6)
    lr_psnr = float(peak_signal_noise_ratio(fuv_lr_obs, fuv_lr_forward, data_range=dr))
    min_dim = min(fuv_lr_obs.shape[-2], fuv_lr_obs.shape[-1])
    win_sz = min(7, min_dim - (0 if min_dim % 2 == 1 else 1))  # largest odd number ≤ min_dim
    lr_ssim = float(structural_similarity(fuv_lr_obs, fuv_lr_forward, data_range=dr, win_size=win_sz))

    return {
        "global_flux_err_pct": round(global_flux_err_pct, 4),
        "outskirt_flux_err_pct": round(outskirt_flux_err_pct, 4),
        "re_init_arcsec": round(re_init, 3),
        "re_pred_arcsec": round(re_pred, 3),
        "re_sharpening_pct": round(re_sharpening_pct, 2),
        "peak_boost": round(peak_boost, 2),
        "init_outskirt_flux_frac": round(init_outskirt_frac, 4),
        "pred_outskirt_flux_frac": round(pred_outskirt_frac, 4),
        "forward_lr_psnr_db": round(lr_psnr, 2),
        "forward_lr_ssim": round(lr_ssim, 4),
    }