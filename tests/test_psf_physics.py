"""Physics, radiometric flux-conservation, Poisson sky, and leak-free split tests for KINETIC."""

from pathlib import Path

import numpy as np
import torch

from src.dataset import create_galaxy_splits
from src.model import KineticNet
from src.photometry import compute_uv_optical_radial_diagnostics
from src.psf_physics import (
    DifferentiablePSFForwardOperator,
    build_gaussian_psf_kernel,
    build_moffat_psf_kernel,
)
from src.wcs_aligner import subtract_border_sky


def test_psf_kernels_are_normalized() -> None:
    g = build_gaussian_psf_kernel(fwhm_arcsec=4.2, pixel_scale_arcsec=0.396, kernel_size=31)
    m = build_moffat_psf_kernel(fwhm_arcsec=4.2, beta=2.5, pixel_scale_arcsec=0.396, kernel_size=31)
    assert torch.isclose(g.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(m.sum(), torch.tensor(1.0), atol=1e-5)


def test_forward_operator_conserves_total_flux() -> None:
    op = DifferentiablePSFForwardOperator(downsample_factor=4, kernel_size=15)
    hr = torch.zeros(1, 1, 64, 64)
    hr[:, :, 24:40, 24:40] = 1.0  # centered away from borders
    lr = op(hr)
    assert lr.shape == (1, 1, 16, 16)
    assert torch.isclose(lr.sum(), hr.sum(), rtol=1e-3)


def test_kinetic_net_conserves_flux_and_nonnegativity() -> None:
    model = KineticNet(base_ch=16, use_positivity_head=True, enforce_flux_conservation=True)
    model.eval()
    fuv = torch.rand(2, 1, 64, 64) * 1e-3
    sdr = torch.randn(2, 1, 64, 64)
    nuv = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        pred = model(fuv, sdr, nuv)
        mean_d4, std_d4 = model.predict_with_d4_uncertainty(fuv, sdr, nuv)
    assert pred.shape == fuv.shape
    assert mean_d4.shape == fuv.shape and std_d4.shape == fuv.shape
    assert float(pred.min()) >= 0.0 and float(std_d4.min()) >= 0.0
    assert torch.allclose(pred.sum(dim=(1, 2, 3)), fuv.sum(dim=(1, 2, 3)), rtol=1e-4)
    assert torch.allclose(mean_d4.sum(dim=(1, 2, 3)), fuv.sum(dim=(1, 2, 3)), rtol=1e-4)


def test_poisson_sky_subtraction_preserves_zero_photon_pixels() -> None:
    rng = np.random.default_rng(0)
    # Simulate a 300s GALEX FUV cutout: 90% zero-photon sky, 10% 1-photon sky (0.0033 cps) + bright galaxy center
    img = np.zeros((27, 27), dtype=np.float64)
    sky_hits = rng.random((27, 27)) < 0.10
    img[sky_hits] = 0.0033
    img[11:16, 11:16] += 0.015  # central galaxy

    sub, sky_est, _ = subtract_border_sky(img, border_width=6, sigma=3.0, photon_counting=True)
    # True sky rate is ~0.10 * 0.0033 = 0.00033 cps (must NOT jump to 0.0033!)
    assert sky_est < 0.001
    assert float(np.sum(sub)) > 0.0


def test_galaxy_splits_are_leak_free() -> None:
    import pandas as pd
    manifest = Path("data/processed/paired_manifest.csv")
    if not manifest.exists():
        return
    n_expected = len(pd.read_csv(manifest))
    splits = create_galaxy_splits(str(manifest), split_ratios=(0.75, 0.125, 0.125), seed=42)
    tr, va, te = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
    assert len(tr) + len(va) + len(te) == n_expected


def test_uv_optical_radial_diagnostics_flat_color_invariance() -> None:
    """When FUV and SDSS are strictly proportional, R_UV/opt(r)==1 and Delta_f(r)==0."""
    yy, xx = np.ogrid[:100, :100]
    r2 = (xx - 49.5) ** 2 + (yy - 49.5) ** 2
    sdr = np.exp(-r2 / (2.0 * 12.0**2)) + 1e-3
    fuv = 0.01 * sdr  # exact flat color gradient
    d = compute_uv_optical_radial_diagnostics(fuv, sdr, pixel_scale_arcsec=0.396)
    valid = np.isfinite(d["r_uv_opt"])
    assert np.allclose(d["r_uv_opt"][valid], 1.0, atol=1e-4)
    assert np.allclose(d["delta_frac"], 0.0, atol=1e-4)
    assert abs(d["color_gradient_mag"]) < 1e-3
