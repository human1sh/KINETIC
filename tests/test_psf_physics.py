"""Physics & flux-conservation unit tests for KINETIC."""

import torch

from src.psf_physics import (
    DifferentiablePSFForwardOperator,
    build_gaussian_psf_kernel,
    build_moffat_psf_kernel,
)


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
