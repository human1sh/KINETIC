import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_gaussian_psf_kernel(
    fwhm_arcsec: float,
    pixel_scale_arcsec: float = 0.396,
    kernel_size: int = 31,
) -> torch.Tensor:
    """Create a unit-sum 2D Gaussian PSF kernel on the target pixel grid."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    sigma_px = (fwhm_arcsec / pixel_scale_arcsec) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size // 2)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma_px**2))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size)


def build_moffat_psf_kernel(
    fwhm_arcsec: float,
    beta: float = 2.5,
    pixel_scale_arcsec: float = 0.396,
    kernel_size: int = 31,
) -> torch.Tensor:
    """Create a unit-sum 2D Moffat PSF kernel (captures extended optical/UV PSF wings)."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    fwhm_px = fwhm_arcsec / pixel_scale_arcsec
    alpha = fwhm_px / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size // 2)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    r2 = xx**2 + yy**2
    kernel = (1.0 + r2 / (alpha**2)) ** (-beta)
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size)


class DifferentiablePSFForwardOperator(nn.Module):
    """
    Sensor-agnostic forward imaging operator:
      1. Convolves high-res prediction (0.396"/px) with the coarse sensor PSF H_sensor.
      2. Downsamples by factor `scale` (default 4 -> 1.584"/px) using flux-conserving sum pooling.
    """

    def __init__(
        self,
        psf_fwhm_arcsec: float = 4.2,
        pixel_scale_arcsec: float = 0.396,
        kernel_size: int = 31,
        downsample_factor: int = 4,
        profile: str = "moffat",
        moffat_beta: float = 2.5,
    ):
        super().__init__()
        self.downsample_factor = downsample_factor
        self.pad = kernel_size // 2

        if profile == "moffat":
            kernel = build_moffat_psf_kernel(psf_fwhm_arcsec, moffat_beta, pixel_scale_arcsec, kernel_size)
        else:
            kernel = build_gaussian_psf_kernel(psf_fwhm_arcsec, pixel_scale_arcsec, kernel_size)

        self.register_buffer("psf_kernel", kernel)

    def convolve_hr(self, img_hr: torch.Tensor) -> torch.Tensor:
        padded = F.pad(img_hr, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return F.conv2d(padded, self.psf_kernel)

    def forward(self, img_hr: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_hr: [B, 1, H, W] high-resolution flux map (flux per HR pixel)
        Returns:
            img_lr_pred: [B, 1, H//s, W//s] degraded coarse-grid flux map (flux per LR pixel)
        """
        blurred_hr = self.convolve_hr(img_hr)
        s = self.downsample_factor
        return F.avg_pool2d(blurred_hr, kernel_size=s, stride=s) * (s * s)
