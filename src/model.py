from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.psf_physics import build_moffat_psf_kernel


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OpticalSpatialModulator(nn.Module):
    """
    SPADE-style spatial feature modulator: extracts structural edge/gradient cues from
    high-res optical guidance (SDR) and applies bounded affine modulation (gamma, beta)
    to the UV feature maps without directly adding optical intensity.
    """

    def __init__(self, uv_ch: int, guide_ch: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(guide_ch, uv_ch, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.to_gamma = nn.Conv2d(uv_ch, uv_ch, kernel_size=1)
        self.to_beta = nn.Conv2d(uv_ch, uv_ch, kernel_size=1)

    def forward(self, uv_feat: torch.Tensor, guide_feat: torch.Tensor) -> torch.Tensor:
        g = self.proj(guide_feat)
        gamma = 1.0 + 0.5 * torch.tanh(self.to_gamma(g))
        beta = 0.25 * torch.tanh(self.to_beta(g))
        return uv_feat * gamma + beta


class KineticNet(nn.Module):
    """
    Dual-Branch Kernel-Informed U-Net for Cross-Sensor Super-Resolution & PSF Deconvolution.
    Inputs:
      - fuv_hr_init: [B, 1, H, W] coarse band reprojected onto HR grid (physical flux units)
      - sdr_hr_norm: [B, 1, H, W] arcsinh-stretched high-res structural guide band
    Output:
      - fuv_hr_pred: [B, 1, H, W] deconvolved, super-resolved map in exact physical flux units
    """

    def __init__(
        self,
        base_ch: int = 32,
        use_positivity_head: bool = True,
        enforce_flux_conservation: bool = True,
        rl_steps: int = 12,
        psf_fwhm_arcsec: float = 4.2,
        pixel_scale_arcsec: float = 0.396,
        psf_kernel_size: int = 31,
    ):
        super().__init__()
        self.use_positivity_head = use_positivity_head
        self.enforce_flux_conservation = enforce_flux_conservation
        self.rl_steps = rl_steps
        self.psf_pad = psf_kernel_size // 2

        psf_k = build_moffat_psf_kernel(
            fwhm_arcsec=psf_fwhm_arcsec,
            beta=2.5,
            pixel_scale_arcsec=pixel_scale_arcsec,
            kernel_size=psf_kernel_size,
        )
        self.register_buffer("psf_kernel", psf_k)
        self.register_buffer("psf_kernel_flip", torch.flip(psf_k, dims=[2, 3]))

        # 4-channel cross-sensor guide stack: [sdr_norm, dx(sdr), dy(sdr), nuv_norm]
        # High-SNR GALEX NUV tells the modulator which SDSS structures are UV-active vs red-and-dead.
        self.guide_enc1 = ConvBlock(4, base_ch)
        self.guide_enc2 = ConvBlock(base_ch, base_ch * 2)
        self.guide_enc3 = ConvBlock(base_ch * 2, base_ch * 4)

        self.uv_enc1 = ConvBlock(1, base_ch)
        self.uv_enc2 = ConvBlock(base_ch, base_ch * 2)
        self.uv_enc3 = ConvBlock(base_ch * 2, base_ch * 4)

        self.mod1 = OpticalSpatialModulator(base_ch, base_ch)
        self.mod2 = OpticalSpatialModulator(base_ch * 2, base_ch * 2)
        self.mod3 = OpticalSpatialModulator(base_ch * 4, base_ch * 4)

        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, 1, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", kx)
        self.register_buffer("sobel_y", ky)

    def _extract_guide_stack(
        self, sdr_norm: torch.Tensor, nuv_norm: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        padded = F.pad(sdr_norm, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(padded, self.sobel_x)
        gy = F.conv2d(padded, self.sobel_y)
        if nuv_norm is None:
            nuv_norm = torch.zeros_like(sdr_norm)
        return torch.cat([sdr_norm, gx, gy, nuv_norm], dim=1)

    def _unrolled_rl_deconv(self, uv_pos: torch.Tensor) -> torch.Tensor:
        """Fixed-kernel physics-unrolled Richardson–Lucy warm start on the HR grid."""
        if self.rl_steps <= 0:
            return uv_pos
        p = self.psf_pad
        est = torch.clamp(uv_pos, min=1e-8)
        for _ in range(self.rl_steps):
            blurred = F.conv2d(F.pad(est, (p, p, p, p), mode="reflect"), self.psf_kernel).clamp(min=1e-8)
            ratio = uv_pos / blurred
            corr = F.conv2d(F.pad(ratio, (p, p, p, p), mode="reflect"), self.psf_kernel_flip)
            est = est * corr
        return torch.clamp(est, min=0.0)

    def forward(
        self,
        fuv_hr_init: torch.Tensor,
        sdr_hr_norm: torch.Tensor,
        nuv_hr_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Stage 1: Exact physics-unrolled Richardson–Lucy deconvolution warm start
        # (detached during training since PSF kernel is fixed physics — zero extra backprop cost)
        uv_pos = torch.clamp(fuv_hr_init, min=0.0)
        with torch.no_grad():
            uv_rl = self._unrolled_rl_deconv(uv_pos)

        # Stage 2: Invertible arcsinh (Luptitude) cross-sensor U-Net refinement
        # Resolves faint outer-disk star formation alongside deconvolved bright cores,
        # suppresses RL Poisson speckle, and injects 1.3" optical + NUV UV-support cues via SPADE.
        scale = torch.clamp(uv_rl.amax(dim=(2, 3), keepdim=True), min=1e-6)
        softening = 0.05 * scale

        # Exact elementary asinh(x) = log(x + sqrt(x^2 + 1)) for universal ONNX export
        x_ratio = uv_rl / softening
        u_in = torch.log(x_ratio + torch.sqrt(x_ratio * x_ratio + 1.0))
        uv_enc_in = u_in / 3.6888795
        guide_in = self._extract_guide_stack(sdr_hr_norm, nuv_hr_norm)

        g1 = self.guide_enc1(guide_in)
        u1 = self.mod1(self.uv_enc1(uv_enc_in), g1)

        g2 = self.guide_enc2(F.avg_pool2d(g1, 2))
        u2 = self.mod2(self.uv_enc2(F.avg_pool2d(u1, 2)), g2)

        g3 = self.guide_enc3(F.avg_pool2d(g2, 2))
        u3 = self.mod3(self.uv_enc3(F.avg_pool2d(u2, 2)), g3)

        b = self.bottleneck(u3)

        d2 = self.dec2(torch.cat([self.up2(b), u2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), u1], dim=1))

        # Bounded Luptitude residual in [-0.45, +0.45] around the physics-unrolled RL estimate:
        # Exact RL warm start at initialization (out_conv is zero-initialized),
        # allowing +/-57% cross-sensor refinement without over-sharpening noisy exposures.
        delta_u = 0.45 * torch.tanh(self.out_conv(d1))
        u_out = u_in + delta_u
        if self.use_positivity_head:
            u_out = torch.clamp(u_out, min=0.0)

        # Exact elementary sinh(u) = 0.5 * (exp(u) - exp(-u)) for universal ONNX export
        pred_physical = softening * (0.5 * (torch.exp(u_out) - torch.exp(-u_out)))

        # Stage 3: Differentiable radiometric flux-conservation layer
        if self.enforce_flux_conservation:
            target_flux = uv_pos.sum(dim=(1, 2, 3), keepdim=True)
            pred_flux = pred_physical.sum(dim=(1, 2, 3), keepdim=True)
            pred_physical = pred_physical * (target_flux / torch.clamp(pred_flux, min=1e-8))

        return pred_physical

    @torch.no_grad()
    def predict_with_d4_uncertainty(
        self,
        fuv_hr_init: torch.Tensor,
        sdr_hr_norm: torch.Tensor,
        nuv_hr_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact D4 dihedral test-time equivariance ensemble for pixel-wise uncertainty.

        Evaluates all 8 flux-preserving symmetries (4 rotations x 2 flips), inverts each
        prediction back to the original frame, and returns:
          - mean_pred: [B, 1, H, W] equivariant flux-conserving posterior mean
          - std_pred:  [B, 1, H, W] pixel-wise epistemic/symmetry uncertainty (1-sigma)
        """
        preds = []
        for flip in (False, True):
            for k in range(4):
                f_in = torch.rot90(fuv_hr_init, k=k, dims=(2, 3))
                s_in = torch.rot90(sdr_hr_norm, k=k, dims=(2, 3))
                n_in = torch.rot90(nuv_hr_norm, k=k, dims=(2, 3)) if nuv_hr_norm is not None else None
                if flip:
                    f_in = torch.flip(f_in, dims=(3,))
                    s_in = torch.flip(s_in, dims=(3,))
                    n_in = torch.flip(n_in, dims=(3,)) if n_in is not None else None

                out = self.forward(f_in, s_in, n_in)

                if flip:
                    out = torch.flip(out, dims=(3,))
                out = torch.rot90(out, k=(4 - k) % 4, dims=(2, 3))
                preds.append(out)

        stack = torch.stack(preds, dim=0)  # [8, B, 1, H, W]
        return stack.mean(dim=0), stack.std(dim=0)
