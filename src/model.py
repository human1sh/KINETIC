import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def __init__(self, base_ch: int = 32, use_positivity_head: bool = True):
        super().__init__()
        self.use_positivity_head = use_positivity_head

        self.guide_enc1 = ConvBlock(3, base_ch)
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

    def _extract_guide_stack(self, sdr_norm: torch.Tensor) -> torch.Tensor:
        padded = F.pad(sdr_norm, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(padded, self.sobel_x)
        gy = F.conv2d(padded, self.sobel_y)
        return torch.cat([sdr_norm, gx, gy], dim=1)

    def forward(self, fuv_hr_init: torch.Tensor, sdr_hr_norm: torch.Tensor) -> torch.Tensor:
        scale = torch.clamp(fuv_hr_init.amax(dim=(2, 3), keepdim=True), min=1e-6)
        uv_norm = fuv_hr_init / scale
        guide_in = self._extract_guide_stack(sdr_hr_norm)

        g1 = self.guide_enc1(guide_in)
        u1 = self.mod1(self.uv_enc1(uv_norm), g1)

        g2 = self.guide_enc2(F.avg_pool2d(g1, 2))
        u2 = self.mod2(self.uv_enc2(F.avg_pool2d(u1, 2)), g2)

        g3 = self.guide_enc3(F.avg_pool2d(g2, 2))
        u3 = self.mod3(self.uv_enc3(F.avg_pool2d(u2, 2)), g3)

        b = self.bottleneck(u3)

        d2 = self.dec2(torch.cat([self.up2(b), u2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), u1], dim=1))

        # Smooth, bounded residual around the observed UV light distribution
        delta_norm = 0.35 * torch.tanh(self.out_conv(d1))
        pred_physical = (uv_norm + delta_norm) * scale

        if self.use_positivity_head:
            pred_physical = torch.clamp(pred_physical, min=0.0)

        return pred_physical