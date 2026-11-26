from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.psf_physics import DifferentiablePSFForwardOperator


class KineticPhysicsLoss(nn.Module):
    def __init__(
        self,
        forward_op: DifferentiablePSFForwardOperator,
        lambda_flux: float = 0.0,
        lambda_tv: float = 0.005,
        lambda_grad_leak: float = 0.02,
        lambda_disk: float = 0.25,
        outskirt_weight: float = 1.5,
    ):
        super().__init__()
        self.forward_op = forward_op
        self.lambda_flux = lambda_flux
        self.lambda_tv = lambda_tv
        self.lambda_grad_leak = lambda_grad_leak
        self.lambda_disk = lambda_disk
        self.outskirt_weight = outskirt_weight

    def _edge_aware_tv(self, pred: torch.Tensor, guide_norm: torch.Tensor) -> torch.Tensor:
        """Total variation weighted inversely by optical guide gradients (permits sharp edges on structures)."""
        dy_pred = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        dx_pred = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])

        dy_guide = torch.abs(guide_norm[:, :, 1:, :] - guide_norm[:, :, :-1, :])
        dx_guide = torch.abs(guide_norm[:, :, :, 1:] - guide_norm[:, :, :, :-1])

        weight_y = torch.exp(-5.0 * dy_guide)
        weight_x = torch.exp(-5.0 * dx_guide)
        return (weight_y * dy_pred).mean() + (weight_x * dx_pred).mean()

    def _gradient_leakage_penalty(
        self,
        fuv_hr_pred: torch.Tensor,
        fuv_hr_init: torch.Tensor,
        sdr_hr_norm: torch.Tensor,
        norm_denom: torch.Tensor,
    ) -> torch.Tensor:
        """Penalizes spurious high-frequency optical edge injection without suppressing UV disk flux."""
        residual = (fuv_hr_pred - fuv_hr_init) / norm_denom

        dy_guide = torch.abs(sdr_hr_norm[:, :, 1:, :] - sdr_hr_norm[:, :, :-1, :])
        dx_guide = torch.abs(sdr_hr_norm[:, :, :, 1:] - sdr_hr_norm[:, :, :, :-1])

        # True spatial finite differences of the enhancement residual
        dy_res = torch.abs(residual[:, :, 1:, :] - residual[:, :, :-1, :])
        dx_res = torch.abs(residual[:, :, :, 1:] - residual[:, :, :, :-1])

        # Only penalize sharp UV gradients where optical gradient is huge AND UV input had no structure
        dy_uv_init = torch.abs(fuv_hr_init[:, :, 1:, :] - fuv_hr_init[:, :, :-1, :]) / norm_denom
        dx_uv_init = torch.abs(fuv_hr_init[:, :, :, 1:] - fuv_hr_init[:, :, :, :-1]) / norm_denom

        excess_y = torch.clamp(dy_res - 2.0 * dy_uv_init, min=0.0) * dy_guide.detach()
        excess_x = torch.clamp(dx_res - 2.0 * dx_uv_init, min=0.0) * dx_guide.detach()
        return excess_y.mean() + excess_x.mean()

    def forward(
        self,
        fuv_hr_pred: torch.Tensor,
        fuv_lr_obs: torch.Tensor,
        sdr_hr_norm: torch.Tensor,
        fuv_hr_init: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Forward-model PSF convolution + downsampling to native coarse grid
        fuv_lr_reproj = self.forward_op(fuv_hr_pred)

        norm_denom = torch.clamp(fuv_lr_obs.amax(dim=(2, 3), keepdim=True), min=1e-8)

        # Outskirt pixel weighting: boost low-surface-brightness regions relative to bright core
        rel_intensity = torch.clamp(fuv_lr_obs / norm_denom, min=0.0, max=1.0)
        spatial_weight = 1.0 + (self.outskirt_weight - 1.0) * (1.0 - rel_intensity)

        loss_psf = (spatial_weight * torch.abs(fuv_lr_reproj - fuv_lr_obs) / norm_denom).mean()

        # 2. Integrated photometric flux conservation on the common LR coarse grid
        pred_sum = fuv_lr_reproj.sum(dim=(1, 2, 3))
        obs_sum = torch.clamp(fuv_lr_obs, min=0.0).sum(dim=(1, 2, 3))
        loss_flux = (torch.abs(pred_sum - obs_sum) / (obs_sum + 1e-8)).mean()

        # 3. Edge-guided TV smoothness in empty sky background
        loss_tv = self._edge_aware_tv(fuv_hr_pred / norm_denom, sdr_hr_norm)

        # 4. Large-scale surface-brightness preservation (prevents outskirt disk erosion)
        if fuv_hr_init is not None and self.lambda_disk > 0.0:
            coarse_pred = F.avg_pool2d(fuv_hr_pred, kernel_size=8, stride=8)
            coarse_init = F.avg_pool2d(torch.clamp(fuv_hr_init, min=0.0), kernel_size=8, stride=8)
            loss_disk = (torch.abs(coarse_pred - coarse_init) / norm_denom).mean()
        else:
            loss_disk = fuv_hr_pred.new_zeros(()).detach()

        # 5. Gradient-leakage penalty
        if self.lambda_grad_leak > 0.0 and fuv_hr_init is not None:
            loss_leak = self._gradient_leakage_penalty(fuv_hr_pred, fuv_hr_init, sdr_hr_norm, norm_denom)
        else:
            loss_leak = fuv_hr_pred.new_zeros(()).detach()

        total_loss = (
            loss_psf
            + self.lambda_flux * loss_flux
            + self.lambda_tv * loss_tv
            + self.lambda_disk * loss_disk
            + self.lambda_grad_leak * loss_leak
        )
        return {
            "total": total_loss,
            "psf":   loss_psf.detach(),
            "flux":  loss_flux.detach(),
            "tv":    loss_tv.detach(),
            "disk":  loss_disk.detach(),
            "leak":  loss_leak.detach(),
        }