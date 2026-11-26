from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.dataset import create_galaxy_splits, KineticMultiModalDataset
from src.psf_physics import DifferentiablePSFForwardOperator
from src.model import KineticNet
from src.loss import KineticPhysicsLoss
from src.photometry import evaluate_galaxy_photometry


def train_and_evaluate(cfg: Dict) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["project"]["seed"])
    print(f"[KINETIC Train] Running on device: {device}")

    splits = create_galaxy_splits(
        manifest_csv=cfg["paths"]["manifest_csv"],
        split_ratios=tuple(cfg["dataset"]["split_ratios"]),
        seed=cfg["project"]["seed"],
    )

    train_ds = KineticMultiModalDataset(
        splits["train"],
        mode="real",
        patch_size_px=cfg["dataset"]["patch_size_px"],
        patches_per_galaxy=cfg["dataset"]["patches_per_galaxy"],
        augment_d4=cfg["dataset"]["augment_d4"],
        seed=cfg["project"]["seed"],
    )
    val_ds = KineticMultiModalDataset(splits["val"], mode="full_galaxy")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=(device.type == "cuda"),
    )

    forward_op = DifferentiablePSFForwardOperator(
        psf_fwhm_arcsec=cfg["physics"]["galex_fuv_fwhm_arcsec"],
        pixel_scale_arcsec=cfg["physics"]["target_pixel_scale_arcsec"],
        kernel_size=cfg["physics"]["psf_kernel_size_px"],
        downsample_factor=cfg["physics"]["downsample_factor"],
    ).to(device)

    model = KineticNet(
        base_ch=cfg["model"]["base_channels"],
        use_positivity_head=cfg["model"]["use_positivity_head"],
    ).to(device)

    criterion = KineticPhysicsLoss(
        forward_op=forward_op,
        lambda_flux=cfg["training"]["lambda_flux"],
        lambda_tv=cfg["training"]["lambda_tv"],
        lambda_grad_leak=cfg["training"]["lambda_grad_leak"],  # FIX (BUG-8): wire config key to loss
        outskirt_weight=cfg["training"]["outskirt_weight"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["training"]["epochs"], eta_min=1e-6
    )

    ckpt_dir = Path(cfg["paths"]["outputs_dir"]) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "kinetic_best.pt"
    best_val_score = float("inf")

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        running = {"total": 0.0, "psf": 0.0, "flux": 0.0, "leak": 0.0}

        for batch in train_loader:
            fuv_init = batch["fuv_hr_init"].to(device)
            fuv_lr   = batch["fuv_lr_obs"].to(device)
            sdr_norm = batch["sdr_hr_norm"].to(device)

            optimizer.zero_grad()
            pred_hr = model(fuv_init, sdr_norm)
            # FIX (BUG-8/GAP-6): pass fuv_hr_init so the leakage penalty is active during training
            losses = criterion(pred_hr, fuv_lr, sdr_norm, fuv_hr_init=fuv_init)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            for k in running:
                running[k] += float(losses[k].item())

        scheduler.step()
        n_batches = max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        val_flux_errs = []
        with torch.no_grad():
            for i in range(len(val_ds)):
                sample  = val_ds[i]
                fuv_init = sample["fuv_hr_init"].unsqueeze(0).to(device)
                fuv_lr   = sample["fuv_lr_obs"].unsqueeze(0).to(device)
                sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).to(device)

                pred_hr = model(fuv_init, sdr_norm)
                # Validation: omit leakage penalty (no fuv_hr_init) for a clean loss signal
                v_losses = criterion(pred_hr, fuv_lr, sdr_norm)
                val_loss += float(v_losses["total"].item())

                lr_fwd = forward_op(pred_hr)
                metrics = evaluate_galaxy_photometry(
                    fuv_init[0, 0].cpu().numpy(),
                    pred_hr[0, 0].cpu().numpy(),
                    fuv_lr[0, 0].cpu().numpy(),
                    lr_fwd[0, 0].cpu().numpy(),
                    pixel_scale_arcsec=cfg["physics"]["target_pixel_scale_arcsec"],
                    core_r=cfg["evaluation"]["core_radius_arcsec"],
                    outskirt_r_out=cfg["evaluation"]["outskirt_r_out_arcsec"],
                )
                val_flux_errs.append(metrics["global_flux_err_pct"])

        mean_val_loss = val_loss / max(1, len(val_ds))
        mean_flux_err = float(np.mean(val_flux_errs))

        if mean_val_loss < best_val_score:
            best_val_score = mean_val_loss
            torch.save({"model_state": model.state_dict(), "config": cfg}, best_ckpt)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d}/{cfg['training']['epochs']:03d} | "
                f"Train Loss: {running['total']/n_batches:.4f} "
                f"(PSF: {running['psf']/n_batches:.4f} | "
                f"Flux: {running['flux']/n_batches:.4f} | "
                f"Leak: {running['leak']/n_batches:.4f}) | "
                f"Val Loss: {mean_val_loss:.4f} | Val Flux Err: {mean_flux_err:.3f}%"
            )

    print(f"[KINETIC Train] Saved best checkpoint -> {best_ckpt}")
    evaluate_test_suite(cfg, best_ckpt)
    return best_ckpt


def evaluate_test_suite(cfg: Dict, ckpt_path: Path) -> None:
    """Run held-out FUV+SDR photometry audit + Synthetic Ground-Truth SDR degradation benchmark."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # FIX (BUG-5): weights_only=False required for checkpoint dicts with non-tensor data (config dict)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = KineticNet(
        base_ch=cfg["model"]["base_channels"],
        use_positivity_head=cfg["model"]["use_positivity_head"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    forward_op = DifferentiablePSFForwardOperator(
        psf_fwhm_arcsec=cfg["physics"]["galex_fuv_fwhm_arcsec"],
        pixel_scale_arcsec=cfg["physics"]["target_pixel_scale_arcsec"],
        kernel_size=cfg["physics"]["psf_kernel_size_px"],
        downsample_factor=cfg["physics"]["downsample_factor"],
    ).to(device)

    splits = create_galaxy_splits(
        manifest_csv=cfg["paths"]["manifest_csv"],
        split_ratios=tuple(cfg["dataset"]["split_ratios"]),
        seed=cfg["project"]["seed"],
    )
    test_ds = KineticMultiModalDataset(splits["test"], mode="full_galaxy")

    rows = []

    with torch.no_grad():
        for i in range(len(test_ds)):
            sample   = test_ds[i]
            fuv_init = sample["fuv_hr_init"].unsqueeze(0).to(device)
            fuv_lr   = sample["fuv_lr_obs"].unsqueeze(0).to(device)
            sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).to(device)
            sdr_raw  = sample["sdr_hr_raw"].unsqueeze(0).to(device)

            pred_hr = model(fuv_init, sdr_norm)
            lr_fwd  = forward_op(pred_hr)
            m = evaluate_galaxy_photometry(
                fuv_init[0, 0].cpu().numpy(),
                pred_hr[0, 0].cpu().numpy(),
                fuv_lr[0, 0].cpu().numpy(),
                lr_fwd[0, 0].cpu().numpy(),
                pixel_scale_arcsec=cfg["physics"]["target_pixel_scale_arcsec"],
            )
            m["test_galaxy_idx"] = i

            # FIX (GAP-2): Synthetic Ground-Truth benchmark — degrade HR SDSS with GALEX PSF and restore.
            # This provides an exact pixel-level ground truth for PSNR/SSIM that cannot be obtained
            # from real GALEX data (where true HR UV is unknown).
            sdr_pos      = torch.clamp(sdr_raw, min=0.0)
            sdr_blurred  = forward_op.convolve_hr(sdr_pos)   # PSF-blurred, still on HR grid
            sdr_restored = model(sdr_blurred, sdr_norm)       # restore using guide = original HR SDSS

            gt_np  = sdr_pos[0, 0].cpu().numpy()
            rec_np = sdr_restored[0, 0].cpu().numpy()
            dr = max(float(gt_np.max() - gt_np.min()), 1e-6)
            synth_psnr = float(peak_signal_noise_ratio(gt_np, rec_np, data_range=dr))
            synth_ssim = float(structural_similarity(gt_np, rec_np, data_range=dr))

            # FIX (GAP-2): Store per-galaxy synth metrics in the row dict so they appear in CSV
            m["synth_psnr_db"] = round(synth_psnr, 3)
            m["synth_ssim"]    = round(synth_ssim, 4)
            rows.append(m)

    res_df = pd.DataFrame(rows)
    out_csv = Path(cfg["paths"]["outputs_dir"]) / "test_photometry_metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    print("\n=== KINETIC Held-Out Test Benchmark ===")
    print(res_df.to_string(index=False))
    print(f"\nMean Global Flux Error     : {res_df['global_flux_err_pct'].mean():.3f}%  (Target: < {cfg['evaluation']['max_flux_error_pct']}%)")
    print(f"Mean R_e Sharpening        : {res_df['re_sharpening_pct'].mean():.2f}%")
    print(f"Synthetic GT PSNR          : {res_df['synth_psnr_db'].mean():.2f} dB")
    print(f"Synthetic GT SSIM          : {res_df['synth_ssim'].mean():.4f}")
    print(f"\n[KINETIC Test] Results saved -> {out_csv}")
