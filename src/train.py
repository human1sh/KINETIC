import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from src.baselines import (
    bicubic_upsample_flux_conserving,
    richardson_lucy_deconvolve,
    wald_degrade_hr_to_init,
)
from src.dataset import KineticMultiModalDataset, create_galaxy_splits
from src.loss import KineticPhysicsLoss
from src.model import KineticNet
from src.photometry import compute_half_light_radius_arcsec, compute_radial_masks, evaluate_galaxy_photometry
from src.psf_physics import DifferentiablePSFForwardOperator


def train_and_evaluate(cfg: Dict, resume_ckpt: Optional[str] = None) -> Path:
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
        mode="full_galaxy_aug",
        patch_size_px=cfg["dataset"]["patch_size_px"],
        patches_per_galaxy=cfg["dataset"].get("aug_repeats_per_galaxy", 4),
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
        enforce_flux_conservation=cfg["model"].get("enforce_flux_conservation", True),
        rl_steps=cfg["model"].get("rl_steps", 12),
    ).to(device)

    if resume_ckpt is not None and Path(resume_ckpt).exists():
        prev = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(prev["model_state"], strict=True)
        print(f"[KINETIC Train] Resumed weights from {resume_ckpt}")

    criterion = KineticPhysicsLoss(
        forward_op=forward_op,
        lambda_flux=cfg["training"]["lambda_flux"],
        lambda_poisson=cfg["training"].get("lambda_poisson", 0.25),
        lambda_tv=cfg["training"]["lambda_tv"],
        lambda_grad_leak=cfg["training"]["lambda_grad_leak"],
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
            fuv_lr = batch["fuv_lr_obs"].to(device)
            sdr_norm = batch["sdr_hr_norm"].to(device)
            nuv_norm = batch["nuv_hr_norm"].to(device)

            optimizer.zero_grad()
            pred_hr = model(fuv_init, sdr_norm, nuv_norm)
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
        val_out_errs = []
        with torch.no_grad():
            for i in range(len(val_ds)):
                sample = val_ds[i]
                fuv_init = sample["fuv_hr_init"].unsqueeze(0).to(device)
                fuv_lr = sample["fuv_lr_obs"].unsqueeze(0).to(device)
                sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).to(device)
                nuv_norm = sample["nuv_hr_norm"].unsqueeze(0).to(device)

                pred_hr = model(fuv_init, sdr_norm, nuv_norm)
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
                val_out_errs.append(metrics["outskirt_flux_err_pct"])

        mean_val_loss = val_loss / max(1, len(val_ds))
        mean_flux_err = float(np.mean(val_flux_errs))
        mean_out_err = float(np.mean(val_out_errs))

        if mean_val_loss < best_val_score:
            best_val_score = mean_val_loss
            torch.save({"model_state": model.state_dict(), "config": cfg}, best_ckpt)

        if epoch % 5 == 0 or epoch == 1 or epoch == cfg["training"]["epochs"]:
            print(
                f"Epoch {epoch:03d}/{cfg['training']['epochs']:03d} | "
                f"Train: {running['total']/n_batches:.4f} "
                f"(PSF: {running['psf']/n_batches:.4f} | Flux: {running['flux']/n_batches:.4f}) | "
                f"Val: {mean_val_loss:.4f} | GlobalFE: {mean_flux_err:.3f}% | OutFE: {mean_out_err:.3f}%"
            )

    print(f"[KINETIC Train] Saved best checkpoint -> {best_ckpt}")
    evaluate_test_suite(cfg, best_ckpt)
    return best_ckpt


def _wald_metrics(
    gt_np: np.ndarray,
    rec_np: np.ndarray,
    px_scale: float,
    core_r: float,
    out_r: float,
) -> Dict[str, float]:
    dr = max(float(gt_np.max() - gt_np.min()), 1e-6)
    psnr = float(peak_signal_noise_ratio(gt_np, rec_np, data_range=dr))
    ssim = float(structural_similarity(gt_np, rec_np, data_range=dr))
    gt_sum = float(np.sum(np.maximum(gt_np, 0.0)))
    rec_sum = float(np.sum(np.maximum(rec_np, 0.0)))
    flux_err = abs(rec_sum - gt_sum) / (gt_sum + 1e-8) * 100.0
    r_map = compute_radial_masks(gt_np.shape[0], gt_np.shape[1], px_scale)
    re_gt = compute_half_light_radius_arcsec(gt_np, r_map, max_r=out_r)
    re_rec = compute_half_light_radius_arcsec(rec_np, r_map, max_r=out_r)
    re_err_pct = abs(re_rec - re_gt) / (re_gt + 1e-8) * 100.0
    return {
        "wald_psnr_db": round(psnr, 3),
        "wald_ssim": round(ssim, 4),
        "wald_flux_err_pct": round(flux_err, 4),
        "wald_re_err_pct": round(re_err_pct, 2),
    }


def evaluate_test_suite(cfg: Dict, ckpt_path: Path) -> None:
    """Run held-out GALEX+SDSS photometry audit + classical baselines + Wald-protocol benchmark."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = KineticNet(
        base_ch=cfg["model"]["base_channels"],
        use_positivity_head=cfg["model"]["use_positivity_head"],
        enforce_flux_conservation=cfg["model"].get("enforce_flux_conservation", True),
        rl_steps=cfg["model"].get("rl_steps", 12),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    px_scale = cfg["physics"]["target_pixel_scale_arcsec"]
    core_r = cfg["evaluation"]["core_radius_arcsec"]
    out_r = cfg["evaluation"]["outskirt_r_out_arcsec"]

    forward_op = DifferentiablePSFForwardOperator(
        psf_fwhm_arcsec=cfg["physics"]["galex_fuv_fwhm_arcsec"],
        pixel_scale_arcsec=px_scale,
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
    method_names = [
        "Bicubic Upsampling",
        "Richardson-Lucy (15 iter)",
        "KINETIC (No-Guide)",
        "KINETIC (SDSS-Only)",
        "KINETIC (SDSS+NUV Tri-Band)",
    ]
    real_accum = {name: [] for name in method_names}
    wald_accum = {name: [] for name in method_names}

    with torch.no_grad():
        for i in range(len(test_ds)):
            sample = test_ds[i]
            fuv_init = sample["fuv_hr_init"].unsqueeze(0).to(device)
            fuv_lr = sample["fuv_lr_obs"].unsqueeze(0).to(device)
            sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).to(device)
            nuv_norm = sample["nuv_hr_norm"].unsqueeze(0).to(device)
            sdr_raw = sample["sdr_hr_raw"].unsqueeze(0).to(device)
            zero_guide = torch.zeros_like(sdr_norm)

            # ---- Track A: Real Held-Out GALEX FUV + NUV + SDSS r-band ----
            pred_tri, std_d4 = model.predict_with_d4_uncertainty(fuv_init, sdr_norm, nuv_norm)
            real_preds = {
                "Bicubic Upsampling": bicubic_upsample_flux_conserving(
                    fuv_lr, scale_factor=forward_op.downsample_factor
                ),
                "Richardson-Lucy (15 iter)": richardson_lucy_deconvolve(
                    fuv_init, forward_op, n_iter=15
                ),
                "KINETIC (No-Guide)": model(fuv_init, zero_guide, zero_guide),
                "KINETIC (SDSS-Only)": model(fuv_init, sdr_norm, zero_guide),
                "KINETIC (SDSS+NUV Tri-Band)": pred_tri,
            }

            for name, pred_hr in real_preds.items():
                lr_fwd = forward_op(pred_hr)
                m_real = evaluate_galaxy_photometry(
                    fuv_init[0, 0].cpu().numpy(),
                    pred_hr[0, 0].cpu().numpy(),
                    fuv_lr[0, 0].cpu().numpy(),
                    lr_fwd[0, 0].cpu().numpy(),
                    pixel_scale_arcsec=px_scale,
                    core_r=core_r,
                    outskirt_r_out=out_r,
                )
                real_accum[name].append(m_real)

            # ---- Track B: Synthetic Wald-Protocol Ground Truth ----
            sdr_pos = torch.clamp(sdr_raw, min=0.0)
            sdr_lr, sdr_hr_init = wald_degrade_hr_to_init(sdr_pos, forward_op)
            gt_np = sdr_pos[0, 0].cpu().numpy()

            wald_preds = {
                "Bicubic Upsampling": sdr_hr_init,
                "Richardson-Lucy (15 iter)": richardson_lucy_deconvolve(
                    sdr_hr_init, forward_op, n_iter=15
                ),
                "KINETIC (No-Guide)": model(sdr_hr_init, zero_guide, zero_guide),
                "KINETIC (SDSS-Only)": model(sdr_hr_init, sdr_norm, zero_guide),
                "KINETIC (SDSS+NUV Tri-Band)": model(sdr_hr_init, sdr_norm, nuv_norm),
            }

            for name, rec_hr in wald_preds.items():
                wm = _wald_metrics(gt_np, rec_hr[0, 0].cpu().numpy(), px_scale, core_r, out_r)
                wald_accum[name].append(wm)

            # Per-galaxy KINETIC Tri-Band summary row (+ D4 epistemic uncertainty)
            m_k = dict(real_accum["KINETIC (SDSS+NUV Tri-Band)"][-1])
            m_k["test_galaxy_idx"] = i
            m_k["d4_rel_unc_pct"] = round(
                float(std_d4.sum() / torch.clamp(pred_tri.sum(), min=1e-8) * 100.0), 3
            )
            m_k["synth_psnr_db"] = wald_accum["KINETIC (SDSS+NUV Tri-Band)"][-1]["wald_psnr_db"]
            m_k["synth_ssim"] = wald_accum["KINETIC (SDSS+NUV Tri-Band)"][-1]["wald_ssim"]
            rows.append(m_k)

    res_df = pd.DataFrame(rows)
    out_csv = Path(cfg["paths"]["outputs_dir"]) / "test_photometry_metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    # Aggregate honest baseline comparison table
    summary_rows = []
    for name in method_names:
        r_df = pd.DataFrame(real_accum[name])
        w_df = pd.DataFrame(wald_accum[name])
        summary_rows.append({
            "method": name,
            "real_global_flux_err_pct": round(float(r_df["global_flux_err_pct"].mean()), 3),
            "real_outskirt_flux_err_pct": round(float(r_df["outskirt_flux_err_pct"].mean()), 3),
            "real_re_sharpening_pct": round(float(r_df["re_sharpening_pct"].mean()), 2),
            "real_peak_boost": round(float(r_df["peak_boost"].mean()), 2),
            "real_fwd_lr_psnr_db": round(float(r_df["forward_lr_psnr_db"].mean()), 2),
            "real_fwd_lr_ssim": round(float(r_df["forward_lr_ssim"].mean()), 4),
            "wald_psnr_db": round(float(w_df["wald_psnr_db"].mean()), 2),
            "wald_ssim": round(float(w_df["wald_ssim"].mean()), 4),
            "wald_flux_err_pct": round(float(w_df["wald_flux_err_pct"].mean()), 3),
            "wald_re_err_pct": round(float(w_df["wald_re_err_pct"].mean()), 2),
        })

    reports_dir = Path(cfg["paths"]["outputs_dir"]) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    base_df = pd.DataFrame(summary_rows)
    base_csv = reports_dir / "baseline_comparison.csv"
    base_json = reports_dir / "baseline_comparison.json"
    base_df.to_csv(base_csv, index=False)
    with open(base_json, "w") as f:
        json.dump(summary_rows, f, indent=2)

    print("\n=== KINETIC Held-Out Test Benchmark (Per Galaxy) ===")
    print(res_df.to_string(index=False))
    print(f"\n=== Honest Classical Baselines vs KINETIC ({len(test_ds)} Held-Out Galaxies) ===")
    print(base_df.to_string(index=False))
    print(f"\nMean Global Flux Error     : {res_df['global_flux_err_pct'].mean():.3f}%  (Target: < {cfg['evaluation']['max_flux_error_pct']}%)")
    print(f"Mean Outskirt Flux Error   : {res_df['outskirt_flux_err_pct'].mean():.3f}%  (Target: < {cfg['evaluation']['max_flux_error_pct']}%)")
    print(f"Mean R_e Sharpening        : {res_df['re_sharpening_pct'].mean():.2f}%")
    print(f"Wald-Protocol GT PSNR      : {res_df['synth_psnr_db'].mean():.2f} dB | SSIM: {res_df['synth_ssim'].mean():.4f}")
    print(f"\n[KINETIC Test] Results saved -> {out_csv} & {base_csv}")
