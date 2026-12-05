"""Publication-grade diagnostic figures for KINETIC."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from astropy.stats import sigma_clipped_stats

from src.baselines import richardson_lucy_deconvolve
from src.dataset import KineticMultiModalDataset, create_galaxy_splits
from src.model import KineticNet
from src.photometry import (
    compute_radial_masks,
    compute_uv_optical_radial_diagnostics,
    evaluate_galaxy_photometry,
)
from src.psf_physics import DifferentiablePSFForwardOperator
from src.wcs_aligner import load_2d_fits


def _arcsinh_display(img: np.ndarray, p_low: float = 5.0, p_high: float = 99.5) -> np.ndarray:
    """Astronomical arcsinh stretch normalized between percentile bounds for crisp faint-outskirt display."""
    pos = np.maximum(img, 0.0)
    vmin = float(np.percentile(pos, p_low))
    vmax = max(float(np.percentile(pos, p_high)), vmin + 1e-8)
    scaled = np.clip((pos - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.arcsinh(10.0 * scaled) / np.arcsinh(10.0)


def _azimuthal_profile(img: np.ndarray, r_map: np.ndarray, bin_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    means = np.zeros_like(r_centers)
    for i in range(len(r_centers)):
        mask = (r_map >= bin_edges[i]) & (r_map < bin_edges[i + 1])
        means[i] = float(np.mean(img[mask])) if np.any(mask) else 0.0
    return r_centers, means


def generate_diagnostic_figures(cfg: Dict, ckpt_path: str) -> List[Path]:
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

    fig_dir = Path(cfg["paths"]["outputs_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(cfg["paths"]["outputs_dir"]) / "reports"

    n_gal = len(test_ds)
    records = []

    with torch.no_grad():
        for i in range(n_gal):
            sample = test_ds[i]
            fuv_init = sample["fuv_hr_init"].unsqueeze(0).to(device)
            fuv_lr = sample["fuv_lr_obs"].unsqueeze(0).to(device)
            sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).to(device)
            nuv_norm = sample["nuv_hr_norm"].unsqueeze(0).to(device)
            sdr_raw = sample["sdr_hr_raw"].unsqueeze(0).to(device)

            pred_hr, std_hr = model.predict_with_d4_uncertainty(fuv_init, sdr_norm, nuv_norm)
            rl_hr = richardson_lucy_deconvolve(fuv_init, forward_op, n_iter=15)
            lr_fwd = forward_op(pred_hr)

            fuv_init_np = fuv_init[0, 0].cpu().numpy()
            pred_hr_np = pred_hr[0, 0].cpu().numpy()
            std_hr_np = std_hr[0, 0].cpu().numpy()
            rl_hr_np = rl_hr[0, 0].cpu().numpy()
            fuv_lr_np = fuv_lr[0, 0].cpu().numpy()
            lr_fwd_np = lr_fwd[0, 0].cpu().numpy()
            sdr_np = sdr_raw[0, 0].cpu().numpy()

            metrics = evaluate_galaxy_photometry(
                fuv_init_np,
                pred_hr_np,
                fuv_lr_np,
                lr_fwd_np,
                pixel_scale_arcsec=px_scale,
                core_r=cfg["evaluation"]["core_radius_arcsec"],
                outskirt_r_out=cfg["evaluation"]["outskirt_r_out_arcsec"],
            )
            records.append({
                "idx": i,
                "npz_path": splits["test"][i],
                "fuv_init": fuv_init_np,
                "pred_hr": pred_hr_np,
                "std_hr": std_hr_np,
                "rl_hr": rl_hr_np,
                "fuv_lr": fuv_lr_np,
                "lr_fwd": lr_fwd_np,
                "sdr": sdr_np,
                "metrics": metrics,
            })

    saved_paths: List[Path] = []

    # Select up to 6 representative galaxies evenly stratified across the held-out test set
    # for crisp multi-panel visualization (all metrics/benchmarks still cover 100% of test set).
    if n_gal > 6:
        show_indices = np.linspace(0, n_gal - 1, 6, dtype=int).tolist()
        display_records = [records[idx] for idx in show_indices]
    else:
        display_records = records
    n_show = len(display_records)

    # -------------------------------------------------------------------------
    # Figure 1: Multi-Panel Visual Restoration & Forward-Model Residual Audit
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(n_show, 4, figsize=(14.5, 3.2 * n_show), constrained_layout=True)
    if n_show == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "SDSS r-band Guide (1.3\" PSF)",
        "GALEX FUV Input (4.2\" PSF)",
        "KINETIC Restored FUV (HR)",
        "Forward PSF Residual (LR Grid)",
    ]

    for row_idx, rec in enumerate(display_records):
        h, w = rec["pred_hr"].shape
        half_fov = (h * px_scale) / 2.0
        extent = [-half_fov, half_fov, -half_fov, half_fov]
        m = rec["metrics"]

        pos_init = np.maximum(rec["fuv_init"], 0.0)
        vmin = float(np.percentile(pos_init, 5.0))
        vmax = max(float(np.percentile(pos_init, 99.5)), vmin + 1e-8)

        def stretch_shared(arr: np.ndarray) -> np.ndarray:
            s = np.clip((np.maximum(arr, 0.0) - vmin) / (vmax - vmin), 0.0, 1.5)
            return np.arcsinh(10.0 * s) / np.arcsinh(15.0)

        axes[row_idx, 0].imshow(_arcsinh_display(rec["sdr"]), origin="lower", extent=extent, cmap="gray_r")
        axes[row_idx, 1].imshow(stretch_shared(rec["fuv_init"]), origin="lower", extent=extent, cmap="magma", vmin=0, vmax=1)
        axes[row_idx, 2].imshow(stretch_shared(rec["pred_hr"]), origin="lower", extent=extent, cmap="magma", vmin=0, vmax=1)

        resid = rec["lr_fwd"] - rec["fuv_lr"]
        rmax = max(float(np.percentile(np.abs(rec["fuv_lr"]), 99.0)) * 0.25, 1e-7)
        axes[row_idx, 3].imshow(resid, origin="lower", extent=extent, cmap="coolwarm", vmin=-rmax, vmax=rmax)

        axes[row_idx, 0].set_ylabel(f"Test Gal #{rec['idx']}\nΔDec [arcsec]", fontsize=10, fontweight="bold")
        axes[row_idx, 2].text(
            0.04, 0.94,
            f"Global FE: {m['global_flux_err_pct']:.2f}% | Out FE: {m['outskirt_flux_err_pct']:.2f}%\n"
            f"ΔRe: {-m['re_sharpening_pct']:+.1f}% | Peak: {m['peak_boost']:.2f}×",
            transform=axes[row_idx, 2].transAxes,
            color="white",
            fontsize=8.0,
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.70),
        )
        axes[row_idx, 3].text(
            0.04, 0.94,
            f"LR PSNR: {m['forward_lr_psnr_db']:.2f} dB\nLR SSIM: {m['forward_lr_ssim']:.3f}",
            transform=axes[row_idx, 3].transAxes,
            color="black",
            fontsize=8.2,
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.82),
        )

        for col_idx in range(4):
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(col_titles[col_idx], fontsize=10.5, fontweight="bold")
            if row_idx == n_show - 1:
                axes[row_idx, col_idx].set_xlabel("ΔRA [arcsec]", fontsize=9.5)

    panel_path = fig_dir / "02_test_galaxies_restoration_panel.png"
    fig.savefig(panel_path, dpi=300)
    plt.close(fig)
    saved_paths.append(panel_path)

    # -------------------------------------------------------------------------
    # Figure 3: Calibrated AB Surface-Brightness & Sigma_SFR Radial Profiles
    # -------------------------------------------------------------------------
    # Morrissey et al. (2007): ZP_FUV = 18.82 AB mag (CPS); SDSS nanomaggies: ZP_r = 22.50 AB mag
    # Kennicutt & Evans (2012): log10(Sigma_SFR [M_sun/yr/kpc^2]) = 7.2095 - 0.4 * mu_FUV (z=0)
    zp_fuv = 18.82
    zp_sdr = 22.50
    px_area = px_scale ** 2

    def _flux_to_mu(flux_per_px: np.ndarray, zp: float) -> np.ndarray:
        sb = flux_per_px / px_area
        out = np.full_like(sb, np.nan, dtype=np.float64)
        valid = sb > 1e-10
        out[valid] = zp - 2.5 * np.log10(sb[valid])
        return out

    n_cols = min(3, n_show)
    n_rows = int(np.ceil(n_show / n_cols))
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(5.1 * n_cols, 4.1 * n_rows), constrained_layout=True)
    axes2 = np.atleast_1d(axes2).ravel()

    bin_edges = np.arange(0.0, 18.5, 1.0)
    core_r = cfg["evaluation"]["core_radius_arcsec"]

    for i, rec in enumerate(display_records):
        ax = axes2[i]
        h, w = rec["pred_hr"].shape
        r_map = compute_radial_masks(h, w, px_scale)

        r_c, prof_init = _azimuthal_profile(np.maximum(rec["fuv_init"], 0.0), r_map, bin_edges)
        _, prof_rl = _azimuthal_profile(np.maximum(rec["rl_hr"], 0.0), r_map, bin_edges)
        _, prof_pred = _azimuthal_profile(np.maximum(rec["pred_hr"], 0.0), r_map, bin_edges)
        _, prof_std = _azimuthal_profile(np.maximum(rec["std_hr"], 0.0), r_map, bin_edges)
        _, prof_sdr = _azimuthal_profile(np.maximum(rec["sdr"], 0.0), r_map, bin_edges)

        mu_init = _flux_to_mu(prof_init, zp_fuv)
        mu_rl = _flux_to_mu(prof_rl, zp_fuv)
        mu_pred = _flux_to_mu(prof_pred, zp_fuv)
        mu_hi = _flux_to_mu(prof_pred + prof_std, zp_fuv)
        mu_lo = _flux_to_mu(np.maximum(prof_pred - prof_std, 1e-10), zp_fuv)
        mu_sdr = _flux_to_mu(prof_sdr, zp_sdr)

        ax.plot(r_c, mu_sdr, linestyle=":", color="gray", linewidth=1.6, label="SDSS r-band (ZP 22.50)")
        ax.plot(r_c, mu_init, marker="o", markersize=3.2, color="#1f77b4", linewidth=1.7, label="GALEX FUV (4.2\" PSF)")
        ax.plot(r_c, mu_rl, linestyle="--", color="#2ca02c", linewidth=1.5, label="Richardson-Lucy (15 iter)")
        ax.plot(r_c, mu_pred, marker="s", markersize=3.2, color="#d62728", linewidth=2.0, label="KINETIC Tri-Band (±1σ D4)")
        ax.fill_between(r_c, mu_hi, mu_lo, color="#d62728", alpha=0.22)

        ax.axvline(core_r, color="black", linestyle="--", alpha=0.45, linewidth=1.0, label="Core / Outskirt (4\")")
        ax.set_ylim(30.5, 19.0)  # Astronomical convention: brighter surface brightness at top
        ax.set_xlim(0, 18)

        # Right y-axis: exact unobscured FUV Star-Formation Rate Surface Density (Kennicutt & Evans 2012)
        if i % n_cols == n_cols - 1 or i == n_show - 1:
            ax_r = ax.twinx()
            ax_r.set_ylim(7.2095 - 0.4 * 30.5, 7.2095 - 0.4 * 19.0)
            ax_r.set_ylabel(r"$\log_{10}\,\Sigma_{\mathrm{SFR,FUV}}\;[M_\odot\,\mathrm{yr}^{-1}\,\mathrm{kpc}^{-2}]$", fontsize=8.8)

        m = rec["metrics"]
        ax.set_title(
            f"Test Gal #{rec['idx']} (ΔRe: {-m['re_sharpening_pct']:+.1f}%, Peak {m['peak_boost']:.2f}×)",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.set_xlabel("Galactocentric Radius [arcsec]", fontsize=9.5)
        if i % n_cols == 0:
            ax.set_ylabel(r"AB Surface Brightness $\mu$ [mag arcsec$^{-2}$]", fontsize=9.2)
        ax.grid(True, which="both", alpha=0.25)
        if i == 0:
            ax.legend(fontsize=7.3, loc="lower left")

    for j in range(n_show, len(axes2)):
        axes2[j].axis("off")

    prof_path = fig_dir / "03_radial_surface_brightness_profiles.png"
    fig2.savefig(prof_path, dpi=300)
    plt.close(fig2)
    saved_paths.append(prof_path)

    # -------------------------------------------------------------------------
    # Figure 3: Classical Baselines vs KINETIC (Real + Wald Protocol)
    # -------------------------------------------------------------------------
    base_csv = reports_dir / "baseline_comparison.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        short_map = {
            "Bicubic Upsampling": "Bicubic",
            "Richardson-Lucy (15 iter)": "RL\n(15 iter)",
            "KINETIC (No-Guide)": "KINETIC\n(No-Guide)",
            "KINETIC (No-Guide Ablation)": "KINETIC\n(No-Guide)",
            "KINETIC (SDSS-Only)": "KINETIC\n(SDSS)",
            "KINETIC (SDSS-Guided)": "KINETIC\n(SDSS)",
            "KINETIC (SDSS+NUV Tri-Band)": "KINETIC\n(SDSS+NUV)",
        }
        labels = [short_map.get(m, m) for m in bdf["method"]]
        x = np.arange(len(bdf))
        palette = ["#7f7f7f", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
        colors = palette[: len(bdf)]

        fig3, axes3 = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)

        # (A) Real Forward LR PSNR
        bars = axes3[0, 0].bar(x, bdf["real_fwd_lr_psnr_db"], color=colors, width=0.58)
        axes3[0, 0].set_title("A. Real GALEX FUV: Forward-PSF LR PSNR (↑)", fontweight="bold")
        axes3[0, 0].set_ylabel("Forward LR PSNR [dB]")
        axes3[0, 0].set_xticks(x, labels)
        axes3[0, 0].grid(axis="y", alpha=0.3)
        for b, ssim_v in zip(bars, bdf["real_fwd_lr_ssim"]):
            axes3[0, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                             f"{b.get_height():.2f} dB\n(SSIM {ssim_v:.3f})",
                             ha="center", va="bottom", fontsize=8)
        axes3[0, 0].set_ylim(0, max(bdf["real_fwd_lr_psnr_db"]) * 1.18)

        # (B) Global vs Outskirt Flux Error
        w_bar = 0.34
        b1 = axes3[0, 1].bar(x - w_bar / 2, bdf["real_global_flux_err_pct"], width=w_bar, color="#1f77b4", label="Global Flux Err")
        b2 = axes3[0, 1].bar(x + w_bar / 2, bdf["real_outskirt_flux_err_pct"], width=w_bar, color="#9467bd", label="Outskirt (4\"-16\") Flux Err")
        axes3[0, 1].axhline(2.0, color="red", linestyle="--", linewidth=1.3, label="2.0% Radiometric Target")
        axes3[0, 1].set_title("B. Radiometric Flux Conservation Error (↓)", fontweight="bold")
        axes3[0, 1].set_ylabel("Flux Error [%]")
        axes3[0, 1].set_xticks(x, labels)
        axes3[0, 1].grid(axis="y", alpha=0.3)
        axes3[0, 1].legend(fontsize=8)
        for b in list(b1) + list(b2):
            axes3[0, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08,
                             f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=7.5)
        axes3[0, 1].set_ylim(0, max(2.8, float(bdf[["real_global_flux_err_pct", "real_outskirt_flux_err_pct"]].max().max()) * 1.25))

        # (C) Synthetic Wald-Protocol Ground Truth PSNR & SSIM
        bars_w = axes3[1, 0].bar(x, bdf["wald_psnr_db"], color=colors, width=0.58)
        axes3[1, 0].set_title("C. Synthetic Wald-Protocol Ground Truth PSNR (↑)", fontweight="bold")
        axes3[1, 0].set_ylabel("HR Ground-Truth PSNR [dB]")
        axes3[1, 0].set_xticks(x, labels)
        axes3[1, 0].grid(axis="y", alpha=0.3)
        for b, ssim_v in zip(bars_w, bdf["wald_ssim"]):
            axes3[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2,
                             f"{b.get_height():.2f} dB\n(SSIM {ssim_v:.3f})",
                             ha="center", va="bottom", fontsize=8)
        axes3[1, 0].set_ylim(0, max(bdf["wald_psnr_db"]) * 1.18)

        # (D) Effective Radius Sharpening & Peak Boost
        bars_r = axes3[1, 1].bar(x, bdf["real_re_sharpening_pct"], color=colors, width=0.58)
        axes3[1, 1].axhline(0.0, color="black", linewidth=0.8)
        axes3[1, 1].set_title("D. Real GALEX FUV: R_e Sharpening & Core Peak Boost", fontweight="bold")
        axes3[1, 1].set_ylabel("Mean R_e Sharpening [%]")
        axes3[1, 1].set_xticks(x, labels)
        axes3[1, 1].grid(axis="y", alpha=0.3)
        for b, pk in zip(bars_r, bdf["real_peak_boost"]):
            y_pos = max(b.get_height(), 0.0) + 0.8
            axes3[1, 1].text(b.get_x() + b.get_width() / 2, y_pos,
                             f"{b.get_height():+.1f}%\n({pk:.2f}× peak)",
                             ha="center", va="bottom", fontsize=8)
        axes3[1, 1].set_ylim(min(-5.0, float(bdf["real_re_sharpening_pct"].min()) - 4.0),
                             max(bdf["real_re_sharpening_pct"]) * 1.28)

        base_fig_path = fig_dir / "04_baseline_and_wald_comparison.png"
        fig3.savefig(base_fig_path, dpi=300)
        plt.close(fig3)
        saved_paths.append(base_fig_path)

    # -------------------------------------------------------------------------
    # Figure 4: Honest Failure-Mode Audit (Short-Exposure Poisson Sky Bug)
    # -------------------------------------------------------------------------
    manifest_df = pd.read_csv(cfg["paths"]["manifest_csv"])
    if len(records) > 0:
        # Pick the test galaxy with highest zero-photon border fraction (most exposed to the legacy bug)
        best_rec, best_raw, best_zfrac, best_gal_id = None, None, -1.0, ""
        for rec_cand in records:
            gal_row = manifest_df[manifest_df["npz_path"] == rec_cand["npz_path"]]
            if len(gal_row) == 0:
                continue
            raw_cand, _ = load_2d_fits(gal_row.iloc[0]["fuv_path"])
            h_c, w_c = raw_cand.shape
            bm_c = np.ones((h_c, w_c), dtype=bool)
            bm_c[6 : h_c - 6, 6 : w_c - 6] = False
            bp_c = raw_cand[bm_c]
            bp_c = bp_c[np.isfinite(bp_c)]
            nz_c = bp_c[bp_c != 0.0]
            if nz_c.size >= 20:
                zf = float(np.mean(bp_c == 0.0))
                if zf > best_zfrac:
                    best_zfrac = zf
                    best_rec = rec_cand
                    best_raw = raw_cand
                    best_gal_id = f"gal_{int(gal_row.iloc[0]['galaxy_idx']):03d}"

        if best_rec is not None and best_raw is not None:
            raw_fuv = best_raw
            h, w = raw_fuv.shape
            bmask = np.ones((h, w), dtype=bool)
            bmask[6 : h - 6, 6 : w - 6] = False
            bp = raw_fuv[bmask]
            bp = bp[np.isfinite(bp)]
            nz_bp = bp[bp != 0.0]
            _, buggy_sky, _ = sigma_clipped_stats(nz_bp, sigma=3.0, maxiters=5)
            fixed_sky, _, _ = sigma_clipped_stats(bp, sigma=3.0, maxiters=5)

            fig4, axes4 = plt.subplots(1, 3, figsize=(14.0, 4.1), constrained_layout=True)
            axes4[0].hist(bp * 1e3, bins=25, color="#4c72b0", edgecolor="black", alpha=0.8)
            axes4[0].axvline(buggy_sky * 1e3, color="#d62728", linestyle="--", linewidth=2.0,
                             label=f"Buggy Non-Zero Median ({buggy_sky*1e3:.2f}×10⁻³)")
            axes4[0].axvline(fixed_sky * 1e3, color="#2ca02c", linestyle="-", linewidth=2.0,
                             label=f"Fixed Poisson Mean ({fixed_sky*1e3:.2f}×10⁻³)")
            axes4[0].set_title(
                f"Test Gal #{best_rec['idx']} ({best_gal_id})\n{best_zfrac*100:.1f}% Zero-Photon Sky Border",
                fontweight="bold",
            )
            axes4[0].set_xlabel("Border Pixel Flux [10⁻³ cps]")
            axes4[0].set_ylabel("Pixel Count")
            axes4[0].legend(fontsize=8)
            axes4[0].grid(alpha=0.25)

            buggy_sub = raw_fuv - float(buggy_sky)
            axes4[1].imshow(buggy_sub, origin="lower", cmap="coolwarm", vmin=-0.004, vmax=0.004)
            axes4[1].set_title(
                f"Before Fix: Corrupted Sky-Subtracted\n(ΣFlux = {float(np.nansum(buggy_sub)):.2f}, Deep Negative Pedestal)",
                fontweight="bold",
                fontsize=9.5,
            )
            axes4[1].set_xlabel("Native GALEX x [px]")
            axes4[1].set_ylabel("Native GALEX y [px]")

            m2 = best_rec["metrics"]
            axes4[2].imshow(_arcsinh_display(best_rec["pred_hr"]), origin="lower", cmap="magma")
            axes4[2].set_title(
                f"After Poisson Fix + KINETIC Restored\n"
                f"(Global FE = {m2['global_flux_err_pct']:.2f}%, Out FE = {m2['outskirt_flux_err_pct']:.2f}%, "
                f"PSNR = {m2['forward_lr_psnr_db']:.2f} dB)",
                fontweight="bold",
                fontsize=9.5,
            )
            axes4[2].set_xlabel("HR x [px]")
            axes4[2].set_ylabel("HR y [px]")

            fail_path = fig_dir / "01_poisson_sky_failure_audit.png"
            fig4.savefig(fail_path, dpi=300)
            plt.close(fig4)
            saved_paths.append(fail_path)

    # -------------------------------------------------------------------------
    # Figure 5: ONNX Runtime CPU Latency & Radiometric Drift Benchmark
    # -------------------------------------------------------------------------
    onnx_json = reports_dir / "onnx_benchmark.json"
    if onnx_json.exists():
        with open(onnx_json) as f:
            ob = json.load(f)
        entries = []
        for key, label in [("pytorch_fp32", "PyTorch\nFP32"), ("onnx_fp32", "ORT\nFP32"), ("onnx_int8", "ORT\nINT8")]:
            if key in ob and "mean_ms" in ob[key]:
                entries.append((label, ob[key]))
        if entries:
            fig5, axes5 = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
            xl = np.arange(len(entries))
            lbls = [e[0] for e in entries]
            means = [e[1]["mean_ms"] for e in entries]
            p95s = [e[1]["p95_ms"] for e in entries]
            sizes = [e[1]["size_mb"] for e in entries]
            cols = ["#1f77b4", "#2ca02c", "#d62728" if "REJECTED" in entries[-1][1].get("status", "") else "#ff7f0e"][: len(entries)]

            b = axes5[0].bar(xl, means, color=cols, width=0.52)
            axes5[0].set_title("CPU Inference Latency (100×100 Galaxy)", fontweight="bold")
            axes5[0].set_ylabel("Latency [ms / galaxy] (↓)")
            axes5[0].set_xticks(xl, lbls)
            axes5[0].grid(axis="y", alpha=0.3)
            for bar, m_ms, p95_ms, e in zip(b, means, p95s, entries):
                axes5[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                              f"{m_ms:.1f} ms\n(p95 {p95_ms:.1f}, {e[1]['fps']:.1f} FPS)",
                              ha="center", va="bottom", fontsize=8)
            axes5[0].set_ylim(0, max(means) * 1.28)

            b2 = axes5[1].bar(xl, sizes, color=cols, width=0.52)
            axes5[1].set_title("Artifact Size & Radiometric Guardrail", fontweight="bold")
            axes5[1].set_ylabel("Model Size [MB]")
            axes5[1].set_xticks(xl, lbls)
            axes5[1].grid(axis="y", alpha=0.3)
            for bar, sz_mb, e in zip(b2, sizes, entries):
                st = e[1].get("status", "")
                short_st = "REJECTED" if "REJECTED" in st else st
                axes5[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                              f"{sz_mb:.2f} MB\nFE {e[1]['mean_global_flux_err_pct']:.2f}%\n({short_st})",
                              ha="center", va="bottom", fontsize=7.8)
            axes5[1].set_ylim(0, max(sizes) * 1.35)

            onnx_fig = fig_dir / "05_onnx_latency_benchmark.png"
            fig5.savefig(onnx_fig, dpi=300)
            plt.close(fig5)
            saved_paths.append(onnx_fig)

    # -------------------------------------------------------------------------
    # Figure 6: Resolution-Matched UV vs. Optical Contribution Diagnostics
    #   Col 1: Calibrated Radial (FUV - r) Color (Blue Cloud / Green Valley / Red Seq)
    #   Col 2: Normalized UV-to-Optical Excess R_UV/opt(r) (>1 = UV/sSFR-dominated)
    #   Col 3: Fractional Light Contribution Difference Delta_f = f_FUV(r) - f_r(r)
    # -------------------------------------------------------------------------
    diag_rows = []
    init_diags, pred_diags, hi_diags, lo_diags = [], [], [], []
    for rec in records:
        d_init = compute_uv_optical_radial_diagnostics(rec["fuv_init"], rec["sdr"], px_scale)
        d_pred = compute_uv_optical_radial_diagnostics(rec["pred_hr"], rec["sdr"], px_scale)
        d_hi = compute_uv_optical_radial_diagnostics(rec["pred_hr"] + rec["std_hr"], rec["sdr"], px_scale)
        d_lo = compute_uv_optical_radial_diagnostics(np.maximum(rec["pred_hr"] - rec["std_hr"], 0.0), rec["sdr"], px_scale)
        init_diags.append(d_init)
        pred_diags.append(d_pred)
        hi_diags.append(d_hi)
        lo_diags.append(d_lo)
        diag_rows.append({
            "test_galaxy_idx": rec["idx"],
            "raw_core_fuv_minus_r": d_init["core_fuv_minus_r"],
            "raw_outskirt_fuv_minus_r": d_init["outskirt_fuv_minus_r"],
            "raw_color_gradient": d_init["color_gradient_mag"],
            "global_fuv_minus_r": d_pred["global_fuv_minus_r"],
            "core_fuv_minus_r": d_pred["core_fuv_minus_r"],
            "outskirt_fuv_minus_r": d_pred["outskirt_fuv_minus_r"],
            "color_gradient_out_minus_core": d_pred["color_gradient_mag"],
        })
    reports_dir.mkdir(parents=True, exist_ok=True)
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(reports_dir / "uv_optical_radial_diagnostics.csv", index=False)

    # Figure 6: All held-out test galaxies (24 rows x 3 columns)
    fig6, axes6 = plt.subplots(n_gal, 3, figsize=(15.0, 2.15 * n_gal), constrained_layout=True)
    if n_gal == 1:
        axes6 = np.expand_dims(axes6, axis=0)

    for row_idx, rec in enumerate(records):
        d_init = init_diags[row_idx]
        d_pred = pred_diags[row_idx]
        d_hi = hi_diags[row_idx]
        d_lo = lo_diags[row_idx]
        r_c = d_pred["r_centers"]

        # Col 1: (FUV - r) Color Profile
        ax0 = axes6[row_idx, 0]
        ax0.axhspan(-1.0, 3.0, color="#1f77b4", alpha=0.08)
        ax0.axhspan(3.0, 5.0, color="#2ca02c", alpha=0.08)
        ax0.axhspan(5.0, 9.0, color="#d62728", alpha=0.07)
        ax0.axhline(3.0, color="#1f77b4", linestyle=":", linewidth=0.9, alpha=0.6)
        ax0.axhline(5.0, color="#d62728", linestyle=":", linewidth=0.9, alpha=0.6)
        ax0.plot(r_c, d_init["fuv_minus_r"], marker="o", markersize=2.5, color="#1f77b4", linewidth=1.3, label="Raw GALEX (4.2\")")
        ax0.plot(r_c, d_pred["fuv_minus_r"], marker="s", markersize=2.5, color="#d62728", linewidth=1.7, label="KINETIC (±1σ D4)")
        ax0.fill_between(r_c, d_hi["fuv_minus_r"], d_lo["fuv_minus_r"], color="#d62728", alpha=0.20)
        ax0.axvline(core_r, color="black", linestyle="--", alpha=0.4, linewidth=0.9)
        ax0.set_ylim(0.5, 7.5)
        ax0.set_xlim(0, 18)
        ax0.set_ylabel(f"Gal #{rec['idx']}\n(FUV − r)", fontsize=8.5, fontweight="bold")
        ax0.grid(alpha=0.25)
        ax0.text(
            0.03, 0.92,
            f"Global: {d_pred['global_fuv_minus_r']:.2f} | Δ(out−core): {d_pred['color_gradient_mag']:+.2f}",
            transform=ax0.transAxes, fontsize=7.4, va="top",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82),
        )
        if row_idx == 0:
            ax0.set_title("A. Calibrated Color (FUV − r) [AB mag]\n(<3 Blue Cloud | 3–5 Green Valley | >5 Red)", fontsize=9.5, fontweight="bold")
            ax0.legend(fontsize=7.2, loc="lower right")

        # Col 2: Normalized UV-to-Optical Excess R_UV/opt(r)
        ax1 = axes6[row_idx, 1]
        ax1.axhline(1.0, color="black", linestyle="-", linewidth=1.1, alpha=0.7)
        ax1.axhspan(1.0, 20.0, color="#1f77b4", alpha=0.07)
        ax1.axhspan(0.05, 1.0, color="#d62728", alpha=0.06)
        ax1.plot(r_c, d_init["r_uv_opt"], marker="o", markersize=2.5, color="#1f77b4", linewidth=1.3, label="Raw GALEX")
        ax1.plot(r_c, d_pred["r_uv_opt"], marker="s", markersize=2.5, color="#d62728", linewidth=1.7, label="KINETIC")
        ax1.axvline(core_r, color="black", linestyle="--", alpha=0.4, linewidth=0.9)
        ax1.set_yscale("log")
        ax1.set_ylim(0.08, 12.0)
        ax1.set_xlim(0, 18)
        ax1.set_ylabel(r"$\mathcal{R}_{\mathrm{UV/opt}}$", fontsize=8.8)
        ax1.grid(True, which="both", alpha=0.25)
        if row_idx == 0:
            ax1.set_title("B. Normalized UV/Optical Excess (sSFR Proxy)\n(>1 = UV/SFR-Dominated | <1 = Optical-Dominated)", fontsize=9.5, fontweight="bold")

        # Col 3: Fractional Light Contribution Difference Delta_f(r)
        ax2 = axes6[row_idx, 2]
        df_vals = d_pred["delta_frac"] * 100.0
        bar_cols = ["#1f77b4" if v >= 0 else "#d62728" for v in df_vals]
        ax2.bar(r_c, df_vals, width=0.82, color=bar_cols, alpha=0.82, edgecolor="none")
        ax2.axhline(0.0, color="black", linewidth=0.9)
        ax2.axvline(core_r, color="black", linestyle="--", alpha=0.4, linewidth=0.9)
        ax2.set_xlim(0, 18)
        ax2.set_ylabel(r"$\Delta f$ [%]", fontsize=8.8)
        ax2.grid(axis="y", alpha=0.25)
        if row_idx == 0:
            ax2.set_title("C. Fractional Light Excess Δf = f_FUV − f_r\n(Blue >0: Excess SFR | Red <0: Excess Optical Mass)", fontsize=9.5, fontweight="bold")

        if row_idx == n_gal - 1:
            for col_idx in range(3):
                axes6[row_idx, col_idx].set_xlabel("Galactocentric Radius [arcsec]", fontsize=9.2)

    color_fig = fig_dir / "06_radial_color_and_uv_excess_profiles.png"
    fig6.savefig(color_fig, dpi=180)
    plt.close(fig6)
    saved_paths.append(color_fig)

    # -------------------------------------------------------------------------
    # Figure 7: Population-Level Color Gradient Summary Across All 24 Test Galaxies
    # -------------------------------------------------------------------------
    fig7, (ax7a, ax7b) = plt.subplots(1, 2, figsize=(13.5, 5.6), constrained_layout=True)

    raw_c = diag_df["raw_core_fuv_minus_r"].to_numpy()
    raw_o = diag_df["raw_outskirt_fuv_minus_r"].to_numpy()
    kin_c = diag_df["core_fuv_minus_r"].to_numpy()
    kin_o = diag_df["outskirt_fuv_minus_r"].to_numpy()
    raw_g = diag_df["raw_color_gradient"].to_numpy()
    kin_g = diag_df["color_gradient_out_minus_core"].to_numpy()

    # Panel A: Core vs Outskirt (FUV - r) with Raw -> KINETIC arrows
    lo_lim = min(float(np.min([raw_c, kin_c, raw_o, kin_o])) - 0.4, 1.5)
    hi_lim = max(float(np.max([raw_c, kin_c, raw_o, kin_o])) + 0.4, 5.8)
    ax7a.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color="black", linestyle="--", linewidth=1.2, label="Flat Gradient (Core = Outskirt)")
    ax7a.fill_between([lo_lim, hi_lim], [lo_lim, hi_lim], hi_lim, color="#1f77b4", alpha=0.06)
    ax7a.fill_between([lo_lim, hi_lim], lo_lim, [lo_lim, hi_lim], color="#d62728", alpha=0.05)

    for rc, ro, kc, ko in zip(raw_c, raw_o, kin_c, kin_o):
        ax7a.annotate(
            "", xy=(kc, ko), xytext=(rc, ro),
            arrowprops=dict(arrowstyle="->", color="gray", alpha=0.55, lw=1.0),
        )
    ax7a.scatter(raw_c, raw_o, s=42, facecolors="none", edgecolors="#1f77b4", linewidths=1.5, label="Raw GALEX (4.2\" PSF)", zorder=3)
    ax7a.scatter(kin_c, kin_o, s=44, color="#d62728", marker="s", label="KINETIC Tri-Band", zorder=4)
    ax7a.text(lo_lim + 0.15, hi_lim - 0.25, "Central Starburst\n(Blue Core, Δ > 0)", fontsize=8.8, fontweight="bold", color="#1f77b4", va="top")
    ax7a.text(hi_lim - 0.15, lo_lim + 0.15, "Inside-Out Quenching /\nOuter SF Disk (Δ < 0)", fontsize=8.8, fontweight="bold", color="#b22222", ha="right", va="bottom")
    ax7a.set_xlim(lo_lim, hi_lim)
    ax7a.set_ylim(lo_lim, hi_lim)
    ax7a.set_xlabel("Core (0\"–4\") Color (FUV − r) [AB mag]", fontsize=9.5)
    ax7a.set_ylabel("Outskirt (4\"–16\") Color (FUV − r) [AB mag]", fontsize=9.5)
    ax7a.set_title(f"A. Core vs. Outskirt Color Across All {n_gal} Unseen Galaxies\n(Arrows: Raw 4.2\" GALEX → KINETIC Deconvolved)", fontsize=10, fontweight="bold")
    ax7a.grid(alpha=0.25)
    ax7a.legend(fontsize=8.2, loc="upper left", bbox_to_anchor=(0.0, 0.87))

    # Panel B: Paired Per-Galaxy Radial Color Gradient Shift (sorted by KINETIC gradient)
    order = np.argsort(kin_g)
    y_pos = np.arange(n_gal)
    ax7b.axvline(0.0, color="black", linestyle="--", linewidth=1.1)
    ax7b.axvspan(0.0, max(3.2, float(np.max(kin_g)) + 0.3), color="#1f77b4", alpha=0.06)
    ax7b.axvspan(min(-2.2, float(np.min(raw_g)) - 0.3), 0.0, color="#d62728", alpha=0.05)

    for rank, gidx in enumerate(order):
        ax7b.plot([raw_g[gidx], kin_g[gidx]], [rank, rank], color="gray", alpha=0.6, linewidth=1.2)
    ax7b.scatter(raw_g[order], y_pos, s=36, facecolors="none", edgecolors="#1f77b4", linewidths=1.5, label=f"Raw GALEX (med {np.median(raw_g):+.2f})", zorder=3)
    ax7b.scatter(kin_g[order], y_pos, s=38, color="#d62728", marker="s", label=f"KINETIC (med {np.median(kin_g):+.2f})", zorder=4)
    ax7b.set_yticks(y_pos, [f"Gal #{int(diag_df.iloc[idx]['test_galaxy_idx'])}" for idx in order], fontsize=7.8)
    ax7b.set_xlabel("Radial Color Gradient Δ(FUV − r) = Outskirt − Core [mag]", fontsize=9.5)
    ax7b.set_title(
        f"B. PSF-Induced Gradient Bias Corrected Across {n_gal} Galaxies\n"
        f"(Central Starbursts Δ>0: Raw {int(np.sum(raw_g > 0))}/{n_gal} → KINETIC {int(np.sum(kin_g > 0))}/{n_gal})",
        fontsize=10,
        fontweight="bold",
    )
    ax7b.grid(axis="x", alpha=0.25)
    ax7b.legend(fontsize=8.2, loc="lower right")

    pop_fig = fig_dir / "07_population_color_gradient_summary.png"
    fig7.savefig(pop_fig, dpi=300)
    plt.close(fig7)
    saved_paths.append(pop_fig)

    for p in saved_paths:
        print(f"[KINETIC Viz] Saved -> {p}")
    return saved_paths
