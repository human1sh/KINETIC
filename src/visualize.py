from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.dataset import create_galaxy_splits, KineticMultiModalDataset
from src.psf_physics import DifferentiablePSFForwardOperator
from src.model import KineticNet
from src.photometry import compute_radial_masks, evaluate_galaxy_photometry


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

    n_gal = len(test_ds)
    records = []

    with torch.no_grad():
        for i in range(n_gal):
            sample = test_ds[i]
            fuv_init = sample["fuv_hr_init"].unsqueeze(0).to(device)
            fuv_lr = sample["fuv_lr_obs"].unsqueeze(0).to(device)
            sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).to(device)
            sdr_raw = sample["sdr_hr_raw"].unsqueeze(0).to(device)

            pred_hr = model(fuv_init, sdr_norm)
            lr_fwd = forward_op(pred_hr)

            fuv_init_np = fuv_init[0, 0].cpu().numpy()
            pred_hr_np = pred_hr[0, 0].cpu().numpy()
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
                "fuv_init": fuv_init_np,
                "pred_hr": pred_hr_np,
                "fuv_lr": fuv_lr_np,
                "lr_fwd": lr_fwd_np,
                "sdr": sdr_np,
                "metrics": metrics,
            })

    # -------------------------------------------------------------------------
    # Figure 1: Multi-Panel Visual Restoration & Forward-Model Residual Audit
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(n_gal, 4, figsize=(14, 3.2 * n_gal), constrained_layout=True)
    if n_gal == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "SDSS r-band Guide (0.396\"/px)",
        "GALEX FUV Input (4.2\" PSF)",
        "KINETIC Restored FUV (HR)",
        "Forward PSF Residual (LR Grid)",
    ]

    for row_idx, rec in enumerate(records):
        h, w = rec["pred_hr"].shape
        half_fov = (h * px_scale) / 2.0
        extent = [-half_fov, half_fov, -half_fov, half_fov]
        m = rec["metrics"]

        # Shared display normalization between input FUV and KINETIC output
        pos_init = np.maximum(rec["fuv_init"], 0.0)
        vmin = float(np.percentile(pos_init, 5.0))
        vmax = max(float(np.percentile(pos_init, 99.5)), vmin + 1e-8)

        def stretch_shared(arr: np.ndarray) -> np.ndarray:
            s = np.clip((np.maximum(arr, 0.0) - vmin) / (vmax - vmin), 0.0, 1.0)
            return np.arcsinh(10.0 * s) / np.arcsinh(10.0)

        axes[row_idx, 0].imshow(_arcsinh_display(rec["sdr"]), origin="lower", extent=extent, cmap="gray_r")
        axes[row_idx, 1].imshow(stretch_shared(rec["fuv_init"]), origin="lower", extent=extent, cmap="magma")
        axes[row_idx, 2].imshow(stretch_shared(rec["pred_hr"]), origin="lower", extent=extent, cmap="magma")

        resid = rec["lr_fwd"] - rec["fuv_lr"]
        rmax = max(float(np.percentile(np.abs(rec["fuv_lr"]), 99.0)) * 0.25, 1e-7)
        im_res = axes[row_idx, 3].imshow(resid, origin="lower", extent=extent, cmap="coolwarm", vmin=-rmax, vmax=rmax)

        axes[row_idx, 0].set_ylabel(f"Test Gal #{rec['idx']}\nΔDec [arcsec]", fontsize=10, fontweight="bold")
        axes[row_idx, 2].text(
            0.04, 0.92,
            f"Flux Err: {m['global_flux_err_pct']:.2f}%\nΔRe: -{m['re_sharpening_pct']:.1f}%",
            transform=axes[row_idx, 2].transAxes,
            color="white",
            fontsize=8.5,
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.65),
        )
        axes[row_idx, 3].text(
            0.04, 0.92,
            f"LR PSNR: {m['forward_lr_psnr_db']:.1f} dB\nLR SSIM: {m['forward_lr_ssim']:.3f}",
            transform=axes[row_idx, 3].transAxes,
            color="black",
            fontsize=8.5,
            va="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8),
        )

        for col_idx in range(4):
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(col_titles[col_idx], fontsize=10.5, fontweight="bold")
            if row_idx == n_gal - 1:
                axes[row_idx, col_idx].set_xlabel("ΔRA [arcsec]", fontsize=9.5)

    panel_path = fig_dir / "test_galaxies_restoration_panel.png"
    fig.savefig(panel_path, dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Azimuthally Averaged Radial Surface-Brightness Profiles
    # -------------------------------------------------------------------------
    n_cols = min(3, n_gal)
    n_rows = int(np.ceil(n_gal / n_cols))
    fig2, axes2 = plt.subplots(n_rows, n_cols, figsize=(4.6 * n_cols, 3.8 * n_rows), constrained_layout=True)
    axes2 = np.atleast_1d(axes2).ravel()

    bin_edges = np.arange(0.0, 18.5, 1.0)
    core_r = cfg["evaluation"]["core_radius_arcsec"]

    for i, rec in enumerate(records):
        ax = axes2[i]
        h, w = rec["pred_hr"].shape
        r_map = compute_radial_masks(h, w, px_scale)

        r_c, prof_init = _azimuthal_profile(np.maximum(rec["fuv_init"], 0.0), r_map, bin_edges)
        _, prof_pred = _azimuthal_profile(np.maximum(rec["pred_hr"], 0.0), r_map, bin_edges)
        _, prof_sdr = _azimuthal_profile(np.maximum(rec["sdr"], 0.0), r_map, bin_edges)

        # Normalize to peak for morphological profile comparison
        p_scale = max(float(np.max(prof_pred)), 1e-12)
        prof_init_n = prof_init / p_scale
        prof_pred_n = prof_pred / p_scale
        if np.max(prof_sdr) > 1e-12:
            prof_sdr_n = prof_sdr / float(np.max(prof_sdr)) * float(np.max(prof_pred_n))
            ax.plot(r_c, prof_sdr_n, linestyle=":", color="gray", linewidth=1.6, label="SDSS r-band (scaled)")

        ax.plot(r_c, prof_init_n, marker="o", markersize=3.5, color="#1f77b4", linewidth=1.8, label="GALEX FUV (4.2\" PSF)")
        ax.plot(r_c, prof_pred_n, marker="s", markersize=3.5, color="#d62728", linewidth=2.0, label="KINETIC Restored")
        ax.axvline(core_r, color="black", linestyle="--", alpha=0.5, linewidth=1.1, label="Core / Outskirt (4\")")

        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-3, top=1.5)
        ax.set_xlim(0, 18)
        ax.set_title(f"Test Galaxy #{rec['idx']} (ΔRe: -{rec['metrics']['re_sharpening_pct']:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Galactocentric Radius [arcsec]", fontsize=9.5)
        if i % n_cols == 0:
            ax.set_ylabel("Normalized Surface Brightness", fontsize=9.5)
        ax.grid(True, which="both", alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8, loc="upper right")

    for j in range(n_gal, len(axes2)):
        axes2[j].axis("off")

    prof_path = fig_dir / "radial_surface_brightness_profiles.png"
    fig2.savefig(prof_path, dpi=300)
    plt.close(fig2)

    print(f"[KINETIC Viz] Saved 4-panel restoration figure -> {panel_path}")
    print(f"[KINETIC Viz] Saved radial profile figure    -> {prof_path}")
    return [panel_path, prof_path]