from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from reproject import reproject_exact, reproject_interp


def subtract_border_sky(
    image: np.ndarray,
    border_width: int = 8,
    sigma: float = 3.0,
    photon_counting: bool = False,
) -> Tuple[np.ndarray, float, float]:
    """Estimate and subtract local sky background from outer cutout border.

    For photon-counting UV detectors (GALEX FUV/NUV), empty sky pixels legitimately
    record 0 photons in short exposures (100–350 s). Filtering out zero pixels biases
    the sky estimate to ~1 photon/pixel (10×–36× too high) and drives sky-subtracted
    frames deeply negative. When `photon_counting=True`, we therefore keep all finite
    border pixels (including zeros) and use the sigma-clipped mean (the unbiased
    estimator of the Poisson background rate).
    """
    raw = np.asarray(image, dtype=np.float64)
    finite_mask = np.isfinite(raw)
    clean = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = clean.shape
    bw = max(2, min(border_width, h // 6, w // 6))

    border_mask = np.ones((h, w), dtype=bool)
    border_mask[bw : h - bw, bw : w - bw] = False
    valid_border = clean[border_mask & finite_mask]
    if valid_border.size < 10:
        valid_border = clean[border_mask]

    mean_sky, median_sky, std_sky = sigma_clipped_stats(valid_border, sigma=sigma, maxiters=5)
    sky_est = float(mean_sky) if photon_counting else float(median_sky)
    return clean - sky_est, sky_est, float(std_sky)


def build_common_target_wcs(ra_deg: float, dec_deg: float, size_px: int = 128, pixel_scale_arcsec: float = 0.396) -> WCS:
    """Create a tangent-plane (TAN) North-up East-left WCS centered on target (RA, DEC)."""
    w = WCS(naxis=2)
    w.wcs.crpix = [(size_px + 1) / 2.0, (size_px + 1) / 2.0]
    w.wcs.crval = [ra_deg, dec_deg]
    cdelt = pixel_scale_arcsec / 3600.0
    w.wcs.cdelt = [-cdelt, cdelt]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cunit = ["deg", "deg"]
    return w


def load_2d_fits(fits_path: str) -> Tuple[np.ndarray, WCS]:
    with fits.open(fits_path, memmap=False) as hdul:
        hdu = hdul[0] if hdul[0].data is not None else hdul[1]
        data = np.squeeze(np.asarray(hdu.data, dtype=np.float64))
        wcs = WCS(hdu.header, naxis=2)
    return data, wcs


def _flux_conserving_rescale(
    image: np.ndarray,
    footprint: np.ndarray,
    native_flux: float,
) -> np.ndarray:
    """Rescale a reprojected image so its in-footprint flux matches the native-grid total.

    FIX (BUG-2): The original code summed ALL pixels including out-of-footprint zeros,
    causing the flux ratio to be corrupted whenever the target WCS extended beyond the
    native sensor coverage. We now restrict the aligned sum to the valid footprint mask
    (footprint > 0.5) before computing the rescale factor.
    """
    valid_mask = footprint > 0.5
    if not valid_mask.any():
        return image  # No valid footprint; skip rescaling rather than divide-by-zero

    aligned_flux = float(np.sum(image[valid_mask]))
    if abs(aligned_flux) < 1e-12 or abs(native_flux) < 1e-12:
        return image

    return image * (native_flux / aligned_flux)


def align_and_preprocess_all(
    manifest_csv: str,
    processed_dir: str,
    cutout_size_px: int = 128,
    pixel_scale_arcsec: float = 0.396,
    method: str = "interp",
    sky_sigma: float = 3.0,
) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    out_dir = Path(processed_dir)
    tensors_dir = out_dir / "tensors"
    tensors_dir.mkdir(parents=True, exist_ok=True)

    reproj_fn = reproject_exact if method == "exact" else reproject_interp
    updated_rows = []

    for _, row in df.iterrows():
        ra, dec = float(row["ra"]), float(row["dec"])

        fuv_raw, fuv_wcs = load_2d_fits(row["fuv_path"])
        sdr_raw, sdr_wcs = load_2d_fits(row["sdr_path"])

        fuv_sub, fuv_sky, fuv_std = subtract_border_sky(
            fuv_raw, border_width=6, sigma=sky_sigma, photon_counting=True
        )
        sdr_sub, sdr_sky, sdr_std = subtract_border_sky(
            sdr_raw, border_width=16, sigma=sky_sigma, photon_counting=False
        )

        # Native-grid flux (computed before any reprojection distortion)
        native_fuv_flux = float(np.nansum(fuv_sub))

        target_wcs = build_common_target_wcs(ra, dec, size_px=cutout_size_px, pixel_scale_arcsec=pixel_scale_arcsec)
        target_shape = (cutout_size_px, cutout_size_px)

        # Reproject SDSS r-band onto standardized 0.396"/px grid
        sdr_aligned, sdr_fp = reproj_fn((sdr_sub, sdr_wcs), target_wcs, shape_out=target_shape)
        sdr_aligned = np.nan_to_num(sdr_aligned, nan=0.0)

        # Reproject GALEX FUV onto same 0.396"/px grid
        fuv_aligned, fuv_fp = reproj_fn((fuv_sub, fuv_wcs), target_wcs, shape_out=target_shape)
        fuv_aligned = np.nan_to_num(fuv_aligned, nan=0.0)

        # Flux-conserving rescale — mask to valid footprint before computing ratio
        fuv_aligned = _flux_conserving_rescale(fuv_aligned, fuv_fp, native_fuv_flux)

        # Centered native-resolution coarse FUV grid (cutout//4 px at 4× pixel scale)
        coarse_size = cutout_size_px // 4
        coarse_wcs = build_common_target_wcs(ra, dec, size_px=coarse_size, pixel_scale_arcsec=pixel_scale_arcsec * 4.0)
        fuv_coarse, coarse_fp = reproj_fn((fuv_sub, fuv_wcs), coarse_wcs, shape_out=(coarse_size, coarse_size))
        fuv_coarse = np.nan_to_num(fuv_coarse, nan=0.0)

        # Flux-conserving rescale for the coarse grid too
        fuv_coarse = _flux_conserving_rescale(fuv_coarse, coarse_fp, native_fuv_flux)

        # Optional high-SNR GALEX NUV (5.3" PSF) UV-support guide on the same 0.396"/px HR grid
        nuv_path = row.get("nuv_path", None)
        if isinstance(nuv_path, str) and Path(nuv_path).exists():
            nuv_raw, nuv_wcs = load_2d_fits(nuv_path)
            nuv_sub, nuv_sky, nuv_std = subtract_border_sky(
                nuv_raw, border_width=6, sigma=sky_sigma, photon_counting=True
            )
            native_nuv_flux = float(np.nansum(nuv_sub))
            nuv_aligned, nuv_fp = reproj_fn((nuv_sub, nuv_wcs), target_wcs, shape_out=target_shape)
            nuv_aligned = np.nan_to_num(nuv_aligned, nan=0.0)
            nuv_aligned = _flux_conserving_rescale(nuv_aligned, nuv_fp, native_nuv_flux)
        else:
            nuv_aligned = np.zeros(target_shape, dtype=np.float64)
            nuv_sky, nuv_std = 0.0, 0.0

        npz_path = tensors_dir / f"gal_{int(row['galaxy_idx']):03d}.npz"
        np.savez_compressed(
            npz_path,
            fuv_hr_init=fuv_aligned.astype(np.float32),
            fuv_lr_obs=fuv_coarse.astype(np.float32),
            nuv_hr_init=nuv_aligned.astype(np.float32),
            sdr_hr=sdr_aligned.astype(np.float32),
            fuv_footprint=fuv_fp.astype(np.float32),
            sdr_footprint=sdr_fp.astype(np.float32),
            fuv_sky=np.float32(fuv_sky),
            fuv_noise_std=np.float32(fuv_std),
            nuv_sky=np.float32(nuv_sky),
            nuv_noise_std=np.float32(nuv_std),
            sdr_sky=np.float32(sdr_sky),
            sdr_noise_std=np.float32(sdr_std),
            ra=np.float64(ra),
            dec=np.float64(dec),
        )

        row_dict = row.to_dict()
        row_dict["npz_path"] = str(npz_path.resolve())
        row_dict["fuv_noise_std"] = round(fuv_std, 6)
        row_dict["sdr_noise_std"] = round(sdr_std, 6)
        updated_rows.append(row_dict)

    out_df = pd.DataFrame(updated_rows)
    out_df.to_csv(manifest_csv, index=False)
    print(f"[KINETIC Aligner] Processed {len(out_df)} paired galaxies -> {tensors_dir}")
    return out_df
