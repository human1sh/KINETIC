import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

FILENAME_PATTERN = re.compile(r"^IMG-(?P<band>[A-Z0-9]+)-(?P<obj_key>.+)\.fits$", re.IGNORECASE)

def parse_filename(filepath: Path) -> Optional[Dict[str, str]]:
    match = FILENAME_PATTERN.match(filepath.name)
    if not match:
        return None
    obj_key = match.group("obj_key")
    tokens = obj_key.split(",")
    return {"band": match.group("band").upper(),
            "obj_key": obj_key,
            "ra_str": tokens[0] if len(tokens) > 0 else "nan",
            "dec_str": tokens[1] if len(tokens) > 1 else "nan",
            "z_str": tokens[2] if len(tokens) > 2 else "nan",
            "log_mass_str": tokens[3] if len(tokens) > 3 else "nan",
            "param5_str": tokens[4] if len(tokens) > 4 else "nan",
            "path": str(filepath.resolve())}

def extract_header_metadata(fits_path: str) -> Dict:
    with fits.open(fits_path, memmap=False) as hdul:
        hdu = hdul[0] if hdul[0].data is not None else hdul[1]
        hdr = hdu.header
        data = np.squeeze(np.asarray(hdu.data, dtype=np.float64))
        wcs = WCS(hdr, naxis=2)
        scales_deg = proj_plane_pixel_scales(wcs)
        scale_arcsec = float(np.mean(scales_deg) * 3600.0)
        finite_mask = np.isfinite(data)
        nan_frac = float(1.0 - np.mean(finite_mask))
        valid_data = data[finite_mask] if np.any(finite_mask) else np.array([0.0])
        return {"naxis1": int(data.shape[-1]),
                "naxis2": int(data.shape[-2]),
                "pixel_scale_arcsec": round(scale_arcsec, 5),
                "bunit": str(hdr.get("BUNIT", "UNKNOWN")).strip(),
                "exptime": float(hdr.get("EXPTIME", np.nan)),
                "magzp": float(hdr.get("MAGZP", np.nan)),
                "nmgy": float(hdr.get("NMGY", np.nan)),
                "nan_frac": round(nan_frac, 4),
                "min_val": float(np.min(valid_data)),
                "median_val": float(np.median(valid_data)),
                "max_val": float(np.max(valid_data)),
                "total_sum": float(np.sum(valid_data))}

def inspect_and_pair_dataset(fuv_dir: str,
                            sdr_dir: str,
                            nuv_dir: Optional[str] = None,
                            output_csv: Optional[str] = None,
                        ) -> pd.DataFrame:
    fuv_files = {
        parsed["obj_key"]: parsed
        for p in sorted(Path(fuv_dir).glob("IMG-*.fits"))
        if (parsed := parse_filename(p)) is not None
    }
    sdr_files = {
        parsed["obj_key"]: parsed
        for p in sorted(Path(sdr_dir).glob("IMG-*.fits"))
        if (parsed := parse_filename(p)) is not None
    }
    nuv_files = {}
    if nuv_dir and Path(nuv_dir).exists():
        nuv_files = {
            parsed["obj_key"]: parsed
            for p in sorted(Path(nuv_dir).glob("IMG-*.fits"))
            if (parsed := parse_filename(p)) is not None
        }

    shared_keys = sorted(set(fuv_files.keys()) & set(sdr_files.keys()))
    only_fuv = sorted(set(fuv_files.keys()) - set(sdr_files.keys()))
    only_sdr = sorted(set(sdr_files.keys()) - set(fuv_files.keys()))

    print(f"[KINETIC Inspector] FUV files found : {len(fuv_files)}")
    print(f"[KINETIC Inspector] SDR files found : {len(sdr_files)}")
    print(f"[KINETIC Inspector] Paired FUV+SDR  : {len(shared_keys)}")
    if only_fuv:
        print(f"[WARNING] Unpaired FUV keys ({len(only_fuv)}): {only_fuv[:3]}")
    if only_sdr:
        print(f"[WARNING] Unpaired SDR keys ({len(only_sdr)}): {only_sdr[:3]}")

    records: List[Dict] = []
    for idx, key in enumerate(shared_keys):
        fuv_meta = extract_header_metadata(fuv_files[key]["path"])
        sdr_meta = extract_header_metadata(sdr_files[key]["path"])

        records.append({
            "galaxy_idx": idx,
            "obj_key": key,
            "ra": float(fuv_files[key]["ra_str"]),
            "dec": float(fuv_files[key]["dec_str"]),
            "redshift": float(fuv_files[key]["z_str"]),
            "log_mass": float(fuv_files[key]["log_mass_str"]),
            "param_5": float(fuv_files[key]["param5_str"]),
            "fuv_path": fuv_files[key]["path"],
            "sdr_path": sdr_files[key]["path"],
            "nuv_path": nuv_files[key]["path"] if key in nuv_files else "",
            "fuv_shape": f"{fuv_meta['naxis2']}x{fuv_meta['naxis1']}",
            "sdr_shape": f"{sdr_meta['naxis2']}x{sdr_meta['naxis1']}",
            "fuv_scale_arcsec": fuv_meta["pixel_scale_arcsec"],
            "sdr_scale_arcsec": sdr_meta["pixel_scale_arcsec"],
            "fuv_bunit": fuv_meta["bunit"],
            "sdr_bunit": sdr_meta["bunit"],
            "fuv_exptime": fuv_meta["exptime"],
            "fuv_nan_frac": fuv_meta["nan_frac"],
            "sdr_nan_frac": sdr_meta["nan_frac"],
            "fuv_total_sum": fuv_meta["total_sum"],
            "sdr_total_sum": sdr_meta["total_sum"],
        })

    df = pd.DataFrame(records)
    if output_csv:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"[KINETIC Inspector] Saved manifest -> {output_csv}")

    if not df.empty:
        print("\n--- Summary Audit (First 3 Galaxies) ---")
        cols = [
            "galaxy_idx",
            "ra",
            "dec",
            "redshift",
            "log_mass",
            "fuv_shape",
            "sdr_shape",
            "fuv_scale_arcsec",
            "sdr_scale_arcsec",
            "fuv_bunit",
            "sdr_bunit",
        ]
        print(df[cols].head(3).to_string(index=False))

    return df
