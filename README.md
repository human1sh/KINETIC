# UV-OptoFuse (KINETIC)
### Physics-Informed Multi-Modal Super-Resolution & PSF Deconvolution for Astronomical Imaging

> **Kernel-Informed Cross-Band Image Enhancement & Radiometric Transfer**  
> Author: [@human1sh](https://github.com/human1sh) · IISER Pune BS-MS · Former Researcher: IUCAA, IIA Bengaluru, IIT Indore

---

## Motivation

GALEX FUV (~4.2″ FWHM PSF, 1.5″/pixel) and SDSS optical (~1.3″ FWHM PSF, 0.396″/pixel) represent a physically mismatched multi-band telescope pair with a **~3× spatial resolution gap**. Standard reprojection preserves flux but cannot recover the information destroyed by the coarser PSF.

This project uses **high-resolution SDSS r-band structural information as spatial guidance** to super-resolve and deconvolve low-resolution GALEX FUV galaxy cutouts — while strictly conserving integrated photometric flux via an explicit forward-model PSF physics loss.

**Direct EO analogy:** Recovering ground-resolved detail beyond physical aperture limits without radiometric distortion (e.g., fusing Sentinel-2 10 m bands with MODIS spectral bands).

---

## Pipeline Architecture

```
GALEX FUV (1.5"/px)   SDSS r-band (0.396"/px)
       │                       │
  [sky subtract]          [sky subtract]
  [reproject →]          [reproject →]
       │                       │
  fuv_hr_init            sdr_hr
  [B,1,100,100]         [B,1,100,100]
       │                       │
       └──────── KineticNet ───┘
                     │
              [SPADE modulation]
              [Residual U-Net]
                     │
            fuv_hr_pred [B,1,100,100]
                     │
            ┌────────┴────────┐
     [PSF ⊛ 4.2"]     [flux audit]
     [↓4× area pool]         │
     fuv_lr_reproj    < 2% error?
            │
     ℒ_phys = ‖ fuv_lr_reproj − fuv_lr_obs ‖₁ (spatially weighted)
            + λ_flux · |Σ reproj − Σ obs| / |Σ obs|
            + λ_tv  · edge-guided TV
            + λ_leak· gradient leakage penalty
```

---

## Model: KineticNet

**Dual-Branch Physics-Guided U-Net** with SPADE-style spatial modulation:

| Branch | Input | Purpose |
|--------|-------|---------|
| UV encoder | `fuv_hr_init` (reprojected FUV, HR grid) | Extract UV morphology features |
| Guide encoder | `[sdr_norm, ∂x, ∂y]` (Sobel stack) | Extract structural spatial edges |
| Modulator | `OpticalSpatialModulator` (bounded γ, β) | Inject structural cues without flux leakage |
| Decoder | Transposed conv + skip | Reconstruct deconvolved HR UV map |

Output `fuv_hr_pred` is a **residual correction** on top of the bilinear FUV estimate, rescaled back to physical CPS flux units.

**Parameters:** ~1.1 M (base_ch=32) — runs on CPU or 4 GB+ VRAM.

---

## Physics-Consistency Loss

$$\mathcal{L} = \underbrace{\left\| w \cdot \frac{(H_{\text{FUV}} \ast \hat{I}_{\text{FUV}})_{\downarrow} - I_{\text{FUV}}^{\text{obs}}}{\max I_{\text{FUV}}^{\text{obs}}} \right\|_1}_{\text{PSF forward model}} + \lambda_{\text{flux}} \underbrace{\frac{|\Sigma_{\text{reproj}} - \Sigma_{\text{obs}}|}{|\Sigma_{\text{obs}}|}}_{\text{flux conservation}} + \lambda_{\text{tv}} \underbrace{\mathcal{L}_{\text{TV}}^{\text{edge-guided}}}_{\text{smoothness}} + \lambda_{\text{leak}} \underbrace{\mathcal{L}_{\text{leak}}}_{\text{anti-leakage}}$$

where $w = 1 + (w_{\text{out}} - 1)(1 - I_{\text{rel}})$ upweights faint outskirt pixels, and $(H_{\ast})_\downarrow$ is convolution with the **Moffat PSF kernel** followed by **flux-conserving average pooling × s²**.

> **Key correctness constraint:** The flux conservation term compares the *forward-model reprojected output* against the *observed LR image* — both on the same 25×25 LR pixel grid — ensuring no spurious pixel-area factor corrupts the loss.

---

## Data

**48 paired GALEX FUV + SDSS r-band galaxy cutouts** (archival), stored as:
```
data/
├── FUV/   IMG-FUV-{RA},{DEC},{z},{log_M},{param}.fits   (48 files)
└── SDR/   IMG-SDR-{RA},{DEC},{z},{log_M},{param}.fits   (48 files)
```

Filename encodes: RA (deg), Dec (deg), redshift z, log stellar mass log M★, structural parameter.

Reprojected onto a common 100×100 px @ 0.396″/px TAN WCS grid (39.6″ FOV).  
LR coarse grid: 25×25 px @ 1.584″/px (matches GALEX native ~1.5″/px).

---

## Quick Start

```bash
# 0. Install dependencies
pip install -r requirements.txt

# Run the full 7-stage pipeline end-to-end (default)
python main.py

# Or run individual stages:
# 1. Inspect & pair FITS files → generates data/processed/paired_manifest.csv
python main.py inspect

# 2. WCS align, sky subtract, reproject → generates data/processed/tensors/*.npz
python main.py preprocess

# 3. Verify dataset shapes and splits
python main.py verify-dataset

# 4. Train KineticNet (80 epochs, ~30 min on CPU for 48 galaxies)
python main.py train

# 5. Run held-out photometry benchmark on saved checkpoint
python main.py eval --ckpt outputs/checkpoints/kinetic_best.pt

# 6. Export to ONNX + CPU latency benchmark
python main.py export --ckpt outputs/checkpoints/kinetic_best.pt

# 7. Generate restoration panels & radial surface-brightness profiles
python main.py visualize --ckpt outputs/checkpoints/kinetic_best.pt
```

---

## Validation Tracks

| Track | Ground Truth | Metric |
|-------|-------------|--------|
| **Real GALEX+SDSS** | Forward-model consistency | Flux error < 2%, LR PSNR/SSIM |
| **Synthetic PSF-degraded SDSS** | Original HR SDSS r-band | Pixel-level PSNR / SSIM |
| **Aperture photometry** | Integrated flux conservation | `global_flux_err_pct` |
| **Morphology** | Half-light radius R_e sharpening | `re_sharpening_pct` |

---

## Repository Structure

```
UV-OptoFuse/
├── configs/
│   └── default.yaml          Physics, training, and path configuration
├── data/
│   ├── FUV/                  Raw GALEX FUV FITS cutouts
│   ├── SDR/                  Raw SDSS r-band FITS cutouts
│   └── processed/            WCS-aligned NPZ tensors + manifest CSV
├── notebooks/
│   └── 01_inspect_fits.ipynb FITS header inspection & galaxy visualization
├── outputs/
│   ├── checkpoints/          Best model checkpoint (.pt)
│   ├── onnx/                 Exported ONNX model
│   └── test_photometry_metrics.csv  Per-galaxy validation results
├── src/
│   ├── dataset.py            KineticMultiModalDataset + stratified splits
│   ├── export_onnx.py        ONNX export + CPU latency benchmark
│   ├── fits_inspector.py     FITS pairing, header audit, manifest generation
│   ├── loss.py               KineticPhysicsLoss (PSF + flux + TV + leakage)
│   ├── model.py              KineticNet dual-branch U-Net + SPADE modulator
│   ├── photometry.py         Aperture flux, R_e, PSNR/SSIM evaluation
│   └── visualize.py          Restoration panels & radial surface-brightness profiles
│   ├── psf_physics.py        Differentiable Gaussian/Moffat PSF forward operator
│   └── wcs_aligner.py        Sky subtraction, WCS reprojection, flux rescaling
├── main.py                   CLI entry point (inspect → preprocess → train → eval → export)
├── requirements.txt
└── README.md
```

---

## Configuration

Key physics parameters (`configs/default.yaml`):

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `target_pixel_scale_arcsec` | 0.396 | Native SDSS r-band pixel scale |
| `galex_fuv_fwhm_arcsec` | 4.2 | GALEX FUV nominal PSF FWHM |
| `psf_kernel_size_px` | 31 | 31 × 0.396″ = 12.3″ ≫ 2.9× FWHM |
| `downsample_factor` | 4 | 0.396 → 1.584″/px ≈ GALEX native grid |
| `cutout_size_px` | 100 | 39.6″ FOV, divisible by 4 |
| `lambda_flux` | 0.25 | Aperture flux conservation weight |
| `lambda_grad_leak` | 0.02 | Anti-leakage penalty weight |

---

## Domain Transferability

| Astronomical domain | Earth Observation analogy |
|---------------------|--------------------------|
| GALEX FUV (4.2″ PSF) | MODIS 500 m band |
| SDSS r-band (1.3″ PSF) | Sentinel-2 10 m band |
| PSF forward model loss | Radiometric consistency constraint |
| Flux conservation | Reflectance preservation in pan-sharpening |
| R_e sharpening metric | Ground-resolved distance recovery |

---

## Citation / Acknowledgment

If you use this codebase, please acknowledge:
- **GALEX** data: Martin et al. (2005), *ApJL*, 619, L1
- **SDSS** data: York et al. (2000), *AJ*, 120, 1579
- **reproject**: Robitaille et al., Astropy Collaboration

---

*Built as a physics-informed CV/SciML portfolio project targeting EO and space instrumentation R&D roles.*
