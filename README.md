# KINETIC
### Physics-Unrolled Cross-Sensor Super-Resolution & Radiometric PSF Deconvolution

> **Kernel-Informed Cross-Band Image Enhancement & Radiometric Transfer**  
> *"In astronomical imaging — and Earth Observation — a model that sharpens an image but alters the flux has broken the measurement."*  
> Author: [@human1sh](https://github.com/human1sh) · IISER Pune BS-MS · DST-SERB Project Associate – I (IIA Bengaluru)

---

## Executive Summary

During my DST-SERB research on GALEX UV + SDSS optical merger galaxies at IIA Bengaluru, studying **radial variations in star formation** hit a hard instrumental ceiling: native **GALEX Far-UV** (`~4.2″` FWHM PSF, `1.5″/px`) spans only `~27×27` pixels across a `40″` galaxy cutout, physically capping concentric photometry to **~9–10 coarse radial apertures** heavily blended by PSF wings — whereas **SDSS r-band** (`~1.3″` FWHM, `0.396″/px`) resolves the same galaxy's core, disk, and tidal structure across `100×100` pixels.

**KINETIC** bridges this **~3.2× spatial resolution gap** by using high-resolution `1.3″` SDSS optical morphology as structural guidance to deconvolve and super-resolve `4.2″` GALEX FUV galaxies onto the `4×` finer SDSS grid — while strictly conserving both **global** and **outer-disk (`4″–16″`)** radiometric flux.

### Headline Held-Out Test Results (`24` Unseen Galaxies from `193`-Galaxy Mass-Stratified Catalog)

| Method | Real Global Flux Err (↓) | Real Outskirt `4″–16″` FE (↓) | Real $\Delta R_e$ Sharpening | Real Fwd LR PSNR (↑) | Wald GT PSNR / SSIM | Wald $R_e$ Err (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bicubic Upsampling** | `0.145%` | `22.879%` | `-1.76%` | `23.56 dB` | `30.28 dB` / `0.9069` | `59.86%` |
| **Richardson–Lucy (`15 iter`)** | `0.275%` | `6.332%` | `+22.52%` | `25.63 dB` | **`35.56 dB`** / **`0.9490`** | `5.57%` |
| **KINETIC (No-Guide Ablation)** | `0.399%` | `4.098%` | `+28.95%` | `25.63 dB` | `35.55 dB` / `0.9316` | `4.13%` |
| **KINETIC (SDSS-Guided)** | **`0.392%`** *(all 24/24 `<1.4%`)* | **`3.770%`** *(1.7× vs RL, 6.1× vs Bicubic)* | **`+28.56%`** *(24/24 positive)* | **`25.65 dB`** *(best)* | `35.45 dB` / `0.9315` | **`3.82%`** *(best)* |

- **ONNX Runtime CPU Edge Deployment (`100×100` galaxy, audited on all `24` test galaxies):**
  - **ORT FP32 (`5.00 MB`):** **`60.99 ms` (`16.4 FPS`)**, `0.0000%` flux drift, `1.16e-07` max abs diff vs. PyTorch (**ACCEPTED**).
  - **ORT INT8 (`1.53 MB`, `3.27×` smaller):** `116.65 ms` (`8.6 FPS`), `0.0002%` flux drift, `+0.01 dB` PSNR drift (**ACCEPTED**).
- **Reports:** Read the plain-language summary in [REPORT_SIMPLE.md](outputs/reports/REPORT_SIMPLE.md) and the full methodological ablation & failure-mode audit in [REPORT_TECHNICAL.md](outputs/reports/REPORT_TECHNICAL.md).
- **Learning Guides (`120` pages total, LaTeX + compiled PDFs):**
  - [KINETIC Feynman-Style Guide (64 pages, PDF)](docs/feynman_guide/KINETIC_Feynman_Guide.pdf) — Zero-jargon intuitive guide from photons to ONNX edge deployment, with hand-worked toy examples, EO twins, and `30` worked exercises.
  - [KINETIC First-Principles Guide (56 pages, PDF)](docs/first_principles_guide/KINETIC_First_Principles_Guide.pdf) — Graduate-level derivations, formal proofs, full code walkthrough, and a `20`-question TRDDC/Pixxel/GalaxEye interview bank.

![KINETIC 4-Panel Restoration](outputs/figures/02_test_galaxies_restoration_panel.png)

---

## Architecture: 3-Stage Physics-Unrolled `KineticNet`

```
GALEX FUV (1.5"/px, 4.2" PSF)          SDSS r-band (0.396"/px, 1.3" PSF)
             │                                         │
 [Poisson mean sky-sub + TAN WCS]           [CCD median sky-sub + TAN WCS]
             │                                         │
       fuv_hr_init [1,100,100]               sdr_hr_norm [1,100,100]
             │                                         │
   Stage 1: 12-Step Unrolled Richardson–Lucy           │
            (exact 31×31 Moffat PSF kernel)            │
             │                                         │
   Stage 2: Invertible Luptitude (asinh/sinh) ◄── [SPADE Sobel Modulator]
            Dual-Branch Residual U-Net (±0.45)
             │
   Stage 3: Differentiable Radiometric Flux-Conservation Layer
             │
       fuv_hr_pred [1,100,100] (linear physical CPS flux)
             │
   ┌─────────┴──────────┐
[Moffat PSF ⊛ + ↓4×]  [Photometry Audit]
 fuv_lr_reproj [25×25]  Global & 4″–16″ Outskirt FE + ∂x,∂y Structure Loss
```

---

## Quick Start

```bash
# 0. Install dependencies
pip install -r requirements.txt

# 1. Run full end-to-end pipeline (inspect → preprocess → train → eval → export → visualize)
python main.py

# Or run individual stages:
python main.py preprocess
python main.py train
python main.py eval --ckpt outputs/checkpoints/kinetic_best.pt
python main.py export --ckpt outputs/checkpoints/kinetic_best.pt
python main.py visualize --ckpt outputs/checkpoints/kinetic_best.pt

# Run physics, flux-conservation, Poisson sky, and leak-free split unit tests
pytest -v
```

---

## Repository Structure

```
6_KINETIC/
├── .github/workflows/ci.yml          # GitHub Actions CI (pytest on Python 3.11)
├── configs/default.yaml              # Physics, model, and training configuration
├── data/                             # 193 paired GALEX FUV / NUV + SDSS r-band FITS & NPZ tensors
├── docs/
│   ├── feynman_guide/                # 64-page Feynman-Style Guide (.tex + compiled .pdf)
│   └── first_principles_guide/       # 56-page First-Principles Mathematical Guide (.tex + compiled .pdf)
├── src/
│   ├── fits_inspector.py             # FITS pairing & header audit
│   ├── wcs_aligner.py                # Poisson-safe sky subtraction, TAN WCS alignment, flux rescaling
│   ├── dataset.py                    # Mass-stratified 145/24/24 splits + D4 flux-preserving augmentation
│   ├── psf_physics.py                # Differentiable Moffat/Gaussian PSF forward operator
│   ├── model.py                      # 3-Stage Physics-Unrolled KineticNet (~1.1M params)
│   ├── loss.py                       # Forward-PSF + ∂x,∂y structure + global & 4″–16″ flux + TV + anti-leak
│   ├── baselines.py                  # Flux-conserving Bicubic, Richardson–Lucy, and Wald-protocol helpers
│   ├── photometry.py                 # Aperture flux, outskirt flux, R_e sharpening, PSNR/SSIM audit
│   ├── train.py                      # Full-galaxy training + real & Wald-protocol baseline evaluation
│   ├── export_onnx.py                # ONNX FP32/INT8 export + CPU benchmark + radiometric drift guardrail
│   └── visualize.py                  # 5 publication-grade diagnostic & benchmark figures
├── tests/test_psf_physics.py         # 5/5 passing physics, flux, Poisson sky & split tests
├── outputs/
│   ├── checkpoints/kinetic_best.pt
│   ├── onnx/                         # kinetic_net.onnx (FP32) & kinetic_net_int8.onnx (INT8)
│   ├── figures/                      # 5 publication-grade PNG figures (300 DPI)
│   └── reports/                      # REPORT_SIMPLE.md, REPORT_TECHNICAL.md, JSON/CSV benchmarks
└── main.py
```

---

## Domain Transferability (Astro → Earth Observation)

| Astronomical Domain | Earth Observation Analogy |
| :--- | :--- |
| GALEX FUV (`4.2″` PSF, `1.5″/px`) | MODIS `500 m` / Landsat thermal / coarse hyperspectral band |
| SDSS r-band (`1.3″` PSF, `0.396″/px`) | Sentinel-2 `10 m` / Cartosat panchromatic guide band |
| Moffat PSF forward consistency | Sensor MTF radiometric consistency constraint |
| Global & `4″–16″` outskirt flux conservation | Reflectance & energy conservation in pan-sharpening |
| $R_e$ sharpening & structural gradient fidelity | Ground-resolved distance (GRD) & edge recovery |
