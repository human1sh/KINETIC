# KINETIC
### Physics-Unrolled Tri-Band Super-Resolution & Radiometric PSF Deconvolution

[![KINETIC CI](https://github.com/human1sh/KINETIC/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/human1sh/KINETIC/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/kinetic/) [![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED.svg)](https://onnxruntime.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

> **Kernel-Informed Cross-Band Image Enhancement & Radiometric Transfer**  
> *"In astronomical imaging — and Earth Observation — a model that sharpens an image but alters the flux has broken the measurement."*  
> Author: [@human1sh](https://github.com/human1sh) · IISER Pune BS-MS · DST-SERB Project Associate – I (IIA Bengaluru)

---

## Research Summary

| | |
|---|---|
| **Question** | Can a physics-unrolled network sharpen coarse GALEX UV images using SDSS optical structure while conserving total flux and giving calibrated uncertainty? |
| **Approach** | 12-step unrolled Richardson–Lucy with SPADE U-Net guidance from SDSS r and GALEX NUV, Poisson-KL loss, flux-conservation constraint, D4-equivariance uncertainty. |
| **Baselines & validation** | Bicubic, Richardson–Lucy (15 iter) and ablations (no guide, SDSS-only); 24 unseen galaxies, mass-stratified 145/24/24 split; Wald-protocol synthetic ground truth. |
| **Headline result** | Global flux error 0.366% (all 24 galaxies < 1.16%); outskirt (4″–16″) flux error 4.87% vs 6.33% for RL; best Wald PSNR (36.17 dB) and half-light-radius error 4.96%. |
| **Limitations** | Global flux error is not the lowest (bicubic 0.145%, RL 0.275%), the claim is flux conserved within ~1% while improving structure. RL is slightly higher on forward-model SSIM (0.638 vs 0.637) and Wald SSIM (0.949 vs 0.935). Only 24 test galaxies, one survey pair. Inference is ~140–160 ms per 100×100 cutout. |
| **Open questions** | Validation on independent surveys (e.g. UVIT), more galaxies, and tests of calibration on resolved science quantities. |
| **Reproduce** | `pip install -r requirements.txt`, then run the end-to-end pipeline as in Quick Start below. |

---

## Executive Summary

During my DST-SERB research on GALEX UV + SDSS optical galaxies at IIA Bengaluru, studying **radial variations in star formation** hit a hard instrumental ceiling: native **GALEX Far-UV** (`~4.2″` FWHM PSF, `1.5″/px`) spans only `~27×27` pixels across a `40″` galaxy cutout, physically capping concentric photometry to **~9–10 coarse radial apertures** blended by PSF wings — whereas **SDSS r-band** (`~1.3″` FWHM, `0.396″/px`) resolves `100×100` pixels.

**KINETIC** is a general-purpose, **morphology-agnostic Tri-Band (`FUV + NUV + SDSS r-band`) upward resolution-matching & PSF deconvolution pipeline** trained across `193` diverse galaxies (post-mergers, spirals, dwarfs, and quenched control galaxies). High-SNR **GALEX NUV (`5.3″` PSF)** identifies genuinely UV-active star-forming regions (preventing optical-only red bulges from overwriting FUV morphology), while **SDSS r-band (`1.3″` PSF)** supplies sharp spatial edges and an exact **Poisson KL + differentiable flux-conservation** formulation preserves both global and outer-disk UV light with **$D_4$ equivariance `±1σ` uncertainty maps**.

### Headline Held-Out Test Results (`24` Unseen Galaxies, Leak-Free `145/24/24` Mass-Stratified Split)

| Method | Real Global FE (↓) | Real Outskirt `4″–16″` FE (↓) | Real $\Delta R_e$ | Real Fwd LR PSNR / SSIM | Wald GT PSNR / SSIM | Wald $R_e$ Err (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bicubic Upsampling** | `0.145%` | `22.879%` | `-1.76%` | `23.56 dB` / `0.5676` | `30.28 dB` / `0.9069` | `59.86%` |
| **Richardson–Lucy (`15 iter`)** | `0.275%` | `6.332%` | `+22.52%` | **`25.63 dB`** / `0.6380` | `35.56 dB` / **`0.9490`** | `5.57%` |
| **KINETIC (No-Guide)** | `0.383%` | **`4.481%`** | `+27.31%` | `25.57 dB` / **`0.6382`** | `35.75 dB` / `0.9361` | `6.41%` |
| **KINETIC (SDSS-Only)** | `0.370%` | `4.917%` | `+30.26%` | `25.51 dB` / `0.6365` | `36.10 dB` / `0.9357` | `8.28%` |
| **KINETIC (SDSS+NUV Tri-Band)** | **`0.366%`** *(all 24/24 `<1.16%`)* | **`4.866%`** *(1.3× vs RL, 4.7× vs Bicubic)* | **`+29.05%`** *(24/24 pos, `3.02×` peak)* | `25.57 dB` / `0.6369` | **`36.17 dB`** / `0.9348` *(best!)* | **`4.96%`** *(best! `1.67×` vs SDSS-Only)* |

- **Exact $D_4$ Equivariance Uncertainty Quantification:** Mean `±1σ` relative pixel uncertainty `5.27%` (`2.47%–7.21%`) across `24` test galaxies, providing calibrated confidence bands on radial surface-brightness profiles.
- **3-Input Tri-Band ONNX Runtime CPU Deployment (`100×100`, audited on all `24` test galaxies):**
  - **ORT FP32 (`5.00 MB`):** `159.1 ms` (`6.3 FPS`), `0.0000%` flux drift, `1.21e-07` max abs diff vs. PyTorch (**ACCEPTED**).
  - **ORT INT8 (`1.53 MB`, `3.27×` smaller):** **`141.8 ms` (`7.1 FPS`)**, `0.0001%` flux drift, `+0.02 dB` PSNR drift (**ACCEPTED**).
- **Reports:** Read the plain-language summary in [REPORT_SIMPLE.md](outputs/reports/REPORT_SIMPLE.md) and the full methodological ablation & failure-mode audit in [REPORT_TECHNICAL.md](outputs/reports/REPORT_TECHNICAL.md).
- **Learning Guides (`173` pages total, v2.0 Tri-Band Release, all `7` chronological figures embedded):**
  - [KINETIC Feynman-Style Guide (105 pages, PDF)](docs/feynman_guide/KINETIC_Feynman_Guide.pdf) — Zero-jargon self-discovery guide from photon counting to Tri-Band ONNX edge deployment, calibrated AB surface brightness / $\Sigma_{\text{SFR}}$, radial `(FUV − r)` population discovery, EO twins, verbatim section-by-section code walkthroughs, and `33` worked exercises.
  - [KINETIC First-Principles Guide (68 pages, PDF)](docs/first_principles_guide/KINETIC_First_Principles_Guide.pdf) — Graduate-level derivations (Bregman Poisson KL, $D_4$ orbit UQ, Kennicutt & Evans $\Sigma_{\text{SFR}}$, flat-color invariance), formal proofs, full code walkthrough, and a `22`-question TRDDC/Pixxel/GalaxEye interview bank.

![KINETIC 4-Panel Restoration](outputs/figures/02_test_galaxies_restoration_panel.png)

---

## Architecture: 3-Stage Physics-Unrolled Tri-Band `KineticNet`

```
GALEX FUV (4.2" PSF)        SDSS r-band (1.3" PSF)      GALEX NUV (5.3" PSF, High-SNR)
         │                            │                            │
 [Poisson mean sky + WCS]    [CCD median sky + WCS]      [Poisson mean sky + WCS]
         │                            │                            │
   fuv_hr_init [1,100,100]   [sdr, ∂x, ∂y] + nuv_norm [4,100,100] ◄┘
         │                            │
Stage 1: 12-Step Unrolled RL          │
         (exact 31×31 Moffat PSF)     │
         │                            │
Stage 2: Invertible Luptitude ◄── [SPADE Cross-Band Modulator]
         Dual-Branch U-Net (±0.45)
         │
Stage 3: Differentiable Radiometric Flux-Conservation Layer (+ D4 Equivariance UQ)
         │
   fuv_hr_pred [1,100,100] (linear physical CPS flux)
         │
   ┌─────┴────────────┐
[Moffat PSF ⊛ + ↓4×] [Photometry Audit]
 fuv_lr_reproj [25×25] L1+L2 + ∂x,∂y + Poisson KL + Global & 4″–16″ Flux Loss
```

---

## Quick Start

```bash
# 0. Install dependencies
pip install -r requirements.txt

# 1. Run full end-to-end pipeline (inspect → preprocess → train → eval → export → visualize)
python main.py

# Or use Makefile targets:
make test          # Run 5/5 physics, flux-conservation, Poisson sky, D4 UQ & split unit tests
make all           # Full end-to-end pipeline
make docs          # Recompile both LaTeX learning guides
```

---

## Repository Structure

```
6_KINETIC/
├── .github/workflows/ci.yml          # GitHub Actions CI (pytest on Python 3.11)
├── configs/default.yaml              # Physics, model, and training configuration
├── data/                             # 193 paired GALEX FUV / NUV + SDSS r-band FITS & NPZ tensors
├── docs/
│   ├── feynman_guide/                # 105-page Feynman-Style Guide v2.0 (.tex + compiled .pdf)
│   └── first_principles_guide/       # 68-page First-Principles Mathematical Guide v2.0 (.tex + compiled .pdf)
├── src/
│   ├── fits_inspector.py             # FITS pairing & header audit
│   ├── wcs_aligner.py                # Poisson-safe FUV/NUV sky sub, TAN WCS alignment, flux rescaling
│   ├── dataset.py                    # Mass-stratified 145/24/24 splits + D4 flux-preserving augmentation
│   ├── psf_physics.py                # Differentiable Moffat/Gaussian PSF forward operator
│   ├── model.py                      # 3-Stage Physics-Unrolled Tri-Band KineticNet + D4 UQ (~1.1M params)
│   ├── loss.py                       # Forward-PSF + ∂x,∂y + Poisson KL + global & 4″–16″ flux + TV + anti-leak
│   ├── baselines.py                  # Flux-conserving Bicubic, Richardson–Lucy, and Wald-protocol helpers
│   ├── photometry.py                 # Aperture flux, outskirt flux, R_e sharpening, PSNR/SSIM audit
│   ├── train.py                      # Full-galaxy training + 5-way real & Wald-protocol evaluation
│   ├── export_onnx.py                # 3-input Tri-Band ONNX FP32/INT8 export + radiometric drift guardrail
│   └── visualize.py                  # 7 chronological publication-grade figures (01_..07_, 300 DPI)
├── tests/test_psf_physics.py         # 6/6 passing physics, flux, D4 UQ, Poisson sky, color & split tests
├── outputs/
│   ├── checkpoints/kinetic_best.pt
│   ├── onnx/                         # kinetic_net.onnx (FP32) & kinetic_net_int8.onnx (INT8)
│   ├── figures/                      # 01_... through 07_... chronological figures
│   └── reports/                      # REPORT_SIMPLE.md, REPORT_TECHNICAL.md, JSON/CSV benchmarks
├── LICENSE, CITATION.cff, Makefile, pyproject.toml, requirements.txt
└── main.py
```

---

## Domain Transferability (Astro → Earth Observation)

| Astronomical Domain | Earth Observation Analogy |
| :--- | :--- |
| GALEX FUV (`4.2″`) + NUV (`5.3″`, high-SNR) | Coarse thermal / SWIR + higher-SNR adjacent spectral bands |
| SDSS r-band (`1.3″` PSF, `0.396″/px`) | Sentinel-2 `10 m` / Cartosat panchromatic guide band |
| Moffat PSF + Poisson KL forward consistency | Sensor MTF + shot-noise radiometric consistency constraint |
| Global & `4″–16″` outskirt flux conservation | Reflectance & energy conservation in pan-sharpening |
| $D_4$ equivariance `±1σ` uncertainty bands | Per-pixel retrieval confidence for operational EO products |
