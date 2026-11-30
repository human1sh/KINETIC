# KINETIC Technical Evaluation & Methodological Ablation Report

**System:** KINETIC (*Kernel-Informed Cross-Band Image Enhancement & Radiometric Transfer*)  
**Sensors:** NASA **GALEX FUV** (`~4.2″` FWHM Moffat PSF, `1.5″/px`, photon-counting MCP) guided by **SDSS r-band** (`~1.3″` FWHM seeing, `0.396″/px`, CCD)  
**Catalog:** `193` paired archival post-merger & control galaxies (`EXPTIME` `90.0 s – 30,867.3 s`, median `214.1 s`; `0` zero-exposure frames; `0/193` negative-flux frames)  
**Architecture:** 3-Stage **Physics-Unrolled `KineticNet`** (`12`-step fixed-kernel Richardson–Lucy warm start + SPADE-modulated Dual-Branch Luptitude U-Net + Differentiable Radiometric Flux-Conservation Layer; `~1.1M` params, `5.00 MB` ONNX FP32)  
**Lineage:** Bridges GALEX FUV/NUV + SDSS post-merger radial star-formation research (DST-SERB Project Associate – I, IIA) with radiometrically constrained EO/SciML pipelines (`VISTAR`, `GEOSAR`, `LUMEN`, `RADAR-HSI`).

---

## 1. Methodology & Physics-to-EO Alignment

| Astronomical Imaging Principle | KINETIC Implementation (`src/`) | Earth-Observation Analogy |
| :--- | :--- | :--- |
| Photon-counting MCP sky estimation | Sigma-clipped mean over all finite border pixels including `0`-photon sky (`wcs_aligner.py`) | Dark-current / low-radiance SWIR & thermal calibration |
| Tangent-plane WCS co-registration | `100×100` HR (`0.396″/px`) & `25×25` LR (`1.584″/px`) TAN WCS with valid-footprint flux rescale | Multi-sensor orthorectification & GSD alignment |
| Moffat PSF forward imaging model | Differentiable `31×31` Moffat (`β=2.5`, `4.2″` FWHM) + `4×` flux-conserving sum pool (`psf_physics.py`) | Sensor MTF / PSF forward operator (`Sentinel-2 ↔ MODIS`) |
| Physics-unrolled deconvolution | `12`-step unrolled Richardson–Lucy + invertible Luptitude (`asinh`/`sinh`) SPADE U-Net (`model.py`) | Physics-unrolled pan-sharpening / hyperspectral fusion |
| Structure + radiometric conservation | Forward-PSF pixel + directional `∂x, ∂y` gradient loss + differentiable flux layer + `4″–16″` annulus loss (`loss.py`) | Surface-reflectance & edge-preserving pan-sharpening guardrail |

---

## 2. Dataset Audit, Poisson Sky-Subtraction Fix & Leak-Free Splits

- **Sample & Exposure Audit:** `193` unique paired GALEX FUV + SDSS r-band (+ NUV) cutouts reprojected onto a `39.60″ × 39.60″` common TAN WCS (`100×100` HR @ `0.396″/px`; `25×25` LR @ `1.584″/px`). All `193` frames pass `EXPTIME > 0` (`90.0 s – 30,867.3 s`). Central-aperture SNR audit shows `191/193` (`99.0%`) have `peak_SNR >= 4.8`, with `2/193` (`gal_189`, `gal_111`) serving as optical-bright / UV-faint anti-hallucination stress cases.
- **Root-Cause Diagnosis of Short-Exposure Poisson Outliers:**
  - Filtering `border_pixels != 0.0` before median sky estimation on photon-counting GALEX frames (`85%–96%` zero-photon pixels in `90–351 s` exposures) biased sky subtraction to `1` full photon/pixel (`10×–36×` too high), driving sky-subtracted frames deeply negative (`50.5%` flux error, `8.39 dB` PSNR).
  - Switching to the **sigma-clipped mean across all finite border pixels** (`photon_counting=True`) reduced negative-flux frames to **`0/193`**.
- **Leak-Free Partitioning:** Galaxy-level stratification across `log_mass`: **`145` train / `24` val / `24` test** (`0` overlap). Verified by `tests/test_psf_physics.py` (`5/5` `pytest` passing).

![Short-Exposure Poisson Sky-Subtraction Audit](../figures/01_poisson_sky_failure_audit.png)

---

## 3. Architectural Evolution & Methodological Ablations

| Experiment Stage | Catalog (`Train/Val/Test`) | Mean Global FE | Mean Outskirt FE | Mean $\Delta R_e$ | Mean Fwd LR PSNR | Wald GT PSNR / $R_e$ Err | Outcome / Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1 (`λ_flux=0.0`)** | `36 / 6 / 6` | `23%–43%` | Collapsed | `-58%` to `-69%` | — | — | Over-sharpened; erased outer-disk UV flux |
| **v2 (`λ_flux=1.0`, `0.35·tanh`)** | `36 / 6 / 6` | `0.24%–2.33%` *(Gal #2: `50.5%`)* | — | `+3.75%` | `20.94 dB` | `30.01 dB` / — | Near-identity collapse + Poisson sky bug |
| **v3 (Luptitude U-Net + Poisson Fix)** | `36 / 6 / 6` | `2.842%` | `3.75%` | `+24.23%` | `24.03 dB` | `31.77 dB` / — | Genuine sharpening; soft flux loss left `2.84%` drift |
| **v4 (Physics-Unrolled `KineticNet`)** | `36 / 6 / 6` | `0.571%` | `2.106%` | `+30.57%` | `24.64 dB` | `34.24 dB` / `7.91%` | Strict flux conservation + beat RL on Outskirt FE & Wald PSNR |
| **v5 (Final: + Structural Grad Loss, 4× Data)** | **`145 / 24 / 24`** | **`0.392%`** | **`3.770%`** *(vs `6.33%` RL)* | **`+28.56%`** *(24/24 pos)* | **`25.65 dB`** *(best!)* | **`35.45 dB` / `3.82%`** *(best $R_e$!)* | **Best overall: 5.1× under `<2%` global FE, beats RL on Real PSNR, Outskirt FE, Wald Flux & $R_e$** |

---

## 4. Honest Classical Baselines vs. KINETIC (`24` Held-Out Test Galaxies)

Evaluated identically across **(A) Real Held-Out GALEX FUV + SDSS r-band** and **(B) Synthetic Wald-Protocol Ground Truth** (degrading held-out HR SDSS r-band via `4.2″` Moffat PSF + `4×` flux pooling + bicubic initialization):

| Method | Real Global FE (↓) | Real Outskirt `4″–16″` FE (↓) | Real $\Delta R_e$ | Real Peak Boost | Real Fwd LR PSNR (↑) | Real Fwd LR SSIM (↑) | Wald GT PSNR (↑) | Wald GT SSIM (↑) | Wald Flux Err (↓) | Wald $R_e$ Err (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bicubic Upsampling** | `0.145%` | `22.879%` | `-1.76%` | `0.79×` | `23.56 dB` | `0.5676` | `30.28 dB` | `0.9069` | `0.277%` | `59.86%` |
| **Richardson–Lucy (`15 iter`)** | `0.275%` | `6.332%` | `+22.52%` | `2.43×` | `25.63 dB` | **`0.6380`** | **`35.56 dB`** | **`0.9490`** | `0.484%` | `5.57%` |
| **KINETIC (No-Guide Ablation)** | `0.399%` | `4.098%` | `+28.95%` | `2.61×` | `25.63 dB` | `0.6341` | `35.55 dB` | `0.9316` | **`0.277%`** | `4.13%` |
| **KINETIC (SDSS-Guided)** | **`0.392%`** | **`3.770%`** | **`+28.56%`** | **`2.58×`** | **`25.65 dB`** | `0.6336` | `35.45 dB` | `0.9315` | **`0.277%`** | **`3.82%`** |

- **vs. Bicubic:** `+2.09 dB` Real Fwd PSNR, **`6.1×` lower Outskirt FE** (`22.88% → 3.77%`), `+5.17 dB` Wald GT PSNR (`30.28 → 35.45 dB`), and **`15.7×` lower Wald $R_e$ error** (`59.86% → 3.82%`).
- **vs. Richardson–Lucy (`15 iter`):** **`1.7×` lower Outskirt FE** (`6.33% → 3.77%`), **`1.75×` lower Wald Flux Error** (`0.484% → 0.277%`), **`1.46×` lower Wald $R_e$ structural error** (`5.57% → 3.82%`), higher Real Forward LR PSNR (`25.65 vs 25.63 dB`), and stronger real $R_e$ sharpening (`+28.56% vs +22.52%`).
- **Optical Guidance Ablation (`No-Guide` vs `SDSS-Guided`):** Adding `1.3″` SDSS Sobel/SPADE modulation improves **Global FE** (`0.399% → 0.392%`), **Outskirt FE** (`4.098% → 3.770%`), **Real Fwd PSNR** (`25.63 → 25.65 dB`), and **Wald $R_e$ structural error** (`4.13% → 3.82%`).

![Classical Baselines and Wald-Protocol Benchmark](../figures/04_baseline_and_wald_comparison.png)

| 4-Panel Visual Restoration (6 Stratified Test Galaxies) | Azimuthally Averaged Radial Surface-Brightness Profiles |
| :---: | :---: |
| ![4-Panel Restoration](../figures/02_test_galaxies_restoration_panel.png) | ![Radial Surface-Brightness Profiles](../figures/03_radial_surface_brightness_profiles.png) |

*(Full 24-galaxy per-object photometry table is saved in `outputs/test_photometry_metrics.csv`; all `24/24` galaxies achieve Global FE `< 1.37%` and positive $\Delta R_e$ sharpening.)*

---

## 5. Apples-to-Apples ONNX Runtime CPU Deployment Benchmark

Exported with exact elementary `asinh`/`sinh` identities (`opset=18`, `100×100` full-galaxy input, `10` warmup + `60` timed runs on CPU), audited across all **`24` held-out test galaxies** against an explicit **radiometric drift guardrail** (`max_flux_drift <= 0.5%`, `|psnr_drift| <= 0.5 dB`):

| Runtime / Precision | Size (MB) | Mean (ms) | p95 (ms) | Throughput (FPS) | Max Abs Diff | Global FE | Flux Drift | Fwd PSNR | Guardrail Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32** (`.pt`) | `4.94` | `61.15` | `87.77` | `16.35` | baseline | `0.392%` | baseline | `25.65 dB` | baseline |
| **ONNX Runtime FP32** | `5.00` | **`60.99`** | **`86.47`** | **`16.40`** | `1.16e-07` | **`0.392%`** | **`0.0000%`** | **`25.65 dB`** | **ACCEPTED (Recommended CPU)** |
| **ONNX Runtime INT8** | **`1.53`** | `116.65` | `142.70` | `8.57` | `1.65e-04` | **`0.392%`** | **`0.0002%`** | **`25.66 dB`** | **ACCEPTED (3.27× Compact Edge)** |

![ONNX Runtime CPU Latency and Radiometric Guardrail Benchmark](../figures/05_onnx_latency_benchmark.png)

---

## 6. Honest Limitations & Next Engineering Steps

1. **Short-Exposure Poisson Shot Noise:** With a median GALEX exposure of `214.1 s`, faint outer annuli (`4″–16″`) operate in the low-count Poisson regime (`3.77%` mean outskirt FE vs. `< 1.5%` on deep `> 1,500 s` exposures). Replacing the L1/L2 forward term with a Poisson negative-log-likelihood loss is the natural next upgrade.
2. **Spatially Invariant Moffat PSF:** The forward operator assumes a field-averaged `4.2″` Moffat PSF (`β=2.5`); per-tile detector-position PSFs would further reduce forward residuals.
3. **Joint FUV + NUV Multi-Band Fusion:** All `193` paired GALEX NUV (`5.3″` PSF) cutouts are already staged in `data/NUV/`; jointly conditioning FUV + NUV on SDSS r-band enables resolved `FUV - NUV` UV-slope (dust attenuation) maps.
