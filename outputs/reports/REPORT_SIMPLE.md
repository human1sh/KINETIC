# KINETIC: Sharpening Space-Telescope UV Galaxies Without Breaking the Physics (Plain-Language Report)

**Prepared with:** KINETIC (*Kernel-Informed Cross-Band Image Enhancement & Radiometric Transfer*)  
**Telescope Trio:** NASA **GALEX Far-UV** (`4.2″` blur) + **GALEX Near-UV** (`5.3″`, high-SNR UV support) + **SDSS r-band Optical** (`1.3″` sharpness, `0.396″/px`)  
**Dataset:** `193` diverse archival galaxies — post-mergers, spirals, dwarfs, and quenched control galaxies (`145` train / `24` validation / `24` unseen test, stratified by stellar mass; `0` zero-exposure frames)

---

## 1. Executive Summary

> *"In astronomical imaging — and satellite Earth Observation — a model that sharpens an image but alters the total light (flux) has broken the measurement."*

Space-based ultraviolet telescopes like **GALEX** reveal young, massive star formation in galaxy cores and faint outer tidal arms, but their FUV images (`4.2″` blur, `1.5″/px`) span only `~27×27` pixels across a `40″` galaxy — capping concentric radial aperture photometry to **at most ~9–10 coarse radial bins** blended by PSF wings. Meanwhile, ground-based **SDSS r-band** (`1.3″` sharpness, `0.396″/px`) resolves `100×100` pixels cleanly, yet traces *older* stellar populations rather than young UV star formation.

**KINETIC** solves this via **Tri-Band (`FUV + NUV + SDSS`) Physics-Unrolled Deconvolution**:
1. **12-step unrolled Richardson–Lucy** using the exact `4.2″` Moffat PSF deconvolves FUV directly from the physics;
2. **High-SNR GALEX NUV** tells the optical-guided U-Net *which* sharp SDSS structures are genuinely UV-active (protecting true FUV morphology from being overwritten by old red bulges);
3. A **built-in flux-conservation layer**, **Poisson KL forward loss**, and **$D_4$ rotational-symmetry uncertainty bands** preserve total light while giving honest `±1σ` error bars on every radial bin.

![KINETIC 4-Panel Restoration Across 6 Representative Held-Out Test Galaxies](../figures/02_test_galaxies_restoration_panel.png)

---

## 2. Headline Results on `24` Completely Unseen Test Galaxies

- **Strict Global Light Conservation (`0.37%` mean error):** Every single one of the `24/24` held-out test galaxies stays strictly inside the **`< 2.0%`** scientific target (range: **`0.008%–1.15%`**, **5.5× better** than the guardrail).
- **Outer-Disk Star Formation Preserved (`4.87%` mean error):** Cuts outer-disk (`4″–16″`) flux error **4.7× vs. Bicubic** (`22.88% → 4.87%`) and **1.3× vs. classical Richardson–Lucy** (`6.33% → 4.87%`).
- **Why Adding GALEX NUV Mattered (5-Way Ablation):** Adding high-SNR NUV on top of SDSS r-band **cut Wald-protocol structural $R_e$ error nearly in half (`8.28% → 4.96%`, best overall)** and pushed ground-truth reconstruction to **`36.17 dB` PSNR** (**best overall**, `+5.89 dB` over Bicubic, `+0.61 dB` over Richardson–Lucy), with **`+29.1%`** mean real $R_e$ sharpening (`24/24` positive, `3.02×` core peak boost).

![Honest Classical Baselines vs KINETIC Tri-Band](../figures/04_baseline_and_wald_comparison.png)

---

## 3. Detective Story: Fixing the Short-Exposure Poisson Sky Bug

In earlier experiments, short-exposure GALEX frames suffered **`50.5%` flux errors** and **`8.39 dB`** PSNR because `85%–96%` of empty sky pixels legitimately record `0` photons in `90–351 s` exposures; filtering out zeros before median sky estimation subtracted **1 full photon/pixel (`10×–36×` too much)**. Switching to the **sigma-clipped mean over all finite border pixels** eliminated `100%` of negative-flux frames across all **`193/193`** galaxies.

![Short-Exposure Poisson Sky-Subtraction Root-Cause Audit](../figures/01_poisson_sky_failure_audit.png)

---

## 4. Radial Profiles with `±1σ` Uncertainty & Edge Deployment

Azimuthally averaged surface-brightness profiles (with shaded `±1σ` $D_4$ equivariance confidence bands, mean `5.27%`) confirm that KINETIC sharpens central cores while **preserving true FUV outer disks** even where SDSS r-band drops off sharply:

![Azimuthally Averaged Radial Surface-Brightness Profiles with ±1σ Uncertainty](../figures/03_radial_surface_brightness_profiles.png)

### Direct High-SFR vs. Low-SFR Region Comparison (`(FUV − r)`, $\mathcal{R}_{\text{UV/opt}}$, and $\Delta f$)

Because KINETIC harmonizes GALEX FUV onto the SDSS optical grid while conserving flux, we can directly compare UV star formation against optical stellar mass across **all `24` unseen test galaxies**. Raw `4.2″` GALEX blur systematically biased `23/24` galaxies (`96%`, median `-1.01 mag`) toward redder apparent cores; after KINETIC upward resolution matching, **`11/24` (`46%`)** are revealed as genuine **central starbursts (`Δ > 0`)** while **`13/24` (`54%`)** remain **inside-out quenching / outer star-forming disks (`Δ < 0`)**:

![Population-Level Color Gradient Correction Across All 24 Unseen Galaxies](../figures/07_population_color_gradient_summary.png)

![Resolution-Matched UV vs. Optical Radial Diagnostics Across All 24 Test Galaxies](../figures/06_radial_color_and_uv_excess_profiles.png)

- **3-Input Tri-Band ONNX Runtime on CPU (`100×100`):**
  - **ONNX INT8 (`1.53 MB`, `3.27×` smaller):** **`141.8 ms` (`7.1 FPS`)**, passing the strict radiometric guardrail with **`0.0001%` flux drift** and `+0.02 dB` PSNR drift.
  - **ONNX FP32 (`5.00 MB`):** `159.1 ms` (`6.3 FPS`) with **`0.0000%` flux drift** vs. PyTorch (`96.6 ms`, `10.3 FPS`).

![ONNX Runtime CPU Latency and Radiometric Guardrail Benchmark](../figures/05_onnx_latency_benchmark.png)
