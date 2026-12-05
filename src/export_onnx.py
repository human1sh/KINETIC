"""ONNX FP32/INT8 export, CPU latency benchmark, and radiometric drift guardrail for KINETIC."""

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.dataset import KineticMultiModalDataset, create_galaxy_splits
from src.model import KineticNet
from src.photometry import evaluate_galaxy_photometry
from src.psf_physics import DifferentiablePSFForwardOperator


def _file_size_mb(path: Path) -> float:
    total = path.stat().st_size if path.exists() else 0
    ext_data = path.with_suffix(path.suffix + ".data")
    if ext_data.exists():
        total += ext_data.stat().st_size
    return total / (1024.0 * 1024.0)


def _benchmark_callable(fn, n_warmup: int = 10, n_runs: int = 60) -> Dict[str, float]:
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)
    return {"mean_ms": round(mean_ms, 2), "p95_ms": round(p95_ms, 2), "fps": round(fps, 2)}


def _eval_runtime_on_test_set(
    predict_fn,
    test_ds: KineticMultiModalDataset,
    forward_op: DifferentiablePSFForwardOperator,
    cfg: Dict,
) -> Dict[str, Any]:
    flux_errs, out_errs, psnrs, preds = [], [], [], []
    px_scale = cfg["physics"]["target_pixel_scale_arcsec"]
    core_r = cfg["evaluation"]["core_radius_arcsec"]
    out_r = cfg["evaluation"]["outskirt_r_out_arcsec"]

    for i in range(len(test_ds)):
        sample = test_ds[i]
        fuv_init = sample["fuv_hr_init"].unsqueeze(0).numpy()
        fuv_lr = sample["fuv_lr_obs"].unsqueeze(0).numpy()
        sdr_norm = sample["sdr_hr_norm"].unsqueeze(0).numpy()
        nuv_norm = sample["nuv_hr_norm"].unsqueeze(0).numpy()

        pred_hr = predict_fn(fuv_init, sdr_norm, nuv_norm)
        preds.append(pred_hr)
        with torch.no_grad():
            lr_fwd = forward_op(torch.from_numpy(pred_hr).float())[0, 0].numpy()

        m = evaluate_galaxy_photometry(
            fuv_init[0, 0],
            pred_hr[0, 0],
            fuv_lr[0, 0],
            lr_fwd,
            pixel_scale_arcsec=px_scale,
            core_r=core_r,
            outskirt_r_out=out_r,
        )
        flux_errs.append(m["global_flux_err_pct"])
        out_errs.append(m["outskirt_flux_err_pct"])
        psnrs.append(m["forward_lr_psnr_db"])

    return {
        "mean_global_flux_err_pct": round(float(np.mean(flux_errs)), 4),
        "mean_outskirt_flux_err_pct": round(float(np.mean(out_errs)), 4),
        "mean_forward_lr_psnr_db": round(float(np.mean(psnrs)), 2),
        "preds": preds,
    }


def export_and_benchmark_onnx(
    cfg: Dict,
    ckpt_path: str,
    max_flux_drift_pct: float = 0.5,
    max_psnr_drift_db: float = 0.5,
) -> Path:
    onnx_dir = Path(cfg["paths"]["outputs_dir"]) / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_fp32_path = onnx_dir / "kinetic_net.onnx"
    onnx_int8_path = onnx_dir / "kinetic_net_int8.onnx"

    # Remove stale external-data sidecar if present from an older export
    stale_data = onnx_fp32_path.with_suffix(".onnx.data")
    if stale_data.exists():
        stale_data.unlink()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = KineticNet(
        base_ch=cfg["model"]["base_channels"],
        use_positivity_head=cfg["model"]["use_positivity_head"],
        enforce_flux_conservation=cfg["model"].get("enforce_flux_conservation", True),
        rl_steps=cfg["model"].get("rl_steps", 12),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    sz = cfg["dataset"]["cutout_size_px"]
    dummy_fuv = torch.rand(1, 1, sz, sz, dtype=torch.float32) * 1e-3
    dummy_sdr = torch.randn(1, 1, sz, sz, dtype=torch.float32)
    dummy_nuv = torch.rand(1, 1, sz, sz, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_fuv, dummy_sdr, dummy_nuv),
        str(onnx_fp32_path),
        export_params=True,
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
        input_names=["fuv_hr_init", "sdr_hr_norm", "nuv_hr_norm"],
        output_names=["fuv_hr_pred"],
        dynamic_axes={
            "fuv_hr_init": {0: "batch", 2: "height", 3: "width"},
            "sdr_hr_norm": {0: "batch", 2: "height", 3: "width"},
            "nuv_hr_norm": {0: "batch", 2: "height", 3: "width"},
            "fuv_hr_pred": {0: "batch", 2: "height", 3: "width"},
        },
    )

    # Dynamic INT8 quantization (Conv/MatMul weights -> QUInt8)
    int8_error = None
    try:
        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QUInt8,
        )
    except Exception as exc:
        int8_error = str(exc)

    # Load test set & forward operator for radiometric drift audit
    splits = create_galaxy_splits(
        manifest_csv=cfg["paths"]["manifest_csv"],
        split_ratios=tuple(cfg["dataset"]["split_ratios"]),
        seed=cfg["project"]["seed"],
    )
    test_ds = KineticMultiModalDataset(splits["test"], mode="full_galaxy")
    forward_op = DifferentiablePSFForwardOperator(
        psf_fwhm_arcsec=cfg["physics"]["galex_fuv_fwhm_arcsec"],
        pixel_scale_arcsec=cfg["physics"]["target_pixel_scale_arcsec"],
        kernel_size=cfg["physics"]["psf_kernel_size_px"],
        downsample_factor=cfg["physics"]["downsample_factor"],
    )

    # 1. PyTorch FP32 baseline
    def pt_predict(fuv_np: np.ndarray, sdr_np: np.ndarray, nuv_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(
                torch.from_numpy(fuv_np), torch.from_numpy(sdr_np), torch.from_numpy(nuv_np)
            ).numpy()

    pt_bench = _benchmark_callable(
        lambda: pt_predict(dummy_fuv.numpy(), dummy_sdr.numpy(), dummy_nuv.numpy())
    )
    pt_eval = _eval_runtime_on_test_set(pt_predict, test_ds, forward_op, cfg)
    pt_size_mb = round(Path(ckpt_path).stat().st_size / (1024.0 * 1024.0), 2)

    # 2. ONNX Runtime FP32
    sess_fp32 = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])

    def ort_fp32_predict(fuv_np: np.ndarray, sdr_np: np.ndarray, nuv_np: np.ndarray) -> np.ndarray:
        return sess_fp32.run(
            None, {"fuv_hr_init": fuv_np, "sdr_hr_norm": sdr_np, "nuv_hr_norm": nuv_np}
        )[0]

    fp32_bench = _benchmark_callable(
        lambda: ort_fp32_predict(dummy_fuv.numpy(), dummy_sdr.numpy(), dummy_nuv.numpy())
    )
    fp32_eval = _eval_runtime_on_test_set(ort_fp32_predict, test_ds, forward_op, cfg)
    fp32_max_diff = float(
        max(np.max(np.abs(a - b)) for a, b in zip(pt_eval["preds"], fp32_eval["preds"]))
    )
    fp32_size_mb = round(_file_size_mb(onnx_fp32_path), 2)

    report: Dict[str, Any] = {
        "input_shape": [1, 1, sz, sz],
        "guardrail": {
            "max_flux_drift_pct": max_flux_drift_pct,
            "max_psnr_drift_db": max_psnr_drift_db,
        },
        "pytorch_fp32": {
            "size_mb": pt_size_mb,
            **pt_bench,
            "mean_global_flux_err_pct": pt_eval["mean_global_flux_err_pct"],
            "mean_outskirt_flux_err_pct": pt_eval["mean_outskirt_flux_err_pct"],
            "mean_forward_lr_psnr_db": pt_eval["mean_forward_lr_psnr_db"],
            "status": "baseline",
        },
        "onnx_fp32": {
            "path": str(onnx_fp32_path),
            "size_mb": fp32_size_mb,
            **fp32_bench,
            "max_abs_diff": float(f"{fp32_max_diff:.3e}"),
            "mean_global_flux_err_pct": fp32_eval["mean_global_flux_err_pct"],
            "mean_outskirt_flux_err_pct": fp32_eval["mean_outskirt_flux_err_pct"],
            "mean_forward_lr_psnr_db": fp32_eval["mean_forward_lr_psnr_db"],
            "flux_drift_pct": round(
                abs(fp32_eval["mean_global_flux_err_pct"] - pt_eval["mean_global_flux_err_pct"]), 4
            ),
            "psnr_drift_db": round(
                fp32_eval["mean_forward_lr_psnr_db"] - pt_eval["mean_forward_lr_psnr_db"], 3
            ),
            "status": "ACCEPTED",
        },
    }

    # 3. ONNX Runtime INT8 + Explicit Radiometric Guardrail
    if int8_error is None and onnx_int8_path.exists():
        try:
            sess_int8 = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])

            def ort_int8_predict(fuv_np: np.ndarray, sdr_np: np.ndarray, nuv_np: np.ndarray) -> np.ndarray:
                return sess_int8.run(
                    None, {"fuv_hr_init": fuv_np, "sdr_hr_norm": sdr_np, "nuv_hr_norm": nuv_np}
                )[0]

            int8_bench = _benchmark_callable(
                lambda: ort_int8_predict(dummy_fuv.numpy(), dummy_sdr.numpy(), dummy_nuv.numpy())
            )
            int8_eval = _eval_runtime_on_test_set(ort_int8_predict, test_ds, forward_op, cfg)
            int8_max_diff = float(
                max(np.max(np.abs(a - b)) for a, b in zip(pt_eval["preds"], int8_eval["preds"]))
            )
            int8_size_mb = round(_file_size_mb(onnx_int8_path), 2)
            flux_drift = abs(
                int8_eval["mean_global_flux_err_pct"] - pt_eval["mean_global_flux_err_pct"]
            )
            outskirt_drift = abs(
                int8_eval["mean_outskirt_flux_err_pct"] - pt_eval["mean_outskirt_flux_err_pct"]
            )
            psnr_drift = int8_eval["mean_forward_lr_psnr_db"] - pt_eval["mean_forward_lr_psnr_db"]

            passed = (
                flux_drift <= max_flux_drift_pct
                and outskirt_drift <= max_flux_drift_pct
                and abs(psnr_drift) <= max_psnr_drift_db
            )
            status = "ACCEPTED" if passed else "REJECTED (auto-discarded by radiometric guardrail)"
            if not passed:
                onnx_int8_path.unlink(missing_ok=True)

            report["onnx_int8"] = {
                "path": str(onnx_int8_path) if passed else None,
                "size_mb": int8_size_mb,
                **int8_bench,
                "max_abs_diff": float(f"{int8_max_diff:.3e}"),
                "mean_global_flux_err_pct": int8_eval["mean_global_flux_err_pct"],
                "mean_outskirt_flux_err_pct": int8_eval["mean_outskirt_flux_err_pct"],
                "mean_forward_lr_psnr_db": int8_eval["mean_forward_lr_psnr_db"],
                "flux_drift_pct": round(flux_drift, 4),
                "outskirt_flux_drift_pct": round(outskirt_drift, 4),
                "psnr_drift_db": round(psnr_drift, 3),
                "status": status,
            }
        except Exception as exc:
            onnx_int8_path.unlink(missing_ok=True)
            report["onnx_int8"] = {"status": f"UNSUPPORTED_ON_CPU_EP ({exc})"}
    else:
        report["onnx_int8"] = {"status": f"QUANTIZATION_FAILED ({int8_error})"}

    reports_dir = Path(cfg["paths"]["outputs_dir"]) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    bench_json = reports_dir / "onnx_benchmark.json"
    with open(bench_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== KINETIC ONNX Runtime CPU Deployment Benchmark ({sz}x{sz}) ===")
    for k in ["pytorch_fp32", "onnx_fp32", "onnx_int8"]:
        r = report.get(k, {})
        if "mean_ms" in r:
            print(
                f"  {k:12s} | {r['size_mb']:5.2f} MB | {r['mean_ms']:6.2f} ms (p95 {r['p95_ms']:6.2f} ms, "
                f"{r['fps']:5.1f} FPS) | FluxErr={r['mean_global_flux_err_pct']:.3f}% "
                f"PSNR={r['mean_forward_lr_psnr_db']:.2f} dB | {r['status']}"
            )
        else:
            print(f"  {k:12s} | {r.get('status', 'N/A')}")
    print(f"[KINETIC ONNX] Saved benchmark report -> {bench_json}")
    return onnx_fp32_path
