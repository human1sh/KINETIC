import time
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import onnxruntime as ort
from src.model import KineticNet


def export_and_benchmark_onnx(cfg: Dict, ckpt_path: str) -> Path:
    onnx_dir = Path(cfg["paths"]["outputs_dir"]) / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "kinetic_net.onnx"

    # FIX (BUG-5): weights_only=False required for checkpoint dicts containing non-tensor data (config dict)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = KineticNet(
        base_ch=cfg["model"]["base_channels"],
        use_positivity_head=cfg["model"]["use_positivity_head"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    sz = cfg["dataset"]["cutout_size_px"]
    dummy_fuv = torch.randn(1, 1, sz, sz, dtype=torch.float32)
    dummy_sdr = torch.randn(1, 1, sz, sz, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_fuv, dummy_sdr),
        str(onnx_path),
        export_params=True,
        opset_version=18,
        dynamo=False,
        do_constant_folding=True,
        input_names=["fuv_hr_init", "sdr_hr_norm"],
        output_names=["fuv_hr_pred"],
        dynamic_axes={
            "fuv_hr_init": {0: "batch", 2: "height", 3: "width"},
            "sdr_hr_norm": {0: "batch", 2: "height", 3: "width"},
            "fuv_hr_pred": {0: "batch", 2: "height", 3: "width"},
        },
    )

    with torch.no_grad():
        pt_out = model(dummy_fuv, dummy_sdr).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {"fuv_hr_init": dummy_fuv.numpy(), "sdr_hr_norm": dummy_sdr.numpy()}

    for _ in range(10):
        ort_out = session.run(None, ort_inputs)[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    n_runs = 100
    t0 = time.perf_counter()
    for _ in range(n_runs):
        session.run(None, ort_inputs)
    latency_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[KINETIC ONNX] Exported -> {onnx_path} ({size_mb:.2f} MB)")
    print(f"[KINETIC ONNX] PyTorch vs ORT Max Abs Diff : {max_diff:.2e}")
    print(f"[KINETIC ONNX] CPU Inference Latency (128x128): {latency_ms:.2f} ms / galaxy")
    return onnx_path