import argparse
from pathlib import Path

import yaml

from src.dataset import KineticMultiModalDataset, create_galaxy_splits
from src.export_onnx import export_and_benchmark_onnx
from src.fits_inspector import inspect_and_pair_dataset
from src.train import evaluate_test_suite, train_and_evaluate
from src.visualize import generate_diagnostic_figures
from src.wcs_aligner import align_and_preprocess_all

BASE_DIR = Path(__file__).resolve().parent
FUV_DIR = str(BASE_DIR / "data" / "FUV")
SDR_DIR = str(BASE_DIR / "data" / "SDR")
NUV_DIR = str(BASE_DIR / "data" / "NUV")

def main():
    parser = argparse.ArgumentParser(description="KINETIC: Kernel-Informed Cross-Band Image Enhancement & Radiometric Transfer")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "inspect", "preprocess", "verify-dataset", "train", "eval", "visualize", "export"])
    parser.add_argument("--ckpt", type=str, default=None, help="Path to model checkpoint for eval/export")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    default_ckpt = Path(cfg["paths"]["outputs_dir"]) / "checkpoints" / "kinetic_best.pt"

    if args.stage == "inspect":
        inspect_and_pair_dataset(FUV_DIR, SDR_DIR, NUV_DIR, cfg["paths"]["manifest_csv"])

    elif args.stage == "preprocess":
        inspect_and_pair_dataset(FUV_DIR, SDR_DIR, NUV_DIR, cfg["paths"]["manifest_csv"])
        align_and_preprocess_all(manifest_csv       = cfg["paths"]["manifest_csv"],
                                 processed_dir      = cfg["paths"]["processed_dir"],
                                 cutout_size_px     = cfg["dataset"]["cutout_size_px"],
                                 pixel_scale_arcsec = cfg["physics"]["target_pixel_scale_arcsec"],
                                 method             = cfg["physics"]["reproject_method"],
                                 sky_sigma          = cfg["physics"]["sky_sigma_clip"])

    elif args.stage == "verify-dataset":
        splits = create_galaxy_splits(manifest_csv = cfg["paths"]["manifest_csv"],
                                      split_ratios = tuple(cfg["dataset"]["split_ratios"]),
                                      seed         = cfg["project"]["seed"])
        train_ds = KineticMultiModalDataset(splits["train"],
                                            mode               = "real",
                                            patch_size_px      = cfg["dataset"]["patch_size_px"],
                                            patches_per_galaxy = cfg["dataset"]["patches_per_galaxy"])
        val_ds = KineticMultiModalDataset(splits["val"], mode="full_galaxy")
        print(f"[KINETIC Dataset] Train patches: {len(train_ds)} | Val galaxies: {len(val_ds)}")

    elif args.stage == "train":
        ckpt_path = train_and_evaluate(cfg)
        export_and_benchmark_onnx(cfg, str(ckpt_path))

    elif args.stage == "eval":
        evaluate_test_suite(cfg, Path(args.ckpt) if args.ckpt else default_ckpt)

    elif args.stage == "export":
        export_and_benchmark_onnx(cfg, args.ckpt or str(default_ckpt))

    elif args.stage == "visualize":
        generate_diagnostic_figures(cfg, args.ckpt or str(default_ckpt))

    elif args.stage == "all":
        inspect_and_pair_dataset(FUV_DIR, SDR_DIR, NUV_DIR, cfg["paths"]["manifest_csv"])
        align_and_preprocess_all(manifest_csv       = cfg["paths"]["manifest_csv"],
                                 processed_dir      = cfg["paths"]["processed_dir"],
                                 cutout_size_px     = cfg["dataset"]["cutout_size_px"],
                                 pixel_scale_arcsec = cfg["physics"]["target_pixel_scale_arcsec"],
                                 method             = cfg["physics"]["reproject_method"],
                                 sky_sigma          = cfg["physics"]["sky_sigma_clip"])
        splits = create_galaxy_splits(manifest_csv = cfg["paths"]["manifest_csv"],
                                      split_ratios = tuple(cfg["dataset"]["split_ratios"]),
                                      seed         = cfg["project"]["seed"])
        train_ds = KineticMultiModalDataset(splits["train"],
                                            mode               = "real",
                                            patch_size_px      = cfg["dataset"]["patch_size_px"],
                                            patches_per_galaxy = cfg["dataset"]["patches_per_galaxy"])
        val_ds = KineticMultiModalDataset(splits["val"], mode="full_galaxy")
        print(f"[KINETIC Dataset] Train patches: {len(train_ds)} | Val galaxies: {len(val_ds)}")
        ckpt_path = train_and_evaluate(cfg)
        evaluate_test_suite(cfg, Path(ckpt_path))
        export_and_benchmark_onnx(cfg, str(ckpt_path))
        generate_diagnostic_figures(cfg, str(ckpt_path))

if __name__ == "__main__":
    main()
