from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def create_galaxy_splits(
    manifest_csv: str,
    split_ratios: Tuple[float, float, float] = (0.75, 0.125, 0.125),
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split galaxies by galaxy_idx, stratified across stellar mass (log_mass) bins."""
    df = pd.read_csv(manifest_csv)
    rng = np.random.default_rng(seed)

    if "log_mass" in df.columns and df["log_mass"].notna().all():
        sorted_df = df.sort_values("log_mass").reset_index(drop=True)
        n_total = len(sorted_df)
        n_val = max(1, int(round(n_total * split_ratios[1])))
        n_test = max(1, int(round(n_total * split_ratios[2])))

        step_eval = max(1, n_total // (n_val + n_test))
        eval_indices = list(range(step_eval // 2, n_total, step_eval))[: (n_val + n_test)]
        rng.shuffle(eval_indices)

        val_set = set(eval_indices[:n_val])
        test_set = set(eval_indices[n_val:])
        train_set = set(range(n_total)) - val_set - test_set

        paths = sorted_df["npz_path"].tolist()
        return {
            "train": [paths[i] for i in sorted(train_set)],
            "val": [paths[i] for i in sorted(val_set)],
            "test": [paths[i] for i in sorted(test_set)],
        }

    paths = df["npz_path"].tolist()
    perm = rng.permutation(len(paths))
    n_total = len(paths)
    n_train = int(round(n_total * split_ratios[0]))
    n_val = int(round(n_total * split_ratios[1]))

    return {
        "train": [paths[i] for i in perm[:n_train]],
        "val": [paths[i] for i in perm[n_train : n_train + n_val]],
        "test": [paths[i] for i in perm[n_train + n_val :]],
    }


def apply_d4_augmentation(arrays: List[np.ndarray], rng: np.random.Generator) -> List[np.ndarray]:
    """Exact flux-preserving 8-fold dihedral group (rot90 + horizontal flip)."""
    k = int(rng.integers(0, 4))
    flip = bool(rng.integers(0, 2))
    out = []
    for arr in arrays:
        a = np.rot90(arr, k=k)
        if flip:
            a = np.fliplr(a)
        out.append(np.ascontiguousarray(a))
    return out


class KineticMultiModalDataset(Dataset):
    """
    Supports two tracks:
      - mode='real': Returns aligned FUV_hr_init, FUV_lr_obs (for forward PSF loss), and SDR_hr guide.
      - mode='full_galaxy': Returns full 128x128 cutouts for validation/testing & aperture photometry.
    """

    def __init__(
        self,
        npz_paths: List[str],
        mode: str = "real",
        patch_size_px: int = 64,
        patches_per_galaxy: int = 12,
        augment_d4: bool = True,
        seed: int = 42,
    ):
        self.npz_paths = npz_paths
        self.mode = mode
        self.patch_size = patch_size_px
        self.patches_per_galaxy = patches_per_galaxy if mode in ("real", "full_galaxy_aug") else 1
        self.augment_d4 = augment_d4 and (mode in ("real", "full_galaxy_aug"))
        self.rng = np.random.default_rng(seed)

        self.cache = []
        for p in self.npz_paths:
            with np.load(p) as data:
                self.cache.append({k: data[k] for k in data.files})

    def __len__(self) -> int:
        return len(self.cache) * self.patches_per_galaxy

    def _sample_patch_coords(self, h: int, w: int) -> Tuple[int, int]:
        """Bias 50% of patches toward center/inner disk and 50% across outskirts/tidal tails."""
        max_y = h - self.patch_size
        max_x = w - self.patch_size
        if max_y <= 0 or max_x <= 0:
            return 0, 0

        if self.rng.random() < 0.5:
            cy, cx = max_y // 2, max_x // 2
            jitter = max(4, max_y // 4)
            y0 = int(np.clip(cy + self.rng.integers(-jitter, jitter + 1), 0, max_y))
            x0 = int(np.clip(cx + self.rng.integers(-jitter, jitter + 1), 0, max_x))
        else:
            y0 = int(self.rng.integers(0, max_y + 1))
            x0 = int(self.rng.integers(0, max_x + 1))

        y0 = (y0 // 4) * 4
        x0 = (x0 // 4) * 4
        return y0, x0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        gal_idx = idx // self.patches_per_galaxy
        item = self.cache[gal_idx]

        fuv_hr = item["fuv_hr_init"]
        fuv_lr = item["fuv_lr_obs"]
        sdr_hr = item["sdr_hr"]
        nuv_hr = item["nuv_hr_init"] if "nuv_hr_init" in item else np.zeros_like(fuv_hr)

        if self.mode == "real":
            y0, x0 = self._sample_patch_coords(*fuv_hr.shape)
            ps = self.patch_size
            fuv_hr_patch = fuv_hr[y0 : y0 + ps, x0 : x0 + ps]
            sdr_hr_patch = sdr_hr[y0 : y0 + ps, x0 : x0 + ps]
            nuv_hr_patch = nuv_hr[y0 : y0 + ps, x0 : x0 + ps]
            fuv_lr_patch = fuv_lr[y0 // 4 : y0 // 4 + ps // 4, x0 // 4 : x0 // 4 + ps // 4]

            if self.augment_d4:
                fuv_hr_patch, sdr_hr_patch, nuv_hr_patch, fuv_lr_patch = apply_d4_augmentation(
                    [fuv_hr_patch, sdr_hr_patch, nuv_hr_patch, fuv_lr_patch], self.rng
                )
        else:
            fuv_hr_patch = fuv_hr
            sdr_hr_patch = sdr_hr
            nuv_hr_patch = nuv_hr
            fuv_lr_patch = fuv_lr
            if self.augment_d4:
                fuv_hr_patch, sdr_hr_patch, nuv_hr_patch, fuv_lr_patch = apply_d4_augmentation(
                    [fuv_hr_patch, sdr_hr_patch, nuv_hr_patch, fuv_lr_patch], self.rng
                )

        sdr_scale = max(float(np.percentile(np.abs(sdr_hr_patch), 99.0)), 1e-6)
        sdr_norm = np.arcsinh(sdr_hr_patch / sdr_scale)

        nuv_pos = np.maximum(nuv_hr_patch, 0.0)
        nuv_scale = max(float(np.percentile(nuv_pos, 99.0)), 1e-6)
        nuv_norm = np.arcsinh(nuv_pos / (0.1 * nuv_scale)) / np.arcsinh(10.0)

        return {
            "fuv_hr_init": torch.from_numpy(fuv_hr_patch).unsqueeze(0).float(),
            "fuv_lr_obs": torch.from_numpy(fuv_lr_patch).unsqueeze(0).float(),
            "nuv_hr_norm": torch.from_numpy(nuv_norm).unsqueeze(0).float(),
            "sdr_hr_raw": torch.from_numpy(sdr_hr_patch).unsqueeze(0).float(),
            "sdr_hr_norm": torch.from_numpy(sdr_norm).unsqueeze(0).float(),
            "fuv_noise_std": torch.tensor(float(item["fuv_noise_std"]), dtype=torch.float32),
            "gal_idx": torch.tensor(gal_idx, dtype=torch.long),
        }
