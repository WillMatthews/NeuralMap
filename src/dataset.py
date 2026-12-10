"""Fast tile-level PyTorch dataset backed by the precomputed tile manifest."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


class ActiveTileDataset(Dataset):
    """
    Loads full 256x256 RGB map tiles listed in the manifest's active_coords.

    Each item returns:
        image: FloatTensor (3, H, W) in [0, 1]
        zoom:  int64 scalar zoom level
        idx:   int64 active tile index (into manifest['active_coords'])
    """

    def __init__(
        self,
        tiles_dir: str | Path,
        manifest: Dict,
        indices: Optional[np.ndarray] = None,
        tile_size: int = 256,
    ):
        self.tiles_dir = Path(tiles_dir)
        self.tile_size = tile_size
        all_coords = manifest["active_coords"].numpy()  # (N, 3) -> (z, x, y)
        all_sizes = manifest["active_sizes"].numpy()    # (N,)

        if indices is None:
            indices = np.arange(len(all_coords), dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.coords = all_coords[self.indices]
        self.sizes = all_sizes[self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int, int]:
        z, x, y = self.coords[i]
        active_idx = int(self.indices[i])
        path = self.tiles_dir / str(int(z)) / f"{int(z)}_{int(x)}_{int(y)}.png"

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.size != (self.tile_size, self.tile_size):
                rgb = rgb.resize((self.tile_size, self.tile_size), Image.Resampling.LANCZOS)
            arr = np.array(rgb, dtype=np.uint8, copy=True)

        tensor = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        return tensor, int(z), active_idx


def make_train_val_indices(
    manifest: Dict,
    val_per_zoom: int = 150,
    min_val_zoom: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a stratified train/val split over active tiles.
    Zooms < min_val_zoom stay in train (very few tiles), while zooms >= min_val_zoom
    contribute up to val_per_zoom held-out tiles for unbiased generalization metrics.
    """
    rng = np.random.default_rng(seed)
    coords = manifest["active_coords"].numpy()
    zooms = coords[:, 0]

    train_idx: List[np.ndarray] = []
    val_idx: List[np.ndarray] = []

    for z in sorted(np.unique(zooms)):
        z_indices = np.where(zooms == z)[0]
        if z < min_val_zoom or len(z_indices) < 20:
            train_idx.append(z_indices)
        else:
            perm = rng.permutation(z_indices)
            n_val = min(val_per_zoom, max(1, int(0.1 * len(z_indices))))
            val_idx.append(perm[:n_val])
            train_idx.append(perm[n_val:])

    return np.concatenate(train_idx), np.concatenate(val_idx)


def build_balanced_sampler(
    dataset: ActiveTileDataset,
    num_samples: int,
    complexity_alpha: float = 0.5,
) -> WeightedRandomSampler:
    """
    Build a zoom- and complexity-balanced sampler over tiles.

    - Balances across zoom levels using sqrt-proportional zoom mass so low zooms
      aren't starved while high zooms still dominate variety.
    - Within each zoom, weights tiles by (png_bytes)^complexity_alpha so detailed
      city/road/text tiles get more updates than mostly-ocean coastal fringes.
    """
    zooms = dataset.coords[:, 0]
    sizes = np.maximum(dataset.sizes.astype(np.float64), 100.0)
    weights = np.zeros(len(dataset), dtype=np.float64)

    unique_zooms = np.unique(zooms)
    # Target mass per zoom: modest boost for lower zooms, most mass on z5-z9
    zoom_mass = {}
    for z in unique_zooms:
        count = int((zooms == z).sum())
        zoom_mass[z] = float(count) ** 0.35

    for z in unique_zooms:
        mask = zooms == z
        sub_w = sizes[mask] ** complexity_alpha
        sub_w = sub_w / sub_w.sum()
        weights[mask] = zoom_mass[z] * sub_w

    weights = weights / weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=num_samples,
        replacement=True,
    )
