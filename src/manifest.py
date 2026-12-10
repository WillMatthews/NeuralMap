"""Build and load a compact manifest indexing all OSM tiles (solid vs active)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def zoom_offset(z: int) -> int:
    """Flat index offset for zoom level z in quadtree order (sum_{k=0}^{z-1} 4^k)."""
    return (4**z - 1) // 3


def total_tiles_up_to(max_zoom: int) -> int:
    """Total number of tiles across zooms 0..max_zoom."""
    return (4 ** (max_zoom + 1) - 1) // 3


def tile_flat_index(z: int, x: int, y: int) -> int:
    """Convert (z, x, y) to a unique flat integer index."""
    return zoom_offset(z) + y * (1 << z) + x


def _inspect_tile(args: Tuple[int, int, int, str]) -> Tuple[int, int, int, int, Tuple[int, int, int] | None]:
    """Check file size and whether a small tile is 100% solid single color."""
    z, x, y, path_str = args
    try:
        size = os.path.getsize(path_str)
    except OSError:
        return z, x, y, -1, None

    # Solid OSM 256x256 PNGs are ~103 bytes; check anything <= 512B to be exact
    if size <= 512:
        try:
            arr = np.asarray(Image.open(path_str).convert("RGB"))
            c0 = arr[0, 0]
            if np.all(arr == c0):
                return z, x, y, size, (int(c0[0]), int(c0[1]), int(c0[2]))
        except Exception:
            return z, x, y, -1, None

    return z, x, y, size, None


def build_manifest(
    tiles_dir: str | Path,
    output_path: str | Path,
    min_zoom: int = 0,
    max_zoom: int = 9,
    num_workers: int = 12,
) -> Dict:
    """
    Scan tiles_dir for zooms [min_zoom, max_zoom] and build a compact manifest.

    In the manifest:
    - tile_index: int32 tensor of length total_tiles_up_to(max_zoom)
        * >= 0: index into active_coords (non-solid tiles requiring neural encoding)
        * <  0: -(palette_idx + 1), referencing solid_palette[palette_idx] (RGB uint8)
        * -1_000_000: missing tile
    - solid_palette: uint8 tensor of shape (num_solid_colors, 3)
    - active_coords: int32 tensor of shape (num_active, 3) -> (z, x, y)
    - active_sizes: int32 tensor of shape (num_active,) -> PNG byte size (complexity proxy)
    """
    tiles_dir = Path(tiles_dir)
    output_path = Path(output_path)
    n_total = total_tiles_up_to(max_zoom)

    MISSING_SENTINEL = -1_000_000
    tile_index = np.full(n_total, MISSING_SENTINEL, dtype=np.int32)

    palette_to_id: Dict[Tuple[int, int, int], int] = {}
    solid_palette: List[Tuple[int, int, int]] = []
    active_coords: List[Tuple[int, int, int]] = []
    active_sizes: List[int] = []

    zoom_stats: Dict[int, Dict[str, int]] = {}

    for z in range(min_zoom, max_zoom + 1):
        z_dir = tiles_dir / str(z)
        dim = 1 << z
        tasks = [
            (z, x, y, str(z_dir / f"{z}_{x}_{y}.png"))
            for y in range(dim)
            for x in range(dim)
        ]

        n_solid = 0
        n_active = 0
        n_missing = 0

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            iterator = pool.map(_inspect_tile, tasks, chunksize=256)
            if len(tasks) >= 1024:
                iterator = tqdm(iterator, total=len(tasks), desc=f"Scanning z={z}", leave=False)
            for tz, tx, ty, fsize, solid_rgb in iterator:
                flat_idx = tile_flat_index(tz, tx, ty)
                if fsize < 0:
                    n_missing += 1
                    continue
                if solid_rgb is not None:
                    pid = palette_to_id.get(solid_rgb)
                    if pid is None:
                        pid = len(solid_palette)
                        palette_to_id[solid_rgb] = pid
                        solid_palette.append(solid_rgb)
                    tile_index[flat_idx] = -(pid + 1)
                    n_solid += 1
                else:
                    aid = len(active_coords)
                    active_coords.append((tz, tx, ty))
                    active_sizes.append(fsize)
                    tile_index[flat_idx] = aid
                    n_active += 1

        zoom_stats[z] = {
            "total": dim * dim,
            "active": n_active,
            "solid": n_solid,
            "missing": n_missing,
        }
        print(
            f"z={z}: total={dim*dim:6d} | active={n_active:6d} ({100*n_active/(dim*dim):5.1f}%) | "
            f"solid={n_solid:6d} | missing={n_missing}"
        )

    manifest = {
        "min_zoom": min_zoom,
        "max_zoom": max_zoom,
        "missing_sentinel": MISSING_SENTINEL,
        "tile_index": torch.from_numpy(tile_index),
        "solid_palette": torch.tensor(solid_palette, dtype=torch.uint8) if solid_palette else torch.zeros((0, 3), dtype=torch.uint8),
        "active_coords": torch.tensor(active_coords, dtype=torch.int32),
        "active_sizes": torch.tensor(active_sizes, dtype=torch.int32),
        "zoom_stats": zoom_stats,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(manifest, output_path)
    print(
        f"\nSaved manifest to {output_path}: "
        f"{len(active_coords):,} active tiles, {len(solid_palette)} unique solid colors."
    )
    return manifest


def load_manifest(manifest_path: str | Path) -> Dict:
    """Load precomputed tile manifest."""
    return torch.load(manifest_path, map_location="cpu", weights_only=False)
