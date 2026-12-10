"""Download OSM tiles for training directly into data/tiles/{z}/{z}_{x}_{y}.png."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import requests
import yaml
from tqdm import tqdm

from src.data_utils import get_tile_url, get_tiles_in_region


def download_tile_direct(xtile: int, ytile: int, zoom: int, dest_path: Path, retry: int = 3) -> bool:
    """Download a single OSM tile directly to dest_path."""
    if dest_path.exists():
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = get_tile_url(xtile, ytile, zoom)
    for attempt in range(retry):
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": "MappyNeuralCodec/2.0"})
            resp.raise_for_status()
            tmp_path = dest_path.with_suffix(".tmp")
            tmp_path.write_bytes(resp.content)
            tmp_path.replace(dest_path)
            return True
        except Exception as exc:
            if attempt == retry - 1:
                print(f"Failed to download {zoom}/{xtile}/{ytile}: {exc}")
                return False
            time.sleep(0.5 * (attempt + 1))
    return False


def main() -> None:
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    region = config["region"]
    data_cfg = config["data"]
    min_lat, max_lat = region["min_lat"], region["max_lat"]
    min_lon, max_lon = region["min_lon"], region["max_lon"]
    min_zoom, max_zoom = data_cfg["min_zoom"], data_cfg["max_zoom"]
    tiles_dir = Path(data_cfg["tiles_dir"])
    num_tiles_per_zoom = data_cfg.get("num_tiles_per_zoom")

    is_full_globe = min_lat <= -90 and max_lat >= 90 and min_lon <= -180 and max_lon >= 180

    total = 0
    for zoom in range(min_zoom, max_zoom + 1):
        all_tiles = get_tiles_in_region(min_lat, max_lat, min_lon, max_lon, zoom)
        if not is_full_globe and num_tiles_per_zoom and len(all_tiles) > num_tiles_per_zoom:
            tiles = random.sample(all_tiles, num_tiles_per_zoom)
        else:
            tiles = all_tiles

        zoom_dir = tiles_dir / str(zoom)
        zoom_dir.mkdir(parents=True, exist_ok=True)
        missing = [(x, y) for x, y in tiles if not (zoom_dir / f"{zoom}_{x}_{y}.png").exists()]
        already = len(tiles) - len(missing)

        downloaded = 0
        for x, y in tqdm(missing, desc=f"Zoom {zoom} ({already} cached)"):
            if download_tile_direct(x, y, zoom, zoom_dir / f"{zoom}_{x}_{y}.png"):
                downloaded += 1
            time.sleep(0.21)

        total += already + downloaded
        print(f"Zoom {zoom}: {already + downloaded}/{len(tiles)} tiles available ({downloaded} new)")

    print(f"\nDone! Total tiles available: {total:,} in {tiles_dir}")


if __name__ == "__main__":
    main()
