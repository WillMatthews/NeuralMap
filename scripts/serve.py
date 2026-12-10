"""Interactive side-by-side web viewer comparing Ground Truth OSM tiles vs NeuralMapAtlas."""
from __future__ import annotations

import argparse
import io
import sys
import threading
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml
from flask import Flask, jsonify, render_template_string, send_file
from PIL import Image

from src.model import NeuralMapAtlas

app = Flask(__name__)

atlas: NeuralMapAtlas | None = None
atlas_meta: dict = {}
tiles_dir: Path = (project_root / "data/tiles").resolve()
atlas_path_global: Path = (project_root / "models/map_atlas.pt").resolve()
infer_lock = threading.Lock()


def load_atlas(atlas_path: Path) -> None:
    global atlas, atlas_meta
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading NeuralMapAtlas from {atlas_path} on {device}...")
    atlas, atlas_meta = NeuralMapAtlas.load(str(atlas_path), device=device, use_fp16=(device.type == "cuda"))
    sizes = atlas.size_breakdown_mb()
    # Warm up GPU kernels so the first browser request is instant
    _ = atlas.render_tile_uint8(0, 0, 0)
    print(
        f"Atlas ready! Total: {sizes['total_mb']:.1f} MB "
        f"(decoder={sizes['decoder_mb']:.1f} MB, latents={sizes['latents_mb']:.1f} MB, index={sizes['index_mb']:.1f} MB)"
    )


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
    <title>Mappy — Neural Map Atlas Viewer</title>
    <meta charset="utf-8">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        * { box-sizing: border-box; }
        body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #111; overflow: hidden; }
        #container { display: flex; width: 100vw; height: 100vh; }
        .pane { position: relative; width: 50%; height: 100%; }
        #gt-map { border-right: 2px solid #222; }
        .badge {
            position: absolute; top: 12px; z-index: 1000;
            padding: 6px 12px; border-radius: 6px;
            background: rgba(15, 23, 42, 0.85); color: #f8fafc;
            font-size: 13px; font-weight: 600; backdrop-filter: blur(4px);
        }
        #gt-badge { left: 54px; }
        #gen-badge { left: 54px; }
        .hud {
            position: absolute; bottom: 18px; left: 50%; transform: translateX(-50%);
            z-index: 1000; display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
            background: rgba(15, 23, 42, 0.9); color: #f8fafc;
            padding: 8px 14px; border-radius: 10px; font-size: 13px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.4);
        }
        .hud button {
            background: #334155; color: #f8fafc; border: none; border-radius: 6px;
            padding: 5px 10px; cursor: pointer; font-size: 12px;
        }
        .hud button:hover { background: #475569; }
        .stat { color: #94a3b8; font-variant-numeric: tabular-nums; }
        .stat strong { color: #38bdf8; }
    </style>
</head>
<body>
    <div id="container">
        <div class="pane" id="gt-map"><div class="badge" id="gt-badge">Ground Truth (OSM z0–z9)</div></div>
        <div class="pane" id="gen-map"><div class="badge" id="gen-badge">Neural Map Atlas ({{ size_mb }} MB)</div></div>
    </div>
    <div class="hud">
        <span class="stat">Zoom: <strong id="zoom-val">3</strong></span>
        <span class="stat">|</span>
        <button onclick="jump(20, 0, 2)">World</button>
        <button onclick="jump(51.507, -0.128, 9)">London</button>
        <button onclick="jump(40.713, -74.006, 9)">NYC</button>
        <button onclick="jump(35.68, 139.76, 9)">Tokyo</button>
        <button onclick="jump(46.8, 8.2, 8)">Alps</button>
        <button onclick="jump(-33.86, 151.21, 9)">Sydney</button>
    </div>
    <script>
        const maxZ = {{ max_zoom }};
        const gtMap = L.map('gt-map', { minZoom: 0, maxZoom: maxZ }).setView([20, 0], 2);
        const genMap = L.map('gen-map', { minZoom: 0, maxZoom: maxZ }).setView([20, 0], 2);

        L.tileLayer('/gt/{z}/{x}/{y}', { maxZoom: maxZ, noWrap: true }).addTo(gtMap);
        L.tileLayer('/tile/{z}/{x}/{y}', { maxZoom: maxZ, noWrap: true }).addTo(genMap);

        let syncing = false;
        function sync(src, dst) {
            if (syncing) return;
            syncing = true;
            dst.setView(src.getCenter(), src.getZoom(), { animate: false });
            document.getElementById('zoom-val').textContent = src.getZoom();
            syncing = false;
        }
        gtMap.on('move', () => sync(gtMap, genMap));
        genMap.on('move', () => sync(genMap, gtMap));
        gtMap.on('zoomend', () => sync(gtMap, genMap));
        genMap.on('zoomend', () => sync(genMap, gtMap));

        function jump(lat, lon, z) {
            syncing = true;
            gtMap.setView([lat, lon], z);
            genMap.setView([lat, lon], z);
            document.getElementById('zoom-val').textContent = z;
            syncing = false;
        }
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    assert atlas is not None
    sizes = atlas.size_breakdown_mb()
    return render_template_string(
        HTML_PAGE,
        size_mb=f"{sizes['total_mb']:.1f}",
        max_zoom=atlas.max_zoom,
    )


@app.route("/info")
def info():
    assert atlas is not None
    return jsonify(
        {
            "atlas_path": str(atlas_path_global),
            "size_breakdown_mb": atlas.size_breakdown_mb(),
            "min_zoom": atlas.min_zoom,
            "max_zoom": atlas.max_zoom,
            "metadata": atlas_meta,
        }
    )


@app.route("/gt/<int:z>/<int:x>/<int:y>")
def get_gt_tile(z: int, x: int, y: int):
    """Serve ground-truth OSM tile from local data/tiles."""
    path = (tiles_dir / str(z) / f"{z}_{x}_{y}.png").resolve()
    if path.exists():
        return send_file(str(path), mimetype="image/png")
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (170, 211, 223)).save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.route("/tile/<int:z>/<int:x>/<int:y>")
def get_generated_tile(z: int, x: int, y: int):
    """Decode and serve a tile on-the-fly from NeuralMapAtlas."""
    assert atlas is not None
    t0 = time.perf_counter()
    with infer_lock:
        arr = atlas.render_tile_uint8(z, x, y).numpy()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    buf.seek(0)
    resp = send_file(buf, mimetype="image/png")
    resp.headers["X-Inference-Ms"] = f"{dt_ms:.2f}"
    return resp


def main() -> None:
    global tiles_dir, atlas_path_global
    parser = argparse.ArgumentParser(description="Serve NeuralMapAtlas interactive viewer")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--atlas", type=str, default=None)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    tiles_dir = Path(config["data"]["tiles_dir"]).resolve()
    atlas_path_global = Path(args.atlas or config["paths"]["atlas_path"]).resolve()
    if not atlas_path_global.exists():
        raise FileNotFoundError(f"Atlas not found at {atlas_path_global}. Run `task encode` first.")

    load_atlas(atlas_path_global)
    print(f"Viewer running at http://localhost:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
