# Mappy — Neural Map Compression Model

Compresses the entire OpenStreetMap world map (zooms 0–9, **349,525 tiles / 68.7 GB raw RGB / 891 MB PNGs**) into a single self-contained PyTorch model (`models/map_atlas.pt`) that decodes map tiles on the fly in ~6 ms/tile.

## Architecture (`NeuralMapAtlas`)

Instead of a single coordinate MLP trying to memorize 22.9 billion pixels, Mappy uses a **Finite Scalar Quantized (FSQ) Spatial Autoencoder**:

1. **Manifest & Solid-Tile Deduplication** ([src/manifest.py](src/manifest.py)): Indexes all 349,525 tiles in quadtree order (`tile_index`: 1.4 MB). Exact single-color ocean/ice/land tiles (71.5% of the planet) resolve in <0.1 ms via a 5-color palette; the remaining **99,559 active tiles** are neurally encoded.
2. **FSQ Spatial Autoencoder** ([src/model.py](src/model.py)):
   - `MapEncoder` compresses each `256×256×3` tile (conditioned on zoom `z` via FiLM) into a `4×32×32` spatial latent quantized to **4-bit FSQ** (16 levels, packed 2 values/byte = **2,048 bytes per active tile**).
   - `MapDecoder` (3.6M params, **7.2 MB in fp16**) uses ICNR-initialized `PixelShuffle` upsampling + residual blocks + 7×7 ConvNeXt bottleneck blocks to reconstruct crisp `256×256` RGB tiles without checkerboard artifacts.
   - Trained with composite **L1 + MSE + Gaussian SSIM + Multi-Scale Gradient L1 + Border L1** loss ([src/losses.py](src/losses.py)) + EMA weights + zoom/complexity-balanced sampling.
3. **Self-Contained Deployment Atlas** (`models/map_atlas.pt`): Packages the fp16 `MapDecoder`, quadtree index, solid palette, and packed `uint8` latents into a single `.pt` file.

## Measured Results (RTX 2060 Super, 8 GB VRAM)

| Metric | Result |
|---|---|
| **Full-globe atlas size (z0–z9)** | **212.5 MB** (Decoder 7.2 MB + Latents 203.9 MB + Index 1.4 MB) |
| **Compression ratio** | **323×** vs raw RGB (68.7 GB), **4.2×** vs PNGs (891 MB) |
| **Active-tile Mean PSNR / SSIM** | **37.41 dB** / **0.9486** (z0–z3: 37.8–41.2 dB / 0.975–0.984) |
| **Decode latency (GPU, fp16)** | **5.9 ms / tile** (~168 tiles/sec) |
| **Training time (4,000 steps)** | ~24 minutes on RTX 2060 Super |

## Quick Start

Requires Python 3.12+, [uv](https://github.com/astral-sh/uv), and [Task](https://taskfile.dev/) (optional).

```bash
# 1. Install dependencies
task setup

# 2. Download OSM tiles (if not already present in data/tiles/)
task download

# 3. Build tile manifest (data/manifest.pt)
task manifest

# 4. Train autoencoder on GPU
task train

# 5. Encode full globe into models/map_atlas.pt
task encode

# 6. Evaluate metrics & save side-by-side PNG strips in models/eval/
task evaluate

# 7. Launch interactive side-by-side map viewer at http://localhost:5000
task serve
```

## Scaling Model Size Down

Edit the `model:` section in [config.yaml](config.yaml) and re-run `task train && task encode`:

| Tier | Config (`latent_spatial`, `latent_channels`, `quant_bits`) | Bytes / Active Tile | Approx. Globe Atlas Size |
|---|---|---|---|
| **Large (default)** | `32, 4, 4` | 2,048 B | ~213 MB |
| **Medium** | `32, 2, 4` | 1,024 B | ~110 MB |
| **Small** | `16, 4, 4` | 512 B | ~60 MB |
| **Tiny** | `16, 2, 4` | 256 B | ~34 MB |

## Project Structure

```
mappy/
├── config.yaml                # Model, training, and data configuration
├── Taskfile.yml               # Task runner commands
├── src/
│   ├── manifest.py            # Quadtree tile scanner & solid-tile deduplication
│   ├── dataset.py             # Fast tile-level dataset & balanced sampler
│   ├── model.py               # FSQQuantizer, MapAutoencoder, NeuralMapAtlas
│   ├── losses.py              # L1 + MSE + SSIM + multi-scale gradient + border loss
│   ├── data_utils.py          # OSM tile coordinate helpers
│   └── run_utils.py           # Experiment run IDs & JSON metadata
└── scripts/
    ├── download_tiles.py      # Download OSM tiles directly into data/tiles/
    ├── train.py               # GPU training loop with AMP, EMA, TensorBoard
    ├── encode_atlas.py        # Encode globe into single models/map_atlas.pt
    ├── evaluate.py            # Per-zoom metrics & side-by-side comparison PNGs
    └── serve.py               # Synced side-by-side Leaflet web viewer
```

## License

Training tiles come from OpenStreetMap (ODbL). Please respect OSM's tile usage policy when downloading.
