"""Encode all active OSM tiles (z0-z9) into a single self-contained NeuralMapAtlas (.pt)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import ActiveTileDataset
from src.losses import MapCompressionLoss, compute_psnr
from src.manifest import load_manifest
from src.model import MapAutoencoder, NeuralMapAtlas


def refine_low_zoom_latents(
    model: MapAutoencoder,
    dataset: ActiveTileDataset,
    packed_latents: torch.Tensor,
    max_refine_zoom: int,
    steps: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Directly optimize continuous pre-quantization latents for low-zoom tiles (z0..max_refine_zoom)
    holding the decoder fixed. Takes ~15-30s for z0-z4 (~246 tiles) and sharpens the world overview.
    """
    coords = dataset.coords
    low_indices = [i for i in range(len(coords)) if int(coords[i, 0]) <= max_refine_zoom]
    if not low_indices or steps <= 0:
        return packed_latents

    print(f"Refining {len(low_indices)} low-zoom tiles (z <= {max_refine_zoom}) for {steps} steps...")
    model.eval()
    for p in model.decoder.parameters():
        p.requires_grad_(False)

    loss_fn = MapCompressionLoss().to(device)
    batch_size = 16
    t0 = time.time()

    for start in tqdm(range(0, len(low_indices), batch_size), desc=f"Refining z<= {max_refine_zoom}"):
        chunk = low_indices[start : start + batch_size]
        imgs = torch.stack([dataset[i][0] for i in chunk]).to(device)
        zooms = torch.tensor([dataset[i][1] for i in chunk], dtype=torch.long, device=device)
        active_ids = [dataset[i][2] for i in chunk]

        with torch.no_grad():
            z_init = model.encoder(imgs, zooms).float()
            q_init, _ = model.quantizer(z_init)
            before_psnr = float(compute_psnr(model.decoder(q_init, zooms).clamp(0, 1), imgs))

        z_param = z_init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([z_param], lr=0.05)

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                q_ste, _ = model.quantizer(z_param)
                recon = model.decoder(q_ste, zooms)
                loss, _ = loss_fn(recon, imgs)
            loss.backward()
            opt.step()

        with torch.no_grad():
            q_ste, q_int = model.quantizer(z_param)
            after_psnr = float(compute_psnr(model.decoder(q_ste, zooms).clamp(0, 1), imgs))
            if after_psnr > before_psnr:
                packed_chunk = model.quantizer.pack(q_int).cpu()
                for j, aid in enumerate(active_ids):
                    packed_latents[aid] = packed_chunk[j]

    print(f"Low-zoom refinement finished in {time.time() - t0:.1f}s")
    return packed_latents


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode full globe into NeuralMapAtlas (.pt)")
    parser.add_argument("--checkpoint", type=str, default="models/autoencoder_best.pt")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--refine-max-zoom", type=int, default=4, help="Optimize latents directly up to this zoom (-1 to disable)")
    parser.add_argument("--refine-steps", type=int, default=80)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    data_cfg = config["data"]
    model_cfg = config["model"]

    output_path = Path(args.output or config["paths"]["atlas_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(data_cfg["manifest_path"])
    dataset = ActiveTileDataset(data_cfg["tiles_dir"], manifest, tile_size=data_cfg["tile_size"])
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = MapAutoencoder(
        tile_size=data_cfg["tile_size"],
        latent_spatial=model_cfg["latent_spatial"],
        latent_channels=model_cfg["latent_channels"],
        quant_bits=model_cfg["quant_bits"],
        base_channels=model_cfg["base_channels"],
        blocks_per_stage=model_cfg["blocks_per_stage"],
        max_zoom=data_cfg["max_zoom"],
        zoom_dim=model_cfg.get("zoom_dim", 64),
    ).to(device)

    state_key = "ema_state_dict" if "ema_state_dict" in ckpt else "model_state_dict"
    model.load_state_dict(ckpt[state_key])
    model.eval()
    print(f"Loaded {state_key} from {args.checkpoint} (step {ckpt.get('step', '?')})")

    n_active = len(dataset)
    bpt = model.bytes_per_active_tile()
    packed_latents = torch.empty((n_active, bpt), dtype=torch.uint8)

    t0 = time.time()
    with torch.no_grad():
        for imgs, zooms, active_ids in tqdm(loader, desc="Encoding globe"):
            imgs = imgs.to(device, non_blocking=True)
            zooms = zooms.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                packed = model.encode_packed(imgs, zooms)
            packed_latents[active_ids] = packed.cpu()

    enc_time = time.time() - t0
    print(f"Encoded {n_active:,} active tiles in {enc_time:.1f}s ({n_active/enc_time:.0f} tiles/s)")

    if args.refine_max_zoom >= 0 and args.refine_steps > 0:
        packed_latents = refine_low_zoom_latents(
            model, dataset, packed_latents, args.refine_max_zoom, args.refine_steps, device
        )

    atlas = NeuralMapAtlas(
        decoder=model.decoder.cpu(),
        quant_bits=model_cfg["quant_bits"],
        tile_index=manifest["tile_index"],
        solid_palette=manifest["solid_palette"],
        packed_latents=packed_latents,
        min_zoom=manifest["min_zoom"],
        max_zoom=manifest["max_zoom"],
        missing_sentinel=manifest["missing_sentinel"],
    )

    sizes = atlas.size_breakdown_mb()
    atlas.save(
        str(output_path),
        metadata={
            "source_checkpoint": args.checkpoint,
            "run_id": ckpt.get("run_id"),
            "train_step": ckpt.get("step"),
            "val_metrics": ckpt.get("val_metrics"),
            "size_breakdown_mb": sizes,
        },
    )

    file_mb = output_path.stat().st_size / 1e6
    raw_rgb_mb = len(manifest["tile_index"]) * 256 * 256 * 3 / 1e6
    print(f"\nSaved NeuralMapAtlas to {output_path} ({file_mb:.2f} MB on disk)")
    print(
        f"  Decoder (fp16): {sizes['decoder_mb']:.2f} MB\n"
        f"  Tile Index:     {sizes['index_mb']:.2f} MB\n"
        f"  Latents:        {sizes['latents_mb']:.2f} MB\n"
        f"  Total tensors:  {sizes['total_mb']:.2f} MB\n"
        f"  Compression vs raw RGB ({raw_rgb_mb/1e3:.1f} GB): {raw_rgb_mb / file_mb:.0f}x"
    )


if __name__ == "__main__":
    main()
