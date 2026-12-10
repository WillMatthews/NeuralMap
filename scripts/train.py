"""Train the FSQ-quantized Neural Map Autoencoder on OSM tiles (z0-z9)."""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Dict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torchvision.utils as vutils
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset import ActiveTileDataset, build_balanced_sampler, make_train_val_indices
from src.losses import MapCompressionLoss, compute_psnr, compute_ssim
from src.manifest import build_manifest, load_manifest
from src.model import MapAutoencoder
from src.run_utils import generate_run_id, save_run_metadata


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.detach(), 1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate(
    model: MapAutoencoder,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    psnr_sum = 0.0
    ssim_sum = 0.0
    l1_sum = 0.0
    n_tiles = 0

    for imgs, zooms, _ in val_loader:
        bs = imgs.size(0)
        imgs = imgs.to(device, non_blocking=True)
        zooms = zooms.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            recon, _ = model(imgs, zooms)
        recon = recon.float().clamp(0.0, 1.0)
        psnr_sum += float(compute_psnr(recon, imgs)) * bs
        ssim_sum += float(compute_ssim(recon, imgs)) * bs
        l1_sum += float((recon - imgs).abs().mean()) * bs
        n_tiles += bs

    model.train()
    return {
        "psnr": psnr_sum / max(1, n_tiles),
        "ssim": ssim_sum / max(1, n_tiles),
        "l1": l1_sum / max(1, n_tiles),
    }


@torch.no_grad()
def log_comparison_grid(
    model: MapAutoencoder,
    sample_imgs: torch.Tensor,
    sample_zooms: torch.Tensor,
    writer: SummaryWriter,
    step: int,
    device: torch.device,
) -> None:
    model.eval()
    imgs = sample_imgs.to(device)
    zooms = sample_zooms.to(device)
    with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        recon, _ = model(imgs, zooms)
    recon = recon.float().clamp(0.0, 1.0)
    # Interleave ground truth and reconstruction pairs
    paired = torch.stack([imgs.cpu(), recon.cpu()], dim=1).reshape(-1, 3, imgs.size(2), imgs.size(3))
    grid = vutils.make_grid(paired, nrow=4, padding=2)
    writer.add_image("Val/GT_vs_Recon", grid, step)
    model.train()


def lr_schedule(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Neural Map Autoencoder")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    loss_cfg = train_cfg["loss"]
    paths_cfg = config["paths"]

    tiles_dir = Path(data_cfg["tiles_dir"])
    manifest_path = Path(data_cfg["manifest_path"])
    models_dir = Path(paths_cfg["models_dir"])
    logs_dir = Path(paths_cfg["logs_dir"])
    runs_dir = Path(paths_cfg["runs_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Load or build manifest
    if not manifest_path.exists():
        print("Manifest not found; building now...")
        manifest = build_manifest(tiles_dir, manifest_path, data_cfg["min_zoom"], data_cfg["max_zoom"])
    else:
        manifest = load_manifest(manifest_path)

    n_active = len(manifest["active_coords"])
    print(f"Loaded manifest: {n_active:,} active tiles across zooms {manifest['min_zoom']}..{manifest['max_zoom']}")

    # Train/Val datasets
    train_idx, val_idx = make_train_val_indices(
        manifest,
        val_per_zoom=train_cfg.get("val_per_zoom", 100),
        min_val_zoom=5,
        seed=42,
    )
    train_ds = ActiveTileDataset(tiles_dir, manifest, train_idx, tile_size=data_cfg["tile_size"])
    val_ds = ActiveTileDataset(tiles_dir, manifest, val_idx, tile_size=data_cfg["tile_size"])
    print(f"Split: {len(train_ds):,} train tiles | {len(val_ds):,} val tiles")

    # Fixed 8-tile visual preview batch (high-detail tiles across zooms)
    preview_indices = []
    val_sizes = val_ds.sizes
    for z in [5, 6, 7, 8, 9]:
        z_pos = [i for i, c in enumerate(val_ds.coords) if c[0] == z]
        if z_pos:
            # Pick highest-detail tile in this zoom
            best_pos = max(z_pos, key=lambda i: int(val_sizes[i]))
            preview_indices.append(best_pos)
    while len(preview_indices) < 8 and len(preview_indices) < len(val_ds):
        preview_indices.append(len(preview_indices))
    preview_imgs = torch.stack([val_ds[i][0] for i in preview_indices[:8]])
    preview_zooms = torch.tensor([val_ds[i][1] for i in preview_indices[:8]], dtype=torch.long)

    # Model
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

    enc_params = sum(p.numel() for p in model.encoder.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    bpt = model.bytes_per_active_tile()
    est_atlas_mb = (n_active * bpt + dec_params * 2 + manifest["tile_index"].numel() * 4) / 1e6
    print(
        f"Model: latent={model_cfg['latent_channels']}x{model_cfg['latent_spatial']}x{model_cfg['latent_spatial']} "
        f"@ {model_cfg['quant_bits']}-bit ({bpt} B/active tile)"
    )
    print(
        f"Params: encoder={enc_params/1e6:.2f}M, decoder={dec_params/1e6:.2f}M (fp16={dec_params*2/1e6:.1f} MB) | "
        f"Estimated full-globe atlas: {est_atlas_mb:.1f} MB"
    )

    ema_decay = float(train_cfg.get("ema_decay", 0.995))
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    loss_fn = MapCompressionLoss(
        l1_weight=float(loss_cfg["l1_weight"]),
        mse_weight=float(loss_cfg["mse_weight"]),
        ssim_weight=float(loss_cfg["ssim_weight"]),
        grad_weight=float(loss_cfg["grad_weight"]),
        border_weight=float(loss_cfg["border_weight"]),
    ).to(device)

    base_lr = float(train_cfg["learning_rate"])
    min_lr = float(train_cfg["min_lr"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(train_cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    total_steps = args.steps if args.steps is not None else int(train_cfg["total_steps"])
    warmup_steps = int(train_cfg["warmup_steps"])
    batch_size = int(train_cfg["batch_size"])
    grad_accum = int(train_cfg.get("grad_accum", 1))
    val_interval = int(train_cfg["val_interval"])
    log_interval = int(train_cfg["log_interval"])
    num_workers = int(train_cfg.get("num_workers", 6))

    start_step = 0
    best_psnr = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            ema_model.load_state_dict(ckpt["ema_state_dict"])
        else:
            ema_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        print(f"Resumed from {args.resume} at step {start_step} (best_psnr={best_psnr:.2f} dB)")

    run_id = generate_run_id()
    run_log_dir = logs_dir / run_id
    writer = SummaryWriter(log_dir=str(run_log_dir))
    save_run_metadata(
        run_id=run_id,
        config=config,
        runs_dir=runs_dir,
        additional_metadata={
            "device": str(device),
            "total_steps": total_steps,
            "est_atlas_mb": round(est_atlas_mb, 2),
            "bytes_per_active_tile": bpt,
            "encoder_params": enc_params,
            "decoder_params": dec_params,
        },
    )
    print(f"Run ID: {run_id} | Logs: {run_log_dir}")

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=max(2, num_workers // 2),
        pin_memory=True,
    )

    micro_steps_remaining = (total_steps - start_step) * grad_accum
    sampler = build_balanced_sampler(
        train_ds,
        num_samples=micro_steps_remaining * batch_size,
        complexity_alpha=float(train_cfg.get("complexity_alpha", 0.5)),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()
    running = {"loss": 0.0, "l1": 0.0, "ssim": 0.0, "grad": 0.0}
    running_n = 0

    data_iter = iter(train_loader)
    pbar = tqdm(range(start_step + 1, total_steps + 1), desc="Training", initial=start_step, total=total_steps)

    for step in pbar:
        lr = lr_schedule(step - 1, warmup_steps, total_steps, base_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            imgs, zooms, _ = next(data_iter)
            imgs = imgs.to(device, non_blocking=True)
            zooms = zooms.to(device, non_blocking=True)

            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                recon, _ = model(imgs, zooms)
                loss, metrics = loss_fn(recon, imgs)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()
            for k in running:
                running[k] += metrics[k]
            running_n += 1

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        # Warm up EMA decay gently early in training
        effective_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, effective_decay)

        if step % log_interval == 0 or step == 1:
            avg = {k: running[k] / max(1, running_n) for k in running}
            writer.add_scalar("Train/Loss", avg["loss"], step)
            writer.add_scalar("Train/L1", avg["l1"], step)
            writer.add_scalar("Train/SSIM", avg["ssim"], step)
            writer.add_scalar("Train/GradL1", avg["grad"], step)
            writer.add_scalar("Train/LR", lr, step)
            elapsed = time.time() - t_start
            tiles_sec = (step - start_step) * batch_size * grad_accum / max(1e-6, elapsed)
            pbar.set_postfix(loss=f"{avg['loss']:.4f}", l1=f"{avg['l1']:.4f}", ssim=f"{avg['ssim']:.3f}", tps=f"{tiles_sec:.0f}")
            running = {k: 0.0 for k in running}
            running_n = 0

        if step % val_interval == 0 or step == total_steps:
            val_metrics = evaluate(ema_model, val_loader, device)
            writer.add_scalar("Val/PSNR", val_metrics["psnr"], step)
            writer.add_scalar("Val/SSIM", val_metrics["ssim"], step)
            writer.add_scalar("Val/L1", val_metrics["l1"], step)
            log_comparison_grid(ema_model, preview_imgs, preview_zooms, writer, step, device)

            elapsed_min = (time.time() - t_start) / 60.0
            print(
                f"\n[Step {step}/{total_steps} | {elapsed_min:.1f}m] "
                f"Val PSNR: {val_metrics['psnr']:.2f} dB | SSIM: {val_metrics['ssim']:.4f} | L1: {val_metrics['l1']:.4f}",
                flush=True,
            )

            ckpt_payload = {
                "step": step,
                "run_id": run_id,
                "config": config,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "best_psnr": max(best_psnr, val_metrics["psnr"]),
            }
            torch.save(ckpt_payload, models_dir / "autoencoder_latest.pt")

            if val_metrics["psnr"] > best_psnr:
                best_psnr = val_metrics["psnr"]
                torch.save(ckpt_payload, models_dir / "autoencoder_best.pt")
                print(f"  -> New best autoencoder saved (PSNR: {best_psnr:.2f} dB)", flush=True)

    writer.close()
    print(f"\nTraining complete! Best Val PSNR: {best_psnr:.2f} dB")


if __name__ == "__main__":
    main()
