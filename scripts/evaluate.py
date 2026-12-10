"""Evaluate a packaged NeuralMapAtlas across all zoom levels and save visual comparisons."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.losses import compute_psnr, compute_ssim
from src.manifest import load_manifest
from src.model import NeuralMapAtlas


def load_gt_tensor(tiles_dir: Path, z: int, x: int, y: int) -> torch.Tensor:
    path = tiles_dir / str(z) / f"{z}_{x}_{y}.png"
    with Image.open(path) as img:
        arr = np.array(img.convert("RGB"), dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def save_comparison_strip(
    gt_imgs: List[torch.Tensor],
    pred_imgs: List[torch.Tensor],
    labels: List[str],
    out_path: Path,
) -> None:
    """Save a vertical strip of [Ground Truth | Neural Atlas | 4x Amplified Error] rows."""
    pad = 4
    header = 22
    h = w = 256
    rows = len(gt_imgs)
    canvas = Image.new("RGB", (w * 3 + pad * 4, rows * (h + header + pad) + pad), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for r, (gt, pred, label) in enumerate(zip(gt_imgs, pred_imgs, labels)):
        y0 = pad + r * (h + header + pad)
        err = ((gt - pred).abs() * 4.0).clamp(0.0, 1.0)

        gt_pil = Image.fromarray((gt.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        pr_pil = Image.fromarray((pred.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        er_pil = Image.fromarray((err.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))

        draw.text((pad, y0 + 4), f"{label}  [GT | Neural Atlas | 4x Error]", fill=(235, 235, 240))
        canvas.paste(gt_pil, (pad, y0 + header))
        canvas.paste(pr_pil, (pad * 2 + w, y0 + header))
        canvas.paste(er_pil, (pad * 3 + w * 2, y0 + header))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NeuralMapAtlas quality and speed")
    parser.add_argument("--atlas", type=str, default="models/map_atlas.pt")
    parser.add_argument("--manifest", type=str, default="data/manifest.pt")
    parser.add_argument("--tiles-dir", type=str, default="data/tiles")
    parser.add_argument("--samples-per-zoom", type=int, default=200)
    parser.add_argument("--out-dir", type=str, default="models/eval")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    atlas, meta = NeuralMapAtlas.load(args.atlas, device=device, use_fp16=(device.type == "cuda"))
    manifest = load_manifest(args.manifest)
    tiles_dir = Path(args.tiles_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    coords_all = manifest["active_coords"].numpy()
    sizes_all = manifest["active_sizes"].numpy()
    rng = np.random.default_rng(123)

    results: Dict[str, Dict] = {}
    all_psnr: List[float] = []
    all_ssim: List[float] = []

    vis_gt, vis_pred, vis_labels = [], [], []

    print(f"Evaluating {args.atlas} ({Path(args.atlas).stat().st_size / 1e6:.2f} MB) on {device}:\n")
    print(f"{'Zoom':>4} | {'Checked':>7} | {'Mean PSNR':>9} | {'Med PSNR':>8} | {'P10 PSNR':>8} | {'Mean SSIM':>9} | {'Mean L1':>7}")
    print("-" * 72)

    for z in range(manifest["min_zoom"], manifest["max_zoom"] + 1):
        z_mask = np.where(coords_all[:, 0] == z)[0]
        if len(z_mask) == 0:
            continue

        if len(z_mask) <= args.samples_per_zoom:
            chosen = z_mask
        else:
            chosen = rng.choice(z_mask, size=args.samples_per_zoom, replace=False)

        chosen_coords = [(int(coords_all[i, 0]), int(coords_all[i, 1]), int(coords_all[i, 2])) for i in chosen]

        psnrs, ssims, l1s = [], [], []
        batch_sz = 32
        for s in range(0, len(chosen_coords), batch_sz):
            sub_coords = chosen_coords[s : s + batch_sz]
            preds = atlas.render_batch_float(sub_coords)
            gts = torch.stack([load_gt_tensor(tiles_dir, *c) for c in sub_coords])
            for j in range(len(sub_coords)):
                p = float(compute_psnr(preds[j : j + 1], gts[j : j + 1]))
                sm = float(compute_ssim(preds[j : j + 1], gts[j : j + 1]))
                l1 = float((preds[j] - gts[j]).abs().mean())
                psnrs.append(p)
                ssims.append(sm)
                l1s.append(l1)

        all_psnr.extend(psnrs)
        all_ssim.extend(ssims)
        z_res = {
            "checked": len(psnrs),
            "mean_psnr": float(np.mean(psnrs)),
            "median_psnr": float(np.median(psnrs)),
            "p10_psnr": float(np.percentile(psnrs, 10)),
            "mean_ssim": float(np.mean(ssims)),
            "mean_l1": float(np.mean(l1s)),
        }
        results[f"z{z}"] = z_res
        print(
            f"z={z:2d} | {z_res['checked']:7d} | {z_res['mean_psnr']:7.2f}dB | "
            f"{z_res['median_psnr']:6.2f}dB | {z_res['p10_psnr']:6.2f}dB | "
            f"{z_res['mean_ssim']:9.4f} | {z_res['mean_l1']:7.4f}"
        )

        # Pick 1 high-detail tile from key zooms for visual comparison strip
        if z in (0, 2, 4, 6, 8, 9):
            rich_idx = int(z_mask[np.argmax(sizes_all[z_mask])])
            c = (int(coords_all[rich_idx, 0]), int(coords_all[rich_idx, 1]), int(coords_all[rich_idx, 2]))
            pred1 = atlas.render_batch_float([c])[0]
            gt1 = load_gt_tensor(tiles_dir, *c)
            p1 = float(compute_psnr(pred1.unsqueeze(0), gt1.unsqueeze(0)))
            s1 = float(compute_ssim(pred1.unsqueeze(0), gt1.unsqueeze(0)))
            vis_gt.append(gt1)
            vis_pred.append(pred1)
            vis_labels.append(f"z={c[0]} x={c[1]} y={c[2]} | PSNR={p1:.2f}dB SSIM={s1:.4f}")

    # Benchmark single-tile inference latency
    sample_c = (int(coords_all[-1, 0]), int(coords_all[-1, 1]), int(coords_all[-1, 2]))
    for _ in range(10):
        _ = atlas.render_tile_uint8(*sample_c)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    n_bench = 100
    for _ in range(n_bench):
        _ = atlas.render_tile_uint8(*sample_c)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_tile = (time.time() - t0) / n_bench * 1000.0

    summary = {
        "atlas_path": args.atlas,
        "atlas_file_mb": round(Path(args.atlas).stat().st_size / 1e6, 2),
        "size_breakdown_mb": atlas.size_breakdown_mb(),
        "overall_active_mean_psnr": round(float(np.mean(all_psnr)), 2),
        "overall_active_mean_ssim": round(float(np.mean(all_ssim)), 4),
        "single_tile_latency_ms": round(ms_per_tile, 2),
        "per_zoom": results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    save_comparison_strip(vis_gt, vis_pred, vis_labels, out_dir / "comparison_strip.png")

    print("-" * 72)
    print(
        f"Overall active tiles: PSNR={summary['overall_active_mean_psnr']:.2f} dB | "
        f"SSIM={summary['overall_active_mean_ssim']:.4f} | "
        f"Latency={ms_per_tile:.2f} ms/tile ({1000.0/ms_per_tile:.0f} tiles/s)"
    )
    print(f"Saved metrics to {out_dir / 'metrics.json'} and visual strip to {out_dir / 'comparison_strip.png'}")


if __name__ == "__main__":
    main()
