"""Neural Map Codec & Atlas: FSQ-quantized spatial autoencoder + compact globe deployment model."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.manifest import tile_flat_index


def _icnr_init(tensor: torch.Tensor, scale: int = 2) -> None:
    """ICNR initialization for PixelShuffle convolutions to prevent checkerboard artifacts."""
    out_c, in_c, kh, kw = tensor.shape
    sub_c = out_c // (scale * scale)
    kernel = torch.empty((sub_c, in_c, kh, kw), device=tensor.device, dtype=tensor.dtype)
    nn.init.kaiming_normal_(kernel, nonlinearity="relu")
    kernel = kernel.repeat_interleave(scale * scale, dim=0)
    with torch.no_grad():
        tensor.copy_(kernel)


class FSQQuantizer(nn.Module):
    """
    Finite Scalar Quantization (straight-through) with exact bit-packing to uint8.

    Supports bits in {2, 4, 8}:
      - 8-bit: 256 levels, 1 byte per latent value
      - 4-bit:  16 levels, 0.5 byte per latent value (2 values packed per uint8)
      - 2-bit:   4 levels, 0.25 byte per latent value (4 values packed per uint8)
    """

    def __init__(self, bits: int = 4):
        super().__init__()
        if bits not in (2, 4, 8):
            raise ValueError(f"Unsupported quant_bits={bits}; choose from (2, 4, 8)")
        self.bits = bits
        self.levels = 1 << bits

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize continuous latent z -> (q_ste in [-1, 1], q_int in [0, L-1] uint8)."""
        z_f = z.float()
        q_cont = torch.tanh(z_f)  # (-1, 1)
        u = (q_cont * 0.5 + 0.5) * (self.levels - 1)
        q_int = torch.round(u).clamp(0, self.levels - 1)
        q_hard = (q_int / (self.levels - 1)) * 2.0 - 1.0
        q_ste = q_cont + (q_hard - q_cont).detach()
        return q_ste.to(z.dtype), q_int.to(torch.uint8)

    def dequantize(self, q_int: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Convert uint8 integer indices in [0, L-1] back to [-1, 1] floats."""
        return (q_int.to(dtype) / float(self.levels - 1)) * 2.0 - 1.0

    def pack(self, q_int: torch.Tensor) -> torch.Tensor:
        """Pack uint8 tensor (B, C, H, W) into compact uint8 (B, packed_bytes)."""
        b = q_int.shape[0]
        flat = q_int.reshape(b, -1).contiguous()
        if self.bits == 8:
            return flat
        if self.bits == 4:
            if flat.shape[1] % 2 != 0:
                raise ValueError("Latent element count must be divisible by 2 for 4-bit packing")
            hi = flat[:, 0::2] << 4
            lo = flat[:, 1::2] & 0x0F
            return (hi | lo).contiguous()
        # 2-bit
        if flat.shape[1] % 4 != 0:
            raise ValueError("Latent element count must be divisible by 4 for 2-bit packing")
        b0 = flat[:, 0::4] << 6
        b1 = (flat[:, 1::4] & 0x03) << 4
        b2 = (flat[:, 2::4] & 0x03) << 2
        b3 = flat[:, 3::4] & 0x03
        return (b0 | b1 | b2 | b3).contiguous()

    def unpack(self, packed: torch.Tensor, shape: Tuple[int, int, int]) -> torch.Tensor:
        """Unpack compact uint8 (B, packed_bytes) back to uint8 (B, C, H, W)."""
        b = packed.shape[0]
        c, h, w = shape
        if self.bits == 8:
            return packed.view(b, c, h, w)
        if self.bits == 4:
            hi = (packed >> 4) & 0x0F
            lo = packed & 0x0F
            flat = torch.stack([hi, lo], dim=-1).reshape(b, c, h, w)
            return flat
        # 2-bit
        v0 = (packed >> 6) & 0x03
        v1 = (packed >> 4) & 0x03
        v2 = (packed >> 2) & 0x03
        v3 = packed & 0x03
        return torch.stack([v0, v1, v2, v3], dim=-1).reshape(b, c, h, w)

    def packed_bytes_per_tile(self, c: int, h: int, w: int) -> int:
        return (c * h * w * self.bits) // 8


def _num_groups(channels: int) -> int:
    for g in (16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Residual conv block with FiLM zoom conditioning."""

    def __init__(self, channels: int, zoom_dim: int = 64):
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.zoom_proj = nn.Linear(zoom_dim, channels * 2)
        nn.init.zeros_(self.zoom_proj.weight)
        nn.init.zeros_(self.zoom_proj.bias)

        self.norm2 = nn.GroupNorm(_num_groups(channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, zoom_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.zoom_proj(zoom_emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return x + h


class LargeKernelBlock(nn.Module):
    """ConvNeXt-style 7x7 depthwise block at latent resolution for wide cartographic context."""

    def __init__(self, channels: int):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels, padding_mode="replicate")
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + h


class DownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, zoom_dim: int, num_blocks: int = 2):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList([ResBlock(out_ch, zoom_dim) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, zoom_emb: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        for blk in self.blocks:
            x = blk(x, zoom_emb)
        return x


class UpStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, zoom_dim: int, num_blocks: int = 2):
        super().__init__()
        self.up_conv = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1)
        _icnr_init(self.up_conv.weight, scale=2)
        nn.init.zeros_(self.up_conv.bias)
        self.shuffle = nn.PixelShuffle(2)
        self.blocks = nn.ModuleList([ResBlock(out_ch, zoom_dim) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, zoom_emb: torch.Tensor) -> torch.Tensor:
        x = self.shuffle(self.up_conv(x))
        for blk in self.blocks:
            x = blk(x, zoom_emb)
        return x


def _stage_channels(base_channels: int, num_stages: int) -> List[int]:
    """Channel progression: lightweight at 256x256 for speed/VRAM, wide at lower spatial res."""
    mults = [1, 2, 4, 8, 8, 8]
    return [min(base_channels * mults[i], 256) for i in range(num_stages + 1)]


class MapEncoder(nn.Module):
    """Encodes a 256x256 RGB tile + zoom level into a spatial latent (C_lat, H_lat, W_lat)."""

    def __init__(
        self,
        tile_size: int = 256,
        latent_spatial: int = 32,
        latent_channels: int = 4,
        base_channels: int = 64,
        blocks_per_stage: int = 2,
        max_zoom: int = 9,
        zoom_dim: int = 64,
    ):
        super().__init__()
        ratio = tile_size // latent_spatial
        if ratio < 2 or (ratio & (ratio - 1)) != 0:
            raise ValueError(f"tile_size/latent_spatial must be a power of 2 >= 2, got {ratio}")
        num_stages = int(math.log2(ratio))
        ch = _stage_channels(base_channels, num_stages)

        self.zoom_embed = nn.Sequential(
            nn.Embedding(max_zoom + 2, zoom_dim),
            nn.Linear(zoom_dim, zoom_dim),
            nn.SiLU(),
        )
        self.stem = nn.Conv2d(3, ch[0], 3, padding=1, padding_mode="replicate")
        self.stem_block = ResBlock(ch[0], zoom_dim)
        self.stages = nn.ModuleList(
            [DownStage(ch[i], ch[i + 1], zoom_dim, num_blocks=blocks_per_stage) for i in range(num_stages)]
        )
        self.mid = nn.Sequential(LargeKernelBlock(ch[-1]), LargeKernelBlock(ch[-1]))
        self.to_latent = nn.Sequential(
            nn.GroupNorm(_num_groups(ch[-1]), ch[-1]),
            nn.SiLU(),
            nn.Conv2d(ch[-1], latent_channels, 3, padding=1, padding_mode="replicate"),
        )

    def forward(self, x: torch.Tensor, zoom: torch.Tensor) -> torch.Tensor:
        z_emb = self.zoom_embed(zoom)
        h = self.stem_block(self.stem(x), z_emb)
        for stage in self.stages:
            h = stage(h, z_emb)
        h = self.mid(h)
        return self.to_latent(h)


class MapDecoder(nn.Module):
    """Decodes a quantized spatial latent (C_lat, H_lat, W_lat) + zoom level into a 256x256 RGB tile."""

    def __init__(
        self,
        tile_size: int = 256,
        latent_spatial: int = 32,
        latent_channels: int = 4,
        base_channels: int = 64,
        blocks_per_stage: int = 2,
        max_zoom: int = 9,
        zoom_dim: int = 64,
    ):
        super().__init__()
        ratio = tile_size // latent_spatial
        num_stages = int(math.log2(ratio))
        ch = _stage_channels(base_channels, num_stages)
        ch_rev = list(reversed(ch))

        self.tile_size = tile_size
        self.latent_spatial = latent_spatial
        self.latent_channels = latent_channels
        self.base_channels = base_channels
        self.blocks_per_stage = blocks_per_stage
        self.max_zoom = max_zoom
        self.zoom_dim = zoom_dim

        self.zoom_embed = nn.Sequential(
            nn.Embedding(max_zoom + 2, zoom_dim),
            nn.Linear(zoom_dim, zoom_dim),
            nn.SiLU(),
        )
        self.from_latent = nn.Conv2d(latent_channels, ch_rev[0], 3, padding=1, padding_mode="replicate")
        self.mid = nn.Sequential(
            LargeKernelBlock(ch_rev[0]),
            LargeKernelBlock(ch_rev[0]),
            LargeKernelBlock(ch_rev[0]),
        )
        self.stages = nn.ModuleList(
            [
                UpStage(
                    ch_rev[i],
                    ch_rev[i + 1],
                    zoom_dim,
                    num_blocks=1 if i == num_stages - 1 else blocks_per_stage,
                )
                for i in range(num_stages)
            ]
        )
        self.head = nn.Sequential(
            nn.GroupNorm(_num_groups(ch_rev[-1]), ch_rev[-1]),
            nn.SiLU(),
            nn.Conv2d(ch_rev[-1], 3, 3, padding=1, padding_mode="replicate"),
        )

    def config_dict(self) -> Dict:
        return {
            "tile_size": self.tile_size,
            "latent_spatial": self.latent_spatial,
            "latent_channels": self.latent_channels,
            "base_channels": self.base_channels,
            "blocks_per_stage": self.blocks_per_stage,
            "max_zoom": self.max_zoom,
            "zoom_dim": self.zoom_dim,
        }

    def forward(self, q_latent: torch.Tensor, zoom: torch.Tensor) -> torch.Tensor:
        z_emb = self.zoom_embed(zoom)
        h = self.from_latent(q_latent)
        h = self.mid(h)
        for stage in self.stages:
            h = stage(h, z_emb)
        out = self.head(h)
        # Slightly over-range sigmoid so exact 0.0 and 1.0 colors are reachable without saturation
        return 1.04 * torch.sigmoid(out) - 0.02


class MapAutoencoder(nn.Module):
    """End-to-end FSQ-quantized autoencoder for training the neural map codec."""

    def __init__(
        self,
        tile_size: int = 256,
        latent_spatial: int = 32,
        latent_channels: int = 4,
        quant_bits: int = 4,
        base_channels: int = 64,
        blocks_per_stage: int = 2,
        max_zoom: int = 9,
        zoom_dim: int = 64,
    ):
        super().__init__()
        self.tile_size = tile_size
        self.latent_spatial = latent_spatial
        self.latent_channels = latent_channels
        self.quant_bits = quant_bits

        self.encoder = MapEncoder(
            tile_size=tile_size,
            latent_spatial=latent_spatial,
            latent_channels=latent_channels,
            base_channels=base_channels,
            blocks_per_stage=blocks_per_stage,
            max_zoom=max_zoom,
            zoom_dim=zoom_dim,
        )
        self.quantizer = FSQQuantizer(bits=quant_bits)
        self.decoder = MapDecoder(
            tile_size=tile_size,
            latent_spatial=latent_spatial,
            latent_channels=latent_channels,
            base_channels=base_channels,
            blocks_per_stage=blocks_per_stage,
            max_zoom=max_zoom,
            zoom_dim=zoom_dim,
        )

    def bytes_per_active_tile(self) -> int:
        return self.quantizer.packed_bytes_per_tile(
            self.latent_channels, self.latent_spatial, self.latent_spatial
        )

    def encode_packed(self, x: torch.Tensor, zoom: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x, zoom)
        _, q_int = self.quantizer(z)
        return self.quantizer.pack(q_int)

    def decode_packed(self, packed: torch.Tensor, zoom: torch.Tensor) -> torch.Tensor:
        q_int = self.quantizer.unpack(packed, (self.latent_channels, self.latent_spatial, self.latent_spatial))
        q_lat = self.quantizer.dequantize(q_int, dtype=next(self.decoder.parameters()).dtype)
        return self.decoder(q_lat, zoom).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor, zoom: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x, zoom)
        q_ste, q_int = self.quantizer(z)
        recon = self.decoder(q_ste, zoom)
        return recon, q_int


class NeuralMapAtlas(nn.Module):
    """
    Self-contained compressed world map model.

    Stores:
      - Shared MapDecoder weights (stored in fp16 for compact size + fast inference)
      - Flat quadtree tile_index (int32) mapping (z, x, y) -> active latent row or solid color
      - Packed quantized latent codes (uint8) for all active tiles across the globe
    """

    def __init__(
        self,
        decoder: MapDecoder,
        quant_bits: int,
        tile_index: torch.Tensor,
        solid_palette: torch.Tensor,
        packed_latents: torch.Tensor,
        min_zoom: int = 0,
        max_zoom: int = 9,
        missing_sentinel: int = -1_000_000,
    ):
        super().__init__()
        self.decoder = decoder
        self.quantizer = FSQQuantizer(bits=quant_bits)
        self.min_zoom = min_zoom
        self.max_zoom = max_zoom
        self.missing_sentinel = missing_sentinel

        # Keep tile index & packed latents on CPU RAM by default; only decoder lives on GPU
        self.register_buffer("tile_index", tile_index.to(torch.int32), persistent=True)
        self.register_buffer("solid_palette", solid_palette.to(torch.uint8), persistent=True)
        self.register_buffer("packed_latents", packed_latents.to(torch.uint8), persistent=True)

    def to_inference_device(self, device: torch.device, use_fp16: bool = True) -> "NeuralMapAtlas":
        """Put decoder on GPU/CPU while keeping large latent table in host RAM to save VRAM."""
        self.decoder.to(device)
        if use_fp16 and device.type == "cuda":
            self.decoder.half()
        else:
            self.decoder.float()
        self.decoder.eval()
        self.tile_index = self.tile_index.cpu()
        self.solid_palette = self.solid_palette.cpu()
        self.packed_latents = self.packed_latents.cpu()
        return self

    def save(self, path: str, metadata: Optional[Dict] = None) -> None:
        """Save self-contained atlas checkpoint with fp16 decoder weights."""
        decoder_sd = {k: v.detach().cpu().half() for k, v in self.decoder.state_dict().items()}
        payload = {
            "format": "mappy_neural_atlas_v1",
            "decoder_config": self.decoder.config_dict(),
            "quant_bits": self.quantizer.bits,
            "min_zoom": self.min_zoom,
            "max_zoom": self.max_zoom,
            "missing_sentinel": self.missing_sentinel,
            "decoder_state_dict": decoder_sd,
            "tile_index": self.tile_index.cpu(),
            "solid_palette": self.solid_palette.cpu(),
            "packed_latents": self.packed_latents.cpu(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[torch.device] = None, use_fp16: bool = True) -> Tuple["NeuralMapAtlas", Dict]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        decoder = MapDecoder(**payload["decoder_config"])
        decoder.load_state_dict({k: v.float() for k, v in payload["decoder_state_dict"].items()})
        atlas = cls(
            decoder=decoder,
            quant_bits=payload["quant_bits"],
            tile_index=payload["tile_index"],
            solid_palette=payload["solid_palette"],
            packed_latents=payload["packed_latents"],
            min_zoom=payload["min_zoom"],
            max_zoom=payload["max_zoom"],
            missing_sentinel=payload.get("missing_sentinel", -1_000_000),
        )
        if device is not None:
            atlas.to_inference_device(device, use_fp16=use_fp16)
        return atlas, payload.get("metadata", {})

    def size_breakdown_mb(self) -> Dict[str, float]:
        dec_bytes = sum(p.numel() * 2 for p in self.decoder.parameters())  # fp16 stored size
        idx_bytes = self.tile_index.numel() * self.tile_index.element_size()
        pal_bytes = self.solid_palette.numel() * self.solid_palette.element_size()
        lat_bytes = self.packed_latents.numel() * self.packed_latents.element_size()
        total = dec_bytes + idx_bytes + pal_bytes + lat_bytes
        return {
            "decoder_mb": dec_bytes / 1e6,
            "index_mb": (idx_bytes + pal_bytes) / 1e6,
            "latents_mb": lat_bytes / 1e6,
            "total_mb": total / 1e6,
        }

    @torch.no_grad()
    def render_tile_uint8(self, z: int, x: int, y: int) -> torch.Tensor:
        """Render a single (z, x, y) tile to a uint8 tensor of shape (H, W, 3) on CPU."""
        h = w = self.decoder.tile_size
        if z < self.min_zoom or z > self.max_zoom or x < 0 or y < 0 or x >= (1 << z) or y >= (1 << z):
            return torch.full((h, w, 3), 170, dtype=torch.uint8)

        flat_idx = tile_flat_index(z, x, y)
        entry = int(self.tile_index[flat_idx].item())

        if entry == self.missing_sentinel:
            return torch.zeros((h, w, 3), dtype=torch.uint8)

        if entry < 0:
            rgb = self.solid_palette[-(entry + 1)]  # (3,) uint8
            return rgb.view(1, 1, 3).expand(h, w, 3).contiguous()

        dec_param = next(self.decoder.parameters())
        device = dec_param.device
        dtype = dec_param.dtype

        packed = self.packed_latents[entry : entry + 1].to(device, non_blocking=True)
        q_int = self.quantizer.unpack(
            packed,
            (self.decoder.latent_channels, self.decoder.latent_spatial, self.decoder.latent_spatial),
        )
        q_lat = self.quantizer.dequantize(q_int, dtype=dtype)
        z_tensor = torch.tensor([z], dtype=torch.long, device=device)

        rgb = self.decoder(q_lat, z_tensor).float().clamp(0.0, 1.0)
        img = (rgb[0].permute(1, 2, 0) * 255.0).round().to(torch.uint8).cpu()
        return img

    @torch.no_grad()
    def render_batch_float(self, coords: List[Tuple[int, int, int]]) -> torch.Tensor:
        """Render a list of (z, x, y) coords to float32 tensor (N, 3, H, W) in [0, 1] on CPU."""
        n = len(coords)
        h = w = self.decoder.tile_size
        out = torch.zeros((n, 3, h, w), dtype=torch.float32)

        active_pos: List[int] = []
        active_rows: List[int] = []
        active_zooms: List[int] = []

        for i, (z, x, y) in enumerate(coords):
            flat_idx = tile_flat_index(z, x, y)
            entry = int(self.tile_index[flat_idx].item())
            if entry == self.missing_sentinel:
                continue
            if entry < 0:
                rgb = self.solid_palette[-(entry + 1)].float() / 255.0
                out[i] = rgb.view(3, 1, 1).expand(3, h, w)
            else:
                active_pos.append(i)
                active_rows.append(entry)
                active_zooms.append(z)

        if active_rows:
            dec_param = next(self.decoder.parameters())
            device = dec_param.device
            dtype = dec_param.dtype

            packed = self.packed_latents[active_rows].to(device, non_blocking=True)
            q_int = self.quantizer.unpack(
                packed,
                (self.decoder.latent_channels, self.decoder.latent_spatial, self.decoder.latent_spatial),
            )
            q_lat = self.quantizer.dequantize(q_int, dtype=dtype)
            z_tensor = torch.tensor(active_zooms, dtype=torch.long, device=device)
            rgb = self.decoder(q_lat, z_tensor).float().clamp(0.0, 1.0).cpu()
            for j, pos in enumerate(active_pos):
                out[pos] = rgb[j]

        return out
