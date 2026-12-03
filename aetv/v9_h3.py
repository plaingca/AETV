"""AETV-V9-H3 (`v9-h3-4fps-recurrent-jscc`): Pretrained MiniMax H3-VisualVAE (f16t4d24, 36-layer
2.42B ViT3D Decoder) + Cross-GOP Confidence-Gated JSCC Latent Denoiser for 3 kHz Narrowband HF.

Architecture highlights (2,816 real latents / 1.0 s GOP, 192x108 @ 4 fps, <= 3 kHz SSB BAND_W):
  1. Pretrained MiniMax H3-VisualVAE (`MiniMaxAI/MiniMax-H3`, `FL2VA/video_vae`, f16t4d24):
       - Spatial 16x at native 192x108 via 4-px vertical reflect pad -> 112x192 (ZERO vertical
         downscaling blur!), producing a 7x12 = 84-token spatial latent grid (4.7x finer than LTX).
       - Temporal 4x causal 3D CNN encoder maps `[prev_last, c0, c1, c2, c3]` (5 frames, ZERO
         duplicate frame padding!) into two 24-ch latent slots of shape `(24, 7, 12) = 2,016` floats:
           * `z0`: Frame 0 (`prev_last` anchor)
           * `z1`: Frames 1..4 (all 4 current GOP frames causally conditioned on `prev_last`)
       - 36-layer 2.42B-param ViT3D decoder jointly decodes `[z0_clean, z1_clean]` (only 168 tokens,
         ~13 ms/GOP in bf16 on RTX 4090!) with top-left native-tile RoPE alignment (`ref=(9,16,16)`),
         fixing H3's `length_normalized` small-grid patch boundary artifacts (+8.5 dB zero-shot).
       - Frozen bf16 base weights (~4.85 GiB VRAM) + zero-init rank-32 causal Conv3d LoRA on the
         180M encoder + zero-init rank-16 Linear LoRA across all 36 ViT3D decoder blocks (~125 MB
         compact bf16 adapter checkpoint).
  2. Exact 2,816-Float BAND_W Wire Allocation (`H3LatentTxProjector`):
       - `2,016` floats (`24x7x12`): power-allocated main H3 slot `z1` (water-filling scale +
         zero-init 4-layer Transformer residual over 84 spatial tokens).
       - `756` floats (`9x7x12`): rich auxiliary anchor / parity stream (+37.5% redundancy for
         cold-start GOP 0, late entry, hard scene cuts, and low-SNR error correction).
       - `44` floats: global color / luminance / 2x3 spatial thumbnail / motion anchor.
  3. Cross-GOP Confidence-Gated JSCC Latent Denoiser (`H3LatentRxDenoiser`):
       - 8-layer Pre-LN AdaLN Transformer (`84` tokens, `d=384`, `<1.5 ms`) conditioned on exact
         OFDM reliability weights `w_rx` + scene-cut/outage-gated `(prev_z0, prev_z1)` + global anchor.
  4. Native 108x192 Full-Res Pixel Refiner (`FullResPixelRefiner`, 48 ch, motion-diff enabled):
       - Polishes any residual 16x16 ViT patch boundaries and cross-GOP motion seams at 108x192.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from aetv.v9 import FullResPixelRefiner, _AdaLNTransformerBlock, _gn

H3_ARCHITECTURE = "v9-h3-4fps-recurrent-jscc"
DEFAULT_H3_VAE_DIR = Path("/pool0/aetv_h3_vae/FL2VA/video_vae")

H3_GOP_FRAMES = 4
H3_FPS = 4.0
H3_HEIGHT = 108
H3_WIDTH = 192
H3_PAD_TOP = 2
H3_PAD_BOT = 2
H3_PAD_HEIGHT = H3_HEIGHT + H3_PAD_TOP + H3_PAD_BOT  # 112 (exact multiple of 16)
H3_LAT_C = 24
H3_LAT_H = H3_PAD_HEIGHT // 16  # 7
H3_LAT_W = H3_WIDTH // 16       # 12
H3_N_TOKENS = H3_LAT_H * H3_LAT_W  # 84
H3_MAIN_VALUES = H3_LAT_C * H3_N_TOKENS  # 2,016
H3_AUX_C = 9
H3_AUX_VALUES = H3_AUX_C * H3_N_TOKENS   # 756
H3_GLOBAL_VALUES = 44                    # 44
H3_LATENTS_PER_GOP = H3_MAIN_VALUES + H3_AUX_VALUES + H3_GLOBAL_VALUES  # 2,816 exact (BAND_W)
H3_CTX_FRAMES = 1
H3_ROPE_REF = (9, 16, 16)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Zero-Init LoRA Adapters (Causal SpatialParallelConv3d + ViT Linear)
# ---------------------------------------------------------------------------

class LoRASpatialConv3d(nn.Module):
    """Wraps H3's frozen `SpatialParallelConv3d` with a zero-init low-rank 3D Conv residual,
    reusing `base._apply_padding` so causal temporal & reflect spatial padding stay 100% exact."""

    def __init__(self, base: nn.Module, rank: int = 32, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha if alpha is not None else rank) / float(max(1, rank))
        self.lora_down = nn.Conv3d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=0,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_up = nn.Conv3d(self.rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5.0**0.5)
        nn.init.zeros_(self.lora_up.weight)

    @property
    def causal(self) -> bool:
        return bool(getattr(self.base, "causal", True))

    @property
    def pad_mode(self) -> str:
        return str(getattr(self.base, "pad_mode", "constant"))

    @property
    def spatial_parallel(self) -> bool:
        return bool(getattr(self.base, "spatial_parallel", False))

    @property
    def chunk_dim(self) -> int:
        return int(getattr(self.base, "chunk_dim", -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_dtype = self.base.weight.dtype
        out_base = self.base(x.to(base_dtype))
        if sum(self.base.padding) > 0:
            x_pad = self.base._apply_padding(x)
        else:
            x_pad = x
        dt = self.lora_down.weight.dtype if not torch.is_autocast_enabled() else torch.get_autocast_dtype("cuda")
        res = self.lora_up(self.lora_down(x_pad.to(dt))) * self.scale
        return out_base.to(res.dtype) + res


class LoRALinear(nn.Module):
    """Wraps a frozen bf16 `nn.Linear` inside H3's ViT3DDecoder with a zero-init LoRA residual."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha if alpha is not None else rank) / float(max(1, rank))
        self.lora_down = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5.0**0.5)
        nn.init.zeros_(self.lora_up.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_dtype = self.base.weight.dtype
        out_base = self.base(x.to(base_dtype))
        dt = self.lora_down.weight.dtype if not torch.is_autocast_enabled() else torch.get_autocast_dtype("cuda")
        res = self.lora_up(self.lora_down(x.to(dt))) * self.scale
        return out_base.to(res.dtype) + res


def _inject_h3_encoder_lora(encoder: nn.Module, rank: int, min_channels: int = 64) -> int:
    if rank <= 0:
        return 0
    count = 0
    for _, module in list(encoder.named_modules()):
        for child_name, child in list(module.named_children()):
            if (
                isinstance(child, nn.Conv3d)
                and hasattr(child, "_apply_padding")
                and child.groups == 1
                and min(child.in_channels, child.out_channels) >= min_channels
            ):
                setattr(module, child_name, LoRASpatialConv3d(child, rank=rank, alpha=float(rank)))
                count += 1
    return count


def _inject_h3_vit_lora(decoder: nn.Module, rank: int) -> int:
    if rank <= 0:
        return 0
    count = 0
    for block in decoder.transformer_blocks:
        for parent, attr in (
            (block.attn, "to_qkv"),
            (block.attn, "to_out"),
            (block.ff, "w1"),
            (block.ff, "w2"),
        ):
            child = getattr(parent, attr)
            if isinstance(child, nn.Linear):
                setattr(parent, attr, LoRALinear(child, rank=rank, alpha=float(rank)))
                count += 1
    return count


# ---------------------------------------------------------------------------
# Caller-Owned Cross-GOP States
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class H3TxState:
    prev_frames: torch.Tensor  # (B, 3, 1, 108, 192)

    def detach(self) -> "H3TxState":
        return H3TxState(self.prev_frames.detach())


@dataclass(frozen=True)
class H3RxState:
    prev_z0: torch.Tensor     # (B, 24, 7, 12) normalized H3 anchor of GOP k-1 last frame
    prev_z1: torch.Tensor     # (B, 24, 7, 12) normalized denoised z1 from GOP k-1
    prev_rgb: torch.Tensor    # (B, 3, 1, 108, 192) last decoded frame of GOP k-1
    prev_conf: torch.Tensor   # (B, 1) mean channel reliability of GOP k-1

    def detach(self) -> "H3RxState":
        return H3RxState(
            self.prev_z0.detach(),
            self.prev_z1.detach(),
            self.prev_rgb.detach(),
            self.prev_conf.detach(),
        )


# ---------------------------------------------------------------------------
# JSCC TX Projector & Cross-GOP RX Latent Denoiser (84 Spatial Tokens, 7x12)
# ---------------------------------------------------------------------------

class H3LatentTxProjector(nn.Module):
    """Zero-init JSCC power allocator & auxiliary anchor encoder mapping H3 `(z0, z1)`
    to exact `(z_main (24xHxW), z_aux (aux_cxHxW))` wire coordinates."""

    def __init__(
        self,
        d_model: int = 256,
        depth: int = 4,
        heads: int = 8,
        lat_h: int = H3_LAT_H,
        lat_w: int = H3_LAT_W,
        aux_c: int = H3_AUX_C,
        spatial_power_alloc: bool = False,
    ):
        super().__init__()
        self.lat_h = int(lat_h)
        self.lat_w = int(lat_w)
        self.n_tokens = self.lat_h * self.lat_w
        self.aux_c = int(aux_c)
        self.spatial_power_alloc = bool(spatial_power_alloc)
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.in_proj = nn.Linear(H3_LAT_C * 2 + 1, d_model)
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(d_model, heads=heads, mlp_ratio=3.0) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.log_ch_scale = nn.Parameter(torch.zeros(1, H3_LAT_C, 1, 1))
        self.main_delta = nn.Linear(d_model, H3_LAT_C)
        self.aux_head = nn.Linear(d_model, self.aux_c)
        nn.init.zeros_(self.main_delta.weight)
        nn.init.zeros_(self.main_delta.bias)
        nn.init.normal_(self.aux_head.weight, std=0.02)
        nn.init.zeros_(self.aux_head.bias)
        if self.spatial_power_alloc:
            self.sp_power_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.SiLU(inplace=True),
                nn.Linear(d_model // 2, 1),
            )
            nn.init.zeros_(self.sp_power_head[-1].weight)
            nn.init.zeros_(self.sp_power_head[-1].bias)

    def forward(
        self, z0_norm: torch.Tensor, z1_norm: torch.Tensor, has_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = z1_norm.shape[0]
        dt = z1_norm.dtype
        z0_tok = z0_norm.flatten(2).transpose(1, 2)
        z1_tok = z1_norm.flatten(2).transpose(1, 2)
        hs_tok = has_state.to(dtype=dt).view(b, 1, 1).expand(b, self.n_tokens, 1)
        h = self.in_proj(torch.cat([z1_tok, z0_tok, hs_tok], dim=-1)) + self.pos.to(dt)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        delta_main = self.main_delta(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        ch_scale = self.log_ch_scale.clamp(-1.5, 1.5).exp().to(dt)
        z_main = z1_norm * ch_scale + delta_main
        z_aux = 2.0 * torch.tanh(self.aux_head(h).transpose(1, 2).reshape(b, self.aux_c, self.lat_h, self.lat_w))
        if self.spatial_power_alloc:
            sp = torch.exp(torch.tanh(self.sp_power_head(h)) * 0.42).transpose(1, 2).reshape(b, 1, self.lat_h, self.lat_w)
            sp = sp / sp.float().pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-4)
            z_main = z_main * sp.to(dt)
            z_aux = z_aux * sp.to(dt)
        return z_main, z_aux


class H3LatentRxDenoiser(nn.Module):
    """Cross-GOP confidence- & scene-cut-gated 8-layer JSCC Latent Denoiser Transformer
    operating over H3's `lat_h x lat_w` spatial tokens."""

    def __init__(
        self,
        d_model: int = 384,
        depth: int = 8,
        heads: int = 8,
        lat_h: int = H3_LAT_H,
        lat_w: int = H3_LAT_W,
        aux_c: int = H3_AUX_C,
        global_values: int = H3_GLOBAL_VALUES,
    ):
        super().__init__()
        self.lat_h = int(lat_h)
        self.lat_w = int(lat_w)
        self.n_tokens = self.lat_h * self.lat_w
        self.aux_c = int(aux_c)
        self.global_values = int(global_values)
        cond_dim = 2 * self.global_values + 3
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, 160), nn.SiLU(inplace=True), nn.Linear(160, 160))

        gate_in_ch = H3_LAT_C * 3 + self.aux_c + 2
        self.compat_gate = nn.Sequential(
            nn.Conv2d(gate_in_ch, 96, 3, padding=1),
            _gn(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 1, 1),
        )
        nn.init.constant_(self.compat_gate[-1].bias, 1.5)

        in_tok = H3_LAT_C * 4 + self.aux_c * 2 + 2
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.in_proj = nn.Linear(in_tok, d_model)
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(d_model, heads=heads, mlp_ratio=3.0, cond_dim=160) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.z1_head = nn.Linear(d_model, H3_LAT_C)
        self.z0_cold_head = nn.Linear(d_model, H3_LAT_C)
        self.z0_res_head = nn.Linear(d_model, H3_LAT_C)
        nn.init.zeros_(self.z1_head.weight)
        nn.init.zeros_(self.z1_head.bias)
        nn.init.zeros_(self.z0_cold_head.weight)
        nn.init.zeros_(self.z0_cold_head.bias)
        nn.init.zeros_(self.z0_res_head.weight)
        nn.init.zeros_(self.z0_res_head.bias)

    def forward(
        self,
        z_main: torch.Tensor,
        w_main: torch.Tensor,
        z_aux: torch.Tensor,
        w_aux: torch.Tensor,
        g_rx: torch.Tensor,
        gw_rx: torch.Tensor,
        prev_z0: torch.Tensor | None,
        prev_z1: torch.Tensor | None,
        prev_conf: torch.Tensor,
        curr_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = z_main.shape[0]
        dt = z_main.dtype
        hs = has_state.to(dtype=dt).view(b, 1, 1, 1)
        zm_w = z_main * w_main
        za_w = z_aux * w_aux

        pz0 = z_main.new_zeros((b, H3_LAT_C, self.lat_h, self.lat_w)) if prev_z0 is None else prev_z0.to(dtype=dt) * hs
        pz1 = z_main.new_zeros((b, H3_LAT_C, self.lat_h, self.lat_w)) if prev_z1 is None else prev_z1.to(dtype=dt) * hs

        pc_map = prev_conf.to(dtype=dt).view(b, 1, 1, 1).expand(b, 1, self.lat_h, self.lat_w)
        cc_map = curr_conf.to(dtype=dt).view(b, 1, 1, 1).expand(b, 1, self.lat_h, self.lat_w)
        gate_in = torch.cat([zm_w, pz1, (zm_w - pz1).abs(), za_w, pc_map, cc_map], dim=1)
        gate_lat = torch.sigmoid(self.compat_gate(gate_in)) * hs

        g_pz0 = pz0 * gate_lat
        g_pz1 = pz1 * gate_lat

        tok_in = torch.cat(
            [
                zm_w,
                w_main,
                za_w,
                w_aux,
                g_pz0,
                g_pz1,
                gate_lat,
                hs.expand(b, 1, self.lat_h, self.lat_w),
            ],
            dim=1,
        ).flatten(2).transpose(1, 2)

        cond_vec = self.cond_mlp(
            torch.cat(
                [g_rx * gw_rx, gw_rx, curr_conf.to(dt), prev_conf.to(dt), has_state.to(dt).view(b, 1)],
                dim=1,
            )
        )
        h = self.in_proj(tok_in) + self.pos.to(dt)
        for blk in self.blocks:
            h = blk(h, cond_vec)
        h = self.norm(h)

        dz1 = self.z1_head(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        dz0_cold = self.z0_cold_head(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        dz0 = self.z0_res_head(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)

        z1_clean = zm_w + dz1
        z0_cold = zm_w + dz0_cold
        z0_clean = gate_lat * pz0 + (1.0 - gate_lat) * z0_cold + dz0
        return z0_clean, z1_clean, z0_cold, gate_lat


# ---------------------------------------------------------------------------
# RoPE & Gradient-Checkpointing Hooks for Bundled MiniMax H3-VisualVAE
# ---------------------------------------------------------------------------

def _install_h3_hooks(rope_ref: tuple[int, int, int] = H3_ROPE_REF) -> None:
    """Install top-left native-tile RoPE coordinates and PyTorch native gradient checkpointing
    on the bundled `video_vae` modules."""
    import video_vae.attention as va
    import video_vae.vae_cnn as vc
    import video_vae.vae_vit as vv

    def _tl_token_ids(patch_dims, device, dtype, id_type="length_normalized", flatten=True):
        coords_list = []
        for d, r in zip(patch_dims, rope_ref):
            coords = (torch.arange(0.5, d, dtype=dtype, device=device) / float(r)) * 2.0 - 1.0
            coords_list.append(coords)
        coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
        if flatten:
            coords = coords.flatten(0, len(patch_dims) - 1)
        return coords.unsqueeze(0)

    def _ckpt(owner, function, *args):
        if owner.training and getattr(owner, "gradient_checkpointing", False):
            return torch_checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    vv.create_token_ids = _tl_token_ids
    va.maybe_checkpoint = _ckpt
    vv.maybe_checkpoint = _ckpt
    vc.maybe_checkpoint = _ckpt


def _load_h3_backbone(
    vae_dir: str | Path = DEFAULT_H3_VAE_DIR,
    *,
    base_dtype: torch.dtype = torch.bfloat16,
    load_weights: bool = True,
) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """Load MiniMax H3-VisualVAE (`AutoencoderKLLegacy`) cleanly from local directory."""
    vae_path = Path(vae_dir)
    pkg_parent = str(vae_path.parent)
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)

    import safetensors.torch
    from video_vae.klvae import AutoencoderKLLegacy
    from video_vae.minimax_h3_video_vae import _ensure_vae_parallel_state

    _ensure_vae_parallel_state()
    with (vae_path / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    src_cfg = AutoencoderKLLegacy.load_config(str(vae_path / "source"))
    model, _ = AutoencoderKLLegacy.from_config(
        src_cfg,
        return_unused_kwargs=True,
        clip_length=int(cfg["vae_clip_length"]),
        token_drop=int(cfg["vae_token_drop"]),
        encoder_tiling=0,
        decoder_tiling=0,
        parallel_tiling=0,
    )

    if load_weights:
        bf16_path = vae_path / "source" / "model_bf16.safetensors"
        fp32_path = vae_path / "source" / cfg["source_safetensors_path"]
        weights_path = bf16_path if (base_dtype == torch.bfloat16 and bf16_path.is_file()) else fp32_path
        sd = safetensors.torch.load_file(str(weights_path))
        model.load_state_dict(sd, strict=True)
    model.to(dtype=base_dtype)

    lat_mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32).view(1, H3_LAT_C, 1, 1)
    lat_std = torch.tensor(cfg["latents_std"], dtype=torch.float32).view(1, H3_LAT_C, 1, 1).clamp_min(1e-4)
    return model, lat_mean, lat_std


# ---------------------------------------------------------------------------
# Full AETV-V9-H3 4 fps Codec (`v9-h3-4fps-recurrent-jscc`)
# ---------------------------------------------------------------------------

class AETVH3Codec(nn.Module):
    """AETV-V9-H3: Pretrained MiniMax H3-VisualVAE (f16t4d24) + Cross-GOP JSCC Latent Denoiser
    at 4 fps over exact 2,816-float BAND_W narrowband HF."""

    architecture = H3_ARCHITECTURE

    def __init__(
        self,
        enc_lora_rank: int = 32,
        dec_lora_rank: int = 16,
        tx_dim: int = 256,
        tx_depth: int = 4,
        rx_dim: int = 384,
        rx_depth: int = 8,
        refiner_channels: int = 48,
        rope_ref: tuple[int, int, int] = H3_ROPE_REF,
        vae_dir: str | Path = DEFAULT_H3_VAE_DIR,
        height: int = H3_HEIGHT,
        width: int = H3_WIDTH,
        aux_channels: int = H3_AUX_C,
        global_values: int = H3_GLOBAL_VALUES,
        spatial_power_alloc: bool = False,
        load_base_weights: bool = True,
    ):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        pad_h = (16 - self.height % 16) % 16
        self.pad_top = pad_h // 2
        self.pad_bot = pad_h - self.pad_top
        self.pad_height = self.height + pad_h
        if self.width % 16 != 0:
            raise ValueError(f"H3 width must be divisible by 16, got {self.width}")
        self.lat_h = self.pad_height // 16
        self.lat_w = self.width // 16
        self.n_tokens = self.lat_h * self.lat_w
        self.aux_channels = int(aux_channels)
        self.main_values = H3_LAT_C * self.n_tokens
        self.aux_values = self.aux_channels * self.n_tokens
        self.global_values = int(global_values)
        self.latents_per_gop = self.main_values + self.aux_values + self.global_values
        self.thumb_shape = (3, 4) if self.global_values >= 96 else (2, 3)
        self.global_raw_dim = 15 + 3 * self.thumb_shape[0] * self.thumb_shape[1]

        self.enc_lora_rank = int(enc_lora_rank)
        self.dec_lora_rank = int(dec_lora_rank)
        self.rope_ref = tuple(int(v) for v in rope_ref)
        self.config: dict[str, Any] = {
            "enc_lora_rank": self.enc_lora_rank,
            "dec_lora_rank": self.dec_lora_rank,
            "tx_dim": int(tx_dim),
            "tx_depth": int(tx_depth),
            "rx_dim": int(rx_dim),
            "rx_depth": int(rx_depth),
            "refiner_channels": int(refiner_channels),
            "rope_ref": list(self.rope_ref),
            "height": self.height,
            "width": self.width,
            "aux_channels": self.aux_channels,
            "global_values": self.global_values,
            "spatial_power_alloc": bool(spatial_power_alloc),
            "latents_per_gop": self.latents_per_gop,
            "gop_frames": H3_GOP_FRAMES,
            "fps": H3_FPS,
        }

        self.h3, l_mean, l_std = _load_h3_backbone(vae_dir, base_dtype=torch.bfloat16, load_weights=load_base_weights)
        _install_h3_hooks(self.rope_ref)

        # Freeze entire 2.60B bf16 backbone first
        for p in self.h3.parameters():
            p.requires_grad_(False)

        # Encoder: causal Conv3d LoRA + unfrozen boundary convs (in fp32 for crisp AdamW updates)
        _inject_h3_encoder_lora(self.h3.encoder, rank=self.enc_lora_rank, min_channels=64)
        for mod in (self.h3.encoder.conv_in, self.h3.encoder.conv_out, self.h3.quant_conv):
            mod.float()
            for p in mod.parameters():
                p.requires_grad_(True)

        # ViT3D Decoder: Linear LoRA across all 36 blocks + unfrozen boundary/scale layers (fp32)
        _inject_h3_vit_lora(self.h3.decoder, rank=self.dec_lora_rank)
        for mod in (self.h3.post_quant_conv, self.h3.decoder.x_embedder, self.h3.decoder.norm_out, self.h3.decoder.proj_out):
            mod.float()
            for p in mod.parameters():
                p.requires_grad_(True)
        if self.h3.decoder.register_tokens is not None:
            self.h3.decoder.register_tokens.data = self.h3.decoder.register_tokens.data.float()
            self.h3.decoder.register_tokens.requires_grad_(True)
        for blk in self.h3.decoder.transformer_blocks:
            if getattr(blk, "use_scale", False):
                blk.scale1.data = blk.scale1.data.float()
                blk.scale2.data = blk.scale2.data.float()
                blk.scale1.requires_grad_(True)
                blk.scale2.requires_grad_(True)

        # Enable gradient checkpointing during training
        self.h3.encoder.gradient_checkpointing = True
        self.h3.decoder.gradient_checkpointing = True

        self.register_buffer("lat_mean", l_mean, persistent=True)
        self.register_buffer("lat_std", l_std, persistent=True)
        self.register_buffer("im_mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)

        # JSCC TX/RX Transformers, global+thumbnail anchor, and full-res pixel refiner
        self.tx_proj = H3LatentTxProjector(
            d_model=tx_dim, depth=tx_depth, heads=max(2, tx_dim // 32),
            lat_h=self.lat_h, lat_w=self.lat_w, aux_c=self.aux_channels,
            spatial_power_alloc=bool(spatial_power_alloc),
        )
        g_hid = 128 if self.global_values >= 96 else 96
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_raw_dim, g_hid),
            nn.SiLU(inplace=True),
            nn.Linear(g_hid, self.global_values),
        )
        nn.init.zeros_(self.global_encoder[-1].weight)
        nn.init.zeros_(self.global_encoder[-1].bias)
        self.rx_denoiser = H3LatentRxDenoiser(
            d_model=rx_dim, depth=rx_depth, heads=max(2, rx_dim // 48),
            lat_h=self.lat_h, lat_w=self.lat_w, aux_c=self.aux_channels, global_values=self.global_values,
        )
        self.px_refiner = FullResPixelRefiner(base_ch=refiner_channels, motion_diff=True)

    def to_device_preserving_bf16_base(self, device: torch.device | str) -> "AETVH3Codec":
        """Move model to `device` while keeping frozen H3 base weights in bfloat16 (~4.85 GiB)
        and all trainable adapters/heads in float32."""
        self.to(device=device)
        for p in self.h3.parameters():
            if not p.requires_grad and p.is_floating_point():
                p.data = p.data.to(dtype=torch.bfloat16)
        return self

    def adapter_state_dict(self, *, bf16: bool = True) -> dict[str, torch.Tensor]:
        """Return ONLY trainable weights + normalization buffers (omitting frozen 2.6B base)."""
        keep_names = {k for k, p in self.named_parameters() if p.requires_grad}
        keep_names.update({"lat_mean", "lat_std"})
        sd = self.state_dict()
        out: dict[str, torch.Tensor] = {}
        for k in sorted(keep_names):
            v = sd[k].detach().cpu()
            if bf16 and v.is_floating_point() and k not in {"lat_mean", "lat_std"}:
                v = v.bfloat16()
            out[k] = v
        return out

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in H3 adapter checkpoint: {unexpected[:5]}")
        trainable_names = {k for k, p in self.named_parameters() if p.requires_grad}
        missing_trainable = [k for k in missing if k in trainable_names]
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in H3 adapter checkpoint: {missing_trainable[:5]}")

    def load_warmstart_state_dict(
        self, state: dict[str, torch.Tensor], src_lat_hw: tuple[int, int] = (H3_LAT_H, H3_LAT_W)
    ) -> tuple[int, int]:
        """Warm-start a higher-resolution H3-V9 codec (e.g. 256x144) from a smaller checkpoint
        (e.g. 192x108 step-12k): copies all shape-matching LoRA/Transformer/Refiner weights and
        bicubic-interpolates 2D positional embeddings `tx_proj.pos` / `rx_denoiser.pos`."""
        own = self.state_dict()
        loaded, skipped = 0, 0
        new_sd: dict[str, torch.Tensor] = {}
        sh, sw = src_lat_hw
        for k, v in state.items():
            if k not in own:
                skipped += 1
                continue
            if own[k].shape == v.shape:
                new_sd[k] = v.to(dtype=own[k].dtype)
                loaded += 1
            elif k in ("tx_proj.pos", "rx_denoiser.pos") and v.ndim == 3 and v.shape[1] == sh * sw:
                d = v.shape[2]
                pos2d = v.float().reshape(1, sh, sw, d).permute(0, 3, 1, 2)
                pos_up = F.interpolate(pos2d, size=(self.lat_h, self.lat_w), mode="bicubic", align_corners=False)
                new_sd[k] = pos_up.permute(0, 2, 3, 1).reshape(1, self.n_tokens, d).to(dtype=own[k].dtype)
                loaded += 1
            elif k == "rx_denoiser.cond_mlp.0.weight" and v.ndim == 2 and v.shape[0] == own[k].shape[0]:
                # Preserve exact scalar conditioning columns (curr_conf, prev_conf, has_state = last 3 cols)
                # and zero-init new global-anchor columns so pretrained AdaLN blocks start in-distribution!
                w_new = torch.zeros_like(own[k])
                w_new[:, -3:] = v[:, -3:].to(dtype=own[k].dtype)
                new_sd[k] = w_new
                loaded += 1
            else:
                skipped += 1
        self.load_state_dict(new_sd, strict=False)
        return loaded, skipped

    def _norm_lat(self, z: torch.Tensor) -> torch.Tensor:
        return ((z.float() - self.lat_mean) / self.lat_std).to(z.dtype)

    def _unnorm_lat(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() * self.lat_std + self.lat_mean).to(z.dtype)

    def _to_h3_input(self, x01: torch.Tensor) -> torch.Tensor:
        if self.pad_top or self.pad_bot:
            b, c, t, h, w = x01.shape
            flat = x01.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            padded = F.pad(flat, (0, 0, self.pad_top, self.pad_bot), mode="reflect")
            padded = padded.view(b, t, c, self.pad_height, w).permute(0, 2, 1, 3, 4)
        else:
            padded = x01
        return (padded.float() - self.im_mean) / self.im_std

    def _from_h3_output(self, dec: torch.Tensor) -> torch.Tensor:
        x01 = dec.float() * self.im_std + self.im_mean
        if self.pad_top or self.pad_bot:
            x01 = x01[:, :, :, self.pad_top : self.pad_top + self.height, :]
        return x01.clamp(0.0, 1.0)

    def _h3_encode_mean(self, x01: torch.Tensor) -> torch.Tensor:
        x_in = self._to_h3_input(x01)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x_in.is_cuda):
            moments = self.h3.encode(x_in)
        return moments[:, :H3_LAT_C].float()

    def _h3_decode_frames(self, z_raw: torch.Tensor, target_frames: int) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z_raw.is_cuda):
            dec = self.h3.decode(z_raw)
        return self._from_h3_output(dec[:, :, -target_frames:])

    def _encode_single_frame_anchor(self, frame_108: torch.Tensor) -> torch.Tensor:
        z = self._h3_encode_mean(frame_108)[:, :, 0]
        return self._norm_lat(z)

    def encode_gop(
        self,
        video: torch.Tensor,
        tx_state: H3TxState | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        return_latents: bool = False,
    ):
        b = video.shape[0]
        if tx_state is None:
            hs = video.new_zeros((b, 1))
            anchor = video[:, :, 0:1]
        else:
            hs = (
                video.new_ones((b, 1))
                if state_mask is None
                else state_mask.to(dtype=video.dtype, device=video.device).view(b, 1)
            )
            prev_last = tx_state.prev_frames[:, :, -1:].to(video.dtype)
            seam_mad = (video[:, :, 0:1].float() - prev_last.float()).abs().mean(dim=(1, 2, 3, 4)).view(b, 1)
            hs = hs * (seam_mad <= 0.18).to(hs.dtype)
            hs5 = hs.view(b, 1, 1, 1, 1)
            anchor = hs5 * prev_last + (1.0 - hs5) * video[:, :, 0:1]

        # Exact 5-frame causal window [prev_last, c0, c1, c2, c3] -> T'=2 latent slots (ZERO pad waste!)
        win5 = torch.cat([anchor, video], dim=2)
        z_raw = self._h3_encode_mean(win5)
        z0_norm = self._norm_lat(z_raw[:, :, 0])
        z1_norm = self._norm_lat(z_raw[:, :, 1])

        z_main, z_aux = self.tx_proj(z0_norm, z1_norm, hs)

        vf = video.float()
        # Coarse RGB spatial thumbnail averaged over the 4 GOP frames
        thumb = F.adaptive_avg_pool2d(vf.mean(dim=2), self.thumb_shape).flatten(1)
        stats = torch.cat(
            [
                vf.mean(dim=(2, 3, 4)),
                vf.std(dim=(2, 3, 4), unbiased=False),
                vf[:, :, 0].mean(dim=(2, 3)),
                vf[:, :, -1].mean(dim=(2, 3)),
                (vf[:, :, 1:] - vf[:, :, :-1]).std(dim=(2, 3, 4), unbiased=False),
                thumb,
            ],
            dim=1,
        ).to(z_main.dtype)
        g_anchor = 2.0 * torch.tanh(self.global_encoder(stats))

        out_z = torch.cat([z_main.reshape(b, self.main_values), z_aux.reshape(b, self.aux_values), g_anchor], dim=1)
        rms = torch.sqrt(torch.mean(out_z.float() ** 2, dim=1, keepdim=True) + 1e-6)
        y_tx = (out_z.float() / rms).to(video.dtype)
        next_tx = H3TxState(prev_frames=video[:, :, -H3_CTX_FRAMES:].detach())
        if return_latents:
            return y_tx, next_tx, z0_norm.detach(), z1_norm.detach()
        return y_tx, next_tx

    def decode_gop(
        self,
        y_rx: torch.Tensor,
        w_rx: torch.Tensor | None = None,
        rx_state: H3RxState | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        detach_state: bool = True,
        return_latents: bool = False,
    ):
        b = y_rx.shape[0]
        if w_rx is None:
            w_rx = torch.ones_like(y_rx)
        finite = torch.isfinite(y_rx) & torch.isfinite(w_rx)
        w_rx = torch.where(finite, w_rx.clamp(0.0, 1.0), torch.zeros_like(w_rx))
        y_rx = torch.where(finite, y_rx.clamp(-20.0, 20.0), torch.zeros_like(y_rx))
        curr_conf = w_rx.float().mean(dim=1, keepdim=True).to(y_rx.dtype)

        z_main = y_rx[:, :self.main_values].reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        w_main = w_rx[:, :self.main_values].reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        z_aux = y_rx[:, self.main_values : self.main_values + self.aux_values].reshape(b, self.aux_channels, self.lat_h, self.lat_w)
        w_aux = w_rx[:, self.main_values : self.main_values + self.aux_values].reshape(b, self.aux_channels, self.lat_h, self.lat_w)
        g_rx = y_rx[:, self.main_values + self.aux_values :]
        gw_rx = w_rx[:, self.main_values + self.aux_values :]

        if rx_state is None:
            has_state = y_rx.new_zeros((b, 1))
            prev_conf = y_rx.new_zeros((b, 1))
            prev_z0 = prev_z1 = prev_rgb_last = None
        else:
            has_state = (
                y_rx.new_ones((b, 1))
                if state_mask is None
                else state_mask.to(dtype=y_rx.dtype, device=y_rx.device).view(b, 1)
            )
            prev_conf = rx_state.prev_conf.to(dtype=y_rx.dtype) * has_state
            prev_z0 = rx_state.prev_z0
            prev_z1 = rx_state.prev_z1
            prev_rgb_last = rx_state.prev_rgb[:, :, -1]

        z0_clean, z1_clean, z0_cold, gate_lat = self.rx_denoiser(
            z_main, w_main, z_aux, w_aux, g_rx, gw_rx, prev_z0, prev_z1, prev_conf, curr_conf, has_state
        )

        z_pair = torch.stack([self._unnorm_lat(z0_clean), self._unnorm_lat(z1_clean)], dim=2)
        rec5 = self._h3_decode_frames(z_pair, target_frames=5)
        rgb_base = rec5[:, :, 1:]  # exact 4 frames of current GOP

        rgb, gate_px = self.px_refiner(rgb_base, prev_rgb_last, prev_conf, curr_conf, has_state)

        with torch.no_grad():
            next_z0 = self._encode_single_frame_anchor(rgb[:, :, -1:].detach())

        next_state = H3RxState(
            prev_z0=next_z0.detach(),
            prev_z1=z1_clean.detach() if detach_state else z1_clean,
            prev_rgb=rgb[:, :, -H3_CTX_FRAMES:].detach() if detach_state else rgb[:, :, -H3_CTX_FRAMES:],
            prev_conf=curr_conf.detach(),
        )
        if return_latents:
            return rgb, next_state, gate_lat, gate_px, z0_cold, z1_clean
        return rgb, next_state, gate_lat, gate_px

    def forward(self, video: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        t = video.shape[2]
        if t % H3_GOP_FRAMES != 0:
            raise ValueError(f"H3-V9 expects frame count divisible by {H3_GOP_FRAMES}, got {t}")
        tx_state, rx_state = None, None
        outs = []
        for g in range(t // H3_GOP_FRAMES):
            gop = video[:, :, g * H3_GOP_FRAMES : (g + 1) * H3_GOP_FRAMES]
            y, tx_state = self.encode_gop(gop, tx_state=tx_state)
            rgb, rx_state, _, _ = self.decode_gop(y, weights, rx_state=rx_state)
            outs.append(rgb)
        return torch.cat(outs, dim=2)
