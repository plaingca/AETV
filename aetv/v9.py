"""AETV-V9 (`v9-ltx-recurrent-jscc`): Pretrained Hugging Face LTX-Video 3D Causal VAE +
Cross-GOP Confidence-Gated JSCC Latent Denoiser Transformer for 3 kHz Narrowband HF (BAND_W).

Architecture highlights (2,816 real latents / 1.0 s GOP, 192x108 @ 6 fps, <= 3 kHz SSB):
  1. Pretrained Hugging Face 3D Video VAE (`Lightricks/LTX-Video`, AutoencoderKLLTXVideo):
       - Causal 3D encoder maps `[prev_last_frame, curr_0..curr_5, curr_5, curr_5]` (9 frames)
         into two 128-ch spatiotemporal latent slots of shape `(128, 3, 6) = 2,304` floats:
           * `z0` (Frame 0 = `prev_last` anchor)
           * `z1` (Frames 1..8 = all 6 current frames causally conditioned on `prev_last`!)
       - Non-causal 3D decoder jointly decodes `[z0_clean, z1_clean]`, eliminating 1 Hz inter-GOP
         flicker natively inside the 3D video decoder.
       - Supports rank-32/64 Conv3d LoRA on encoder & decoder, OR full unfrozen LTX decoder
         (`full_decoder=True`) with rank-64 encoder LoRA for maximum low-SNR denoising capacity.
  2. Learned Native 108x192 Resampling (`native_resample=True`):
       - Zero-init 3D subpixel anti-aliasing stem (`108x192 -> 96x192`) and SR head (`96x192 ->
         108x192`) eliminate the ~0.4 dB vertical bicubic resize penalty.
  3. Exact 2,816-Float BAND_W Wire Allocation (`LatentTxProjector`):
       - `2,304` floats (`128x3x6`): power-allocated main LTX slot `z1` (water-filling scale +
         zero-init residual).
       - `504` floats (`28x3x6`): compact auxiliary anchor / parity stream for cold-start GOP 0,
         late entry, hard scene cuts, and low-SNR error correction.
       - `8` floats: global luminance / contrast / color anchor.
  4. Cross-GOP Confidence-Gated JSCC Latent Denoiser Transformer (`LatentRxDenoiser`):
       - 8-layer Pre-LN AdaLN Transformer (`18` spatial tokens, `<1 ms`) conditioned on exact
         OFDM reliability weights `w_rx` + scene-cut/outage-gated `(prev_z0, prev_z1)`.
  5. Native 108x192 Full-Res Pixel SR & Motion-Aware Seam Refiner (`FullResPixelRefiner`):
       - Zero-init 3D SE-ResNet (`32` or `64` ch) sharpens native 108x192 edges and fast cross-GOP
         motion transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

V9_ARCHITECTURE = "v9-ltx-recurrent-jscc"
LTX_REPO = "Lightricks/LTX-Video"

V9_GOP_FRAMES = 6
V9_HEIGHT = 108
V9_WIDTH = 192
V9_LTX_HEIGHT = 96
V9_LTX_WIDTH = 192
V9_LAT_C = 128
V9_LAT_H = 3
V9_LAT_W = 6
V9_MAIN_VALUES = V9_LAT_C * V9_LAT_H * V9_LAT_W  # 2,304
V9_AUX_C = 28
V9_AUX_VALUES = V9_AUX_C * V9_LAT_H * V9_LAT_W   # 504
V9_GLOBAL_VALUES = 8                              # 8
V9_LATENTS_PER_GOP = V9_MAIN_VALUES + V9_AUX_VALUES + V9_GLOBAL_VALUES  # 2,816 exact (BAND_W)
V9_CTX_FRAMES = 1


def _resolve_hf_cache(repo_id: str) -> Path | None:
    cache_key = "models--" + repo_id.replace("/", "--")
    pattern = str(Path.home() / ".cache" / "huggingface" / "hub" / cache_key / "snapshots" / "*")
    matches = sorted(glob.glob(pattern))
    return Path(matches[-1]) if matches else None


def _gn(c: int, max_g: int = 8) -> nn.GroupNorm:
    g = min(max_g, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def _resize_video(video: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    b, c, t, h, w = video.shape
    if (h, w) == size:
        return video
    flat = video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    out = F.interpolate(flat.float(), size=size, mode="bicubic", align_corners=False).to(video.dtype)
    return out.reshape(b, t, c, size[0], size[1]).permute(0, 2, 1, 3, 4)


# ---------------------------------------------------------------------------
# Zero-Init Conv3d LoRA for Pretrained LTX-Video 3D VAE
# ---------------------------------------------------------------------------

class LoRAConv3d(nn.Module):
    """Wraps a frozen nn.Conv3d with a zero-init low-rank 3D convolutional residual."""

    def __init__(self, base: nn.Conv3d, rank: int = 32, alpha: float | None = None):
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
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_up = nn.Conv3d(self.rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5.0**0.5)
        nn.init.zeros_(self.lora_up.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scale


def _inject_conv3d_lora(root: nn.Module, rank: int, min_channels: int = 64) -> int:
    if rank <= 0:
        return 0
    count = 0
    for _, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Conv3d) and child.groups == 1 and min(child.in_channels, child.out_channels) >= min_channels:
                setattr(module, child_name, LoRAConv3d(child, rank=rank, alpha=float(rank)))
                count += 1
    return count


# ---------------------------------------------------------------------------
# Caller-Owned Cross-GOP States
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V9TxState:
    prev_frames: torch.Tensor  # (B, 3, 1, 108, 192)

    def detach(self) -> "V9TxState":
        return V9TxState(self.prev_frames.detach())


@dataclass(frozen=True)
class V9RxState:
    prev_z0: torch.Tensor     # (B, 128, 3, 6) normalized LTX anchor of GOP k-1 last frame
    prev_z1: torch.Tensor     # (B, 128, 3, 6) normalized denoised z1 from GOP k-1
    prev_rgb: torch.Tensor    # (B, 3, 1, 108, 192) last decoded frame of GOP k-1
    prev_conf: torch.Tensor   # (B, 1) mean channel reliability of GOP k-1

    def detach(self) -> "V9RxState":
        return V9RxState(
            self.prev_z0.detach(),
            self.prev_z1.detach(),
            self.prev_rgb.detach(),
            self.prev_conf.detach(),
        )


# ---------------------------------------------------------------------------
# Building Blocks: Spatial Transformers, Native 108p Resamplers, Pixel Refiner
# ---------------------------------------------------------------------------

class _AdaLNTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0, cond_dim: int = 0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self.cond_proj = nn.Linear(cond_dim, dim * 4) if cond_dim > 0 else None
        if self.cond_proj is not None:
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        if self.cond_proj is not None and cond is not None:
            s1, b1, s2, b2 = self.cond_proj(cond).unsqueeze(1).chunk(4, dim=-1)
        else:
            s1 = b1 = s2 = b2 = 0.0
        h = self.norm1(x) * (1.0 + s1) + b1
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(attn)
        h2 = self.norm2(x) * (1.0 + s2) + b2
        x = x + self.mlp(h2)
        return x


class LatentTxProjector(nn.Module):
    """Zero-init JSCC power allocator & auxiliary anchor encoder mapping LTX `(z0, z1)`
    to exact `(z_main (128x3x6), z_aux (28x3x6))` wire coordinates."""

    def __init__(self, d_model: int = 384, depth: int = 4, heads: int = 6):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, V9_LAT_H * V9_LAT_W, d_model) * 0.02)
        self.in_proj = nn.Linear(V9_LAT_C * 2 + 1, d_model)
        self.blocks = nn.ModuleList([_AdaLNTransformerBlock(d_model, heads=heads, mlp_ratio=3.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)
        self.log_ch_scale = nn.Parameter(torch.zeros(1, V9_LAT_C, 1, 1))
        self.main_delta = nn.Linear(d_model, V9_LAT_C)
        self.aux_head = nn.Linear(d_model, V9_AUX_C)
        nn.init.zeros_(self.main_delta.weight)
        nn.init.zeros_(self.main_delta.bias)
        nn.init.normal_(self.aux_head.weight, std=0.02)
        nn.init.zeros_(self.aux_head.bias)

    def forward(
        self, z0_norm: torch.Tensor, z1_norm: torch.Tensor, has_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = z1_norm.shape[0]
        n = V9_LAT_H * V9_LAT_W
        z0_tok = z0_norm.flatten(2).transpose(1, 2)
        z1_tok = z1_norm.flatten(2).transpose(1, 2)
        hs_tok = has_state.to(dtype=z1_norm.dtype).view(b, 1, 1).expand(b, n, 1)
        h = self.in_proj(torch.cat([z1_tok, z0_tok, hs_tok], dim=-1)) + self.pos.to(z1_norm.dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        delta_main = self.main_delta(h).transpose(1, 2).reshape(b, V9_LAT_C, V9_LAT_H, V9_LAT_W)
        ch_scale = self.log_ch_scale.clamp(-1.5, 1.5).exp().to(z1_norm.dtype)
        z_main = z1_norm * ch_scale + delta_main
        z_aux = 2.0 * torch.tanh(self.aux_head(h).transpose(1, 2).reshape(b, V9_AUX_C, V9_LAT_H, V9_LAT_W))
        return z_main, z_aux


class LatentRxDenoiser(nn.Module):
    """Cross-GOP confidence- & scene-cut-gated 8-layer JSCC Latent Denoiser Transformer."""

    def __init__(self, d_model: int = 512, depth: int = 8, heads: int = 8):
        super().__init__()
        cond_dim = 2 * V9_GLOBAL_VALUES + 3
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, 128), nn.SiLU(inplace=True), nn.Linear(128, 128))

        gate_in_ch = V9_LAT_C * 3 + V9_AUX_C + 2
        self.compat_gate = nn.Sequential(
            nn.Conv2d(gate_in_ch, 128, 3, padding=1),
            _gn(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )
        nn.init.constant_(self.compat_gate[-1].bias, 1.5)

        in_tok = V9_LAT_C * 4 + V9_AUX_C * 2 + 2
        self.pos = nn.Parameter(torch.randn(1, V9_LAT_H * V9_LAT_W, d_model) * 0.02)
        self.in_proj = nn.Linear(in_tok, d_model)
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(d_model, heads=heads, mlp_ratio=3.0, cond_dim=128) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.z1_head = nn.Linear(d_model, V9_LAT_C)
        self.z0_cold_head = nn.Linear(d_model, V9_LAT_C)
        self.z0_res_head = nn.Linear(d_model, V9_LAT_C)
        nn.init.zeros_(self.z1_head.weight)
        nn.init.zeros_(self.z1_head.bias)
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

        pz0 = z_main.new_zeros((b, V9_LAT_C, V9_LAT_H, V9_LAT_W)) if prev_z0 is None else prev_z0.to(dtype=dt) * hs
        pz1 = z_main.new_zeros((b, V9_LAT_C, V9_LAT_H, V9_LAT_W)) if prev_z1 is None else prev_z1.to(dtype=dt) * hs

        pc_map = prev_conf.to(dtype=dt).view(b, 1, 1, 1).expand(b, 1, V9_LAT_H, V9_LAT_W)
        cc_map = curr_conf.to(dtype=dt).view(b, 1, 1, 1).expand(b, 1, V9_LAT_H, V9_LAT_W)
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
                hs.expand(b, 1, V9_LAT_H, V9_LAT_W),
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

        dz1 = self.z1_head(h).transpose(1, 2).reshape(b, V9_LAT_C, V9_LAT_H, V9_LAT_W)
        z0_cold = self.z0_cold_head(h).transpose(1, 2).reshape(b, V9_LAT_C, V9_LAT_H, V9_LAT_W)
        dz0 = self.z0_res_head(h).transpose(1, 2).reshape(b, V9_LAT_C, V9_LAT_H, V9_LAT_W)

        z1_clean = zm_w + dz1
        z0_clean = gate_lat * pz0 + (1.0 - gate_lat) * z0_cold + dz0
        return z0_clean, z1_clean, z0_cold, gate_lat


class _ReplicateConv3d(nn.Module):
    def __init__(self, ci: int, co: int, k: tuple[int, int, int] = (3, 3, 3)):
        super().__init__()
        self.tp = k[0] // 2
        self.conv = nn.Conv3d(ci, co, k, padding=(0, k[1] // 2, k[2] // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp:
            x = F.pad(x, (0, 0, 0, 0, self.tp, self.tp), mode="replicate")
        return self.conv(x)


class _SEResBlock3d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.n1 = _gn(c)
        self.c1 = _ReplicateConv3d(c, c, (3, 3, 3))
        self.n2 = _gn(c)
        self.c2 = _ReplicateConv3d(c, c, (3, 3, 3))
        se_c = max(8, c // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(c, se_c, 1),
            nn.SiLU(inplace=True),
            nn.Conv3d(se_c, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))
        return x + h * self.se(h)


class NativeResampleNet(nn.Module):
    """Zero-init learned 3D spatial resampler around bicubic resize (`108x192 <-> 96x192`)."""

    def __init__(self, target_size: tuple[int, int], ch: int = 32):
        super().__init__()
        self.target_size = target_size
        self.stem = _ReplicateConv3d(3, ch, (3, 3, 3))
        self.b1 = _SEResBlock3d(ch)
        self.b2 = _SEResBlock3d(ch)
        self.out_norm = _gn(ch)
        self.out_proj = _ReplicateConv3d(ch, 3, (3, 3, 3))
        nn.init.zeros_(self.out_proj.conv.weight)
        nn.init.zeros_(self.out_proj.conv.bias)

    def _run_res(self, video: torch.Tensor) -> torch.Tensor:
        h = self.b1(self.stem(video))
        h = _resize_video(h, self.target_size)
        h = F.silu(self.out_norm(self.b2(h)))
        return self.out_proj(h)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        base = _resize_video(video, self.target_size)
        if self.training and video.requires_grad:
            from torch.utils.checkpoint import checkpoint
            res = checkpoint(self._run_res, video, use_reentrant=False)
        else:
            res = self._run_res(video)
        return base + res


class FullResPixelRefiner(nn.Module):
    """Native 108x192 3D SE-ResNet sharpening spatial detail and polishing fast motion across
    the cross-GOP boundary frame `t=0` (zero-init residual)."""

    def __init__(self, base_ch: int = 32, motion_diff: bool = False):
        super().__init__()
        self.motion_diff = bool(motion_diff)
        self.px_gate = nn.Sequential(
            nn.Conv2d(3 * 3 + 2, 24, 3, padding=1),
            _gn(24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, 3, padding=1),
        )
        nn.init.constant_(self.px_gate[-1].bias, 1.5)

        # rgb_base(3) + prev_seq(3) [+ (rgb_base - prev_seq)(3)] + gate_seq(1) + conf_seq(1)
        in_ch = 11 if self.motion_diff else 8
        n_blocks = 4 if base_ch >= 48 else 3
        self.stem = _ReplicateConv3d(in_ch, base_ch, (3, 3, 3))
        self.body = nn.Sequential(*[_SEResBlock3d(base_ch) for _ in range(n_blocks)])
        self.out_norm = _gn(base_ch)
        self.out_rgb = _ReplicateConv3d(base_ch, 3, (3, 3, 3))
        nn.init.zeros_(self.out_rgb.conv.weight)
        nn.init.zeros_(self.out_rgb.conv.bias)

    def _run_body(self, inp: torch.Tensor) -> torch.Tensor:
        return self.out_rgb(F.silu(self.out_norm(self.body(self.stem(inp)))))

    def forward(
        self,
        rgb_base: torch.Tensor,
        prev_rgb_last: torch.Tensor | None,
        prev_conf: torch.Tensor,
        curr_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, t, h, w = rgb_base.shape
        dt = rgb_base.dtype
        hs = has_state.to(dtype=dt).view(b, 1, 1, 1, 1)

        p0 = rgb_base[:, :, 0] if prev_rgb_last is None else prev_rgb_last.to(dtype=dt)
        c0 = rgb_base[:, :, 0]
        gate_in = torch.cat(
            [
                p0,
                c0,
                (p0 - c0).abs(),
                prev_conf.to(dt).view(b, 1, 1, 1).expand(b, 1, h, w),
                curr_conf.to(dt).view(b, 1, 1, 1).expand(b, 1, h, w),
            ],
            dim=1,
        )
        gate_px = torch.sigmoid(self.px_gate(gate_in)).unsqueeze(2) * hs

        p_t0 = gate_px * p0.unsqueeze(2) + (1.0 - gate_px) * rgb_base[:, :, 0:1]
        prev_seq = torch.cat([p_t0, rgb_base[:, :, :-1]], dim=2)
        gate_seq = torch.cat([gate_px, rgb_base.new_ones((b, 1, t - 1, h, w))], dim=2)
        conf_seq = curr_conf.to(dt).view(b, 1, 1, 1, 1).expand(b, 1, t, h, w)

        if self.motion_diff:
            inp = torch.cat([rgb_base, prev_seq, rgb_base - prev_seq, gate_seq, conf_seq], dim=1)
        else:
            inp = torch.cat([rgb_base, prev_seq, gate_seq, conf_seq], dim=1)

        if self.training and inp.requires_grad:
            from torch.utils.checkpoint import checkpoint
            delta = checkpoint(self._run_body, inp, use_reentrant=False)
        else:
            delta = self._run_body(inp)
        return (rgb_base + delta).clamp(0.0, 1.0), gate_px


# ---------------------------------------------------------------------------
# Full AETV-V9 Codec (`v9-ltx-recurrent-jscc`)
# ---------------------------------------------------------------------------

class AETVV9Codec(nn.Module):
    """AETV-V9: Pretrained Hugging Face LTX-Video 3D VAE + Cross-GOP JSCC Latent Denoiser."""

    architecture = V9_ARCHITECTURE

    def __init__(
        self,
        lora_rank: int = 32,
        tx_dim: int = 384,
        tx_depth: int = 4,
        rx_dim: int = 512,
        rx_depth: int = 8,
        refiner_channels: int = 32,
        full_decoder: bool = False,
        native_resample: bool = False,
        tiny_ltx: bool = False,
        pretrained_ltx: str | Path | None = LTX_REPO,
    ):
        super().__init__()
        self.lora_rank = int(lora_rank)
        self.full_decoder = bool(full_decoder)
        self.native_resample = bool(native_resample)
        self.tiny_ltx = bool(tiny_ltx)
        self.config: dict[str, Any] = {
            "lora_rank": self.lora_rank,
            "tx_dim": int(tx_dim),
            "tx_depth": int(tx_depth),
            "rx_dim": int(rx_dim),
            "rx_depth": int(rx_depth),
            "refiner_channels": int(refiner_channels),
            "full_decoder": self.full_decoder,
            "native_resample": self.native_resample,
            "tiny_ltx": self.tiny_ltx,
        }

        from diffusers import AutoencoderKLLTXVideo

        if self.tiny_ltx:
            self.ltx = AutoencoderKLLTXVideo(
                in_channels=3,
                out_channels=3,
                latent_channels=V9_LAT_C,
                block_out_channels=(32, 32, 32, 32),
                decoder_block_out_channels=(32, 32, 32, 32),
                layers_per_block=(1, 1, 1, 1, 1),
                decoder_layers_per_block=(1, 1, 1, 1, 1),
                spatio_temporal_scaling=(True, True, True, False),
                decoder_spatio_temporal_scaling=(True, True, True, False),
                decoder_inject_noise=(False, False, False, False, False),
                upsample_residual=(False, False, False, False),
                upsample_factor=(1, 1, 1, 1),
                patch_size=4,
                patch_size_t=1,
                decoder_causal=False,
                encoder_causal=True,
            )
            min_ch = 32
        else:
            if pretrained_ltx is not None:
                self.ltx = self._load_pretrained_ltx(pretrained_ltx)
            else:
                self.ltx = AutoencoderKLLTXVideo(
                    in_channels=3,
                    out_channels=3,
                    latent_channels=V9_LAT_C,
                    block_out_channels=(128, 256, 512, 512),
                    decoder_block_out_channels=(128, 256, 512, 512),
                    layers_per_block=(4, 3, 3, 3, 4),
                    decoder_layers_per_block=(4, 3, 3, 3, 4),
                    spatio_temporal_scaling=(True, True, True, False),
                    decoder_spatio_temporal_scaling=(True, True, True, False),
                    decoder_inject_noise=(False, False, False, False, False),
                    upsample_residual=(False, False, False, False),
                    upsample_factor=(1, 1, 1, 1),
                    patch_size=4,
                    patch_size_t=1,
                    decoder_causal=False,
                    encoder_causal=True,
                )
            min_ch = 64

        # Encoder: freeze base weights, inject Conv3d LoRA, unfreeze boundary convs
        for p in self.ltx.encoder.parameters():
            p.requires_grad_(False)
        _inject_conv3d_lora(self.ltx.encoder, rank=self.lora_rank, min_channels=min_ch)
        for mod in (self.ltx.encoder.conv_in, self.ltx.encoder.conv_out):
            for p in mod.parameters():
                p.requires_grad_(True)

        # Decoder: either full unfrozen fine-tuning (full_decoder=True) or Conv3d LoRA
        if self.full_decoder:
            for p in self.ltx.decoder.parameters():
                p.requires_grad_(True)
        else:
            for p in self.ltx.decoder.parameters():
                p.requires_grad_(False)
            _inject_conv3d_lora(self.ltx.decoder, rank=self.lora_rank, min_channels=min_ch)
            for mod in (self.ltx.decoder.conv_in, self.ltx.decoder.conv_out):
                for p in mod.parameters():
                    p.requires_grad_(True)

        # Register LTX per-channel normalization stats cleanly as buffers
        if hasattr(self.ltx, "latents_mean") and self.ltx.latents_mean is not None:
            l_mean = self.ltx.latents_mean.detach().float().view(1, V9_LAT_C, 1, 1)
            l_std = self.ltx.latents_std.detach().float().view(1, V9_LAT_C, 1, 1).clamp_min(1e-4)
        else:
            l_mean = torch.zeros(1, V9_LAT_C, 1, 1)
            l_std = torch.ones(1, V9_LAT_C, 1, 1)
        self.register_buffer("lat_mean", l_mean, persistent=True)
        self.register_buffer("lat_std", l_std, persistent=True)

        # Optional learned native 108x192 <-> 96x192 resampling stem & SR head
        self.in_resample = NativeResampleNet((V9_LTX_HEIGHT, V9_LTX_WIDTH), ch=32) if self.native_resample else None
        self.out_resample = NativeResampleNet((V9_HEIGHT, V9_WIDTH), ch=32) if self.native_resample else None

        # JSCC wire projector, global anchor, cross-GOP latent denoiser, and full-res pixel refiner
        self.tx_proj = LatentTxProjector(d_model=tx_dim, depth=tx_depth, heads=max(2, tx_dim // 64))
        self.global_encoder = nn.Sequential(nn.Linear(15, 64), nn.SiLU(inplace=True), nn.Linear(64, V9_GLOBAL_VALUES))
        nn.init.zeros_(self.global_encoder[-1].weight)
        nn.init.zeros_(self.global_encoder[-1].bias)
        self.rx_denoiser = LatentRxDenoiser(d_model=rx_dim, depth=rx_depth, heads=max(2, rx_dim // 64))
        self.px_refiner = FullResPixelRefiner(base_ch=refiner_channels, motion_diff=self.native_resample)

    @staticmethod
    def _load_pretrained_ltx(repo_or_path: str | Path):
        from diffusers import AutoencoderKLLTXVideo

        p = Path(repo_or_path)
        if p.is_dir() and (p / "vae" / "config.json").is_file():
            return AutoencoderKLLTXVideo.from_pretrained(str(p), subfolder="vae", local_files_only=True)
        if p.is_dir() and (p / "config.json").is_file():
            return AutoencoderKLLTXVideo.from_pretrained(str(p), local_files_only=True)
        cached = _resolve_hf_cache(str(repo_or_path))
        if cached is not None and (cached / "vae" / "config.json").is_file():
            return AutoencoderKLLTXVideo.from_pretrained(str(cached), subfolder="vae", local_files_only=True)
        return AutoencoderKLLTXVideo.from_pretrained(str(repo_or_path), subfolder="vae")

    def adapter_state_dict(self, *, bf16: bool = True) -> dict[str, torch.Tensor]:
        """Return ONLY trainable weights + normalization buffers (omitting frozen LTX base)."""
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
            raise RuntimeError(f"Unexpected keys in V9 adapter checkpoint: {unexpected[:5]}")
        trainable_names = {k for k, p in self.named_parameters() if p.requires_grad}
        missing_trainable = [k for k in missing if k in trainable_names]
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in V9 adapter checkpoint: {missing_trainable[:5]}")

    @torch.no_grad()
    def warm_start_from_v9_checkpoint(self, ckpt_path: str | Path) -> None:
        """Losslessly warm-start an upgraded V9 model (e.g. full_decoder=True, r=64 encoder LoRA,
        native 108p resampling, 64-ch refiner) from an earlier r=32 V9 LTX-JSCC checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src = ckpt["model_state_dict"]
        dst = self.state_dict()
        loaded, merged_dec, expanded_enc = 0, 0, 0

        # 1. Exact key matches (tx_proj, rx_denoiser, global_encoder, lat_mean/std, conv_in/out, px_gate)
        #    When upgrading full_decoder=True, also map old decoder `.base.weight/.bias` -> `.weight/.bias`!
        for k, v in src.items():
            target_k = k
            if self.full_decoder and k.startswith("ltx.decoder.") and ".base." in k:
                target_k = k.replace(".base.", ".")
            if target_k in dst and dst[target_k].shape == v.shape:
                dst[target_k].copy_(v.to(dst[target_k].dtype))
                loaded += 1

        # 2. Expand encoder LoRA weights (e.g. r=32 -> r=64: copy [:r_old], zero-init up[:, r_old:])
        for k, v in src.items():
            if k.startswith("ltx.encoder.") and ".lora_down.weight" in k and k in dst and dst[k].shape != v.shape:
                r_old = v.shape[0]
                up_k = k.replace(".lora_down.weight", ".lora_up.weight")
                dst[k][:r_old].copy_(v.to(dst[k].dtype))
                dst[up_k].zero_()
                dst[up_k][:, :r_old].copy_(src[up_k].to(dst[up_k].dtype))
                expanded_enc += 1

        # 3. If full_decoder=True, merge trained decoder LoRA deltas directly into base Conv3d weights!
        if self.full_decoder:
            for k, down_w in src.items():
                if k.startswith("ltx.decoder.") and ".lora_down.weight" in k:
                    up_k = k.replace(".lora_down.weight", ".lora_up.weight")
                    base_k = k.replace(".lora_down.weight", ".weight")
                    if up_k in src and base_k in dst:
                        # delta_W[co, ci, kt, kh, kw] = sum_r up[co, r, 0, 0, 0] * down[r, ci, kt, kh, kw]
                        up_mat = src[up_k].float().squeeze(-1).squeeze(-1).squeeze(-1)  # (co, r)
                        delta = torch.einsum("or,rihwk->oihwk", up_mat, down_w.float()).to(dst[base_k].device)
                        dst[base_k].copy_((dst[base_k].float() + delta).to(dst[base_k].dtype))
                        merged_dec += 1

        self.load_state_dict(dst, strict=True)
        print(
            f"Warm-started V9 from {ckpt_path} (step={ckpt.get('step')}): "
            f"direct={loaded} tensors, expanded_enc_lora={expanded_enc}, merged_dec_lora={merged_dec}",
            flush=True,
        )

    def _norm_lat(self, z: torch.Tensor) -> torch.Tensor:
        return ((z.float() - self.lat_mean) / self.lat_std).to(z.dtype)

    def _unnorm_lat(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() * self.lat_std + self.lat_mean).to(z.dtype)

    def _to_ltx_res(self, video: torch.Tensor) -> torch.Tensor:
        if self.in_resample is not None:
            return self.in_resample(video).clamp(0.0, 1.0)
        return _resize_video(video, (V9_LTX_HEIGHT, V9_LTX_WIDTH)).clamp(0.0, 1.0)

    def _from_ltx_res(self, video: torch.Tensor) -> torch.Tensor:
        if self.out_resample is not None:
            return self.out_resample(video).clamp(0.0, 1.0)
        return _resize_video(video, (V9_HEIGHT, V9_WIDTH)).clamp(0.0, 1.0)

    def _encode_single_frame_anchor(self, frame_108: torch.Tensor) -> torch.Tensor:
        f96 = self._to_ltx_res(frame_108) * 2.0 - 1.0
        z = self.ltx.encode(f96).latent_dist.mean[:, :, 0]
        return self._norm_lat(z)

    def encode_gop(
        self,
        video: torch.Tensor,
        tx_state: V9TxState | None = None,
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
            # Hard scene-cut auto-reset at TX: prevent old scene from polluting LTX causal z1
            seam_mad = (video[:, :, 0:1].float() - prev_last.float()).abs().mean(dim=(1, 2, 3, 4)).view(b, 1)
            hs = hs * (seam_mad <= 0.18).to(hs.dtype)
            hs5 = hs.view(b, 1, 1, 1, 1)
            anchor = hs5 * prev_last + (1.0 - hs5) * video[:, :, 0:1]

        win9 = torch.cat([anchor, video, video[:, :, -1:], video[:, :, -1:]], dim=2)
        win9_96 = self._to_ltx_res(win9) * 2.0 - 1.0
        z_raw = self.ltx.encode(win9_96).latent_dist.mean
        z0_norm = self._norm_lat(z_raw[:, :, 0])
        z1_norm = self._norm_lat(z_raw[:, :, 1])

        z_main, z_aux = self.tx_proj(z0_norm, z1_norm, hs)

        vf = video.float()
        stats = torch.cat(
            [
                vf.mean(dim=(2, 3, 4)),
                vf.std(dim=(2, 3, 4), unbiased=False),
                vf[:, :, 0].mean(dim=(2, 3)),
                vf[:, :, -1].mean(dim=(2, 3)),
                (vf[:, :, 1:] - vf[:, :, :-1]).std(dim=(2, 3, 4), unbiased=False),
            ],
            dim=1,
        ).to(z_main.dtype)
        g_anchor = 2.0 * torch.tanh(self.global_encoder(stats))

        out_z = torch.cat([z_main.reshape(b, V9_MAIN_VALUES), z_aux.reshape(b, V9_AUX_VALUES), g_anchor], dim=1)
        rms = torch.sqrt(torch.mean(out_z.float() ** 2, dim=1, keepdim=True) + 1e-6)
        y_tx = (out_z.float() / rms).to(video.dtype)
        next_tx = V9TxState(prev_frames=video[:, :, -V9_CTX_FRAMES:].detach())
        if return_latents:
            return y_tx, next_tx, z0_norm.detach(), z1_norm.detach()
        return y_tx, next_tx

    def decode_gop(
        self,
        y_rx: torch.Tensor,
        w_rx: torch.Tensor | None = None,
        rx_state: V9RxState | None = None,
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

        z_main = y_rx[:, :V9_MAIN_VALUES].reshape(b, V9_LAT_C, V9_LAT_H, V9_LAT_W)
        w_main = w_rx[:, :V9_MAIN_VALUES].reshape(b, V9_LAT_C, V9_LAT_H, V9_LAT_W)
        z_aux = y_rx[:, V9_MAIN_VALUES : V9_MAIN_VALUES + V9_AUX_VALUES].reshape(b, V9_AUX_C, V9_LAT_H, V9_LAT_W)
        w_aux = w_rx[:, V9_MAIN_VALUES : V9_MAIN_VALUES + V9_AUX_VALUES].reshape(b, V9_AUX_C, V9_LAT_H, V9_LAT_W)
        g_rx = y_rx[:, V9_MAIN_VALUES + V9_AUX_VALUES :]
        gw_rx = w_rx[:, V9_MAIN_VALUES + V9_AUX_VALUES :]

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
        rec9_96 = ((self.ltx.decode(z_pair).sample + 1.0) * 0.5).clamp(0.0, 1.0)
        rgb_base = self._from_ltx_res(rec9_96[:, :, 1 : 1 + V9_GOP_FRAMES])

        rgb, gate_px = self.px_refiner(rgb_base, prev_rgb_last, prev_conf, curr_conf, has_state)

        with torch.no_grad():
            next_z0 = self._encode_single_frame_anchor(rgb[:, :, -1:].detach())

        next_state = V9RxState(
            prev_z0=next_z0.detach(),
            prev_z1=z1_clean.detach() if detach_state else z1_clean,
            prev_rgb=rgb[:, :, -V9_CTX_FRAMES:].detach() if detach_state else rgb[:, :, -V9_CTX_FRAMES:],
            prev_conf=curr_conf.detach(),
        )
        if return_latents:
            return rgb, next_state, gate_lat, gate_px, z0_cold, z1_clean
        return rgb, next_state, gate_lat, gate_px

    def forward(self, video: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        t = video.shape[2]
        if t % V9_GOP_FRAMES != 0:
            raise ValueError(f"V9 expects frame count divisible by {V9_GOP_FRAMES}, got {t}")
        tx_state, rx_state = None, None
        outs = []
        for g in range(t // V9_GOP_FRAMES):
            gop = video[:, :, g * V9_GOP_FRAMES : (g + 1) * V9_GOP_FRAMES]
            y, tx_state = self.encode_gop(gop, tx_state=tx_state)
            rgb, rx_state, _, _ = self.decode_gop(y, weights, rx_state=rx_state)
            outs.append(rgb)
        return torch.cat(outs, dim=2)
