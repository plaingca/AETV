"""Wire-compatible mobile student codec for 4,800-baud BBFM H3 video (192x108 @ 4 fps).

Pure Conv2d + Linear + PixelShuffle + SDPA architecture (zero Conv3d ops) targeting
Core ML / Apple Neural Engine / Metal real-time deployment while remaining 100%
bit-compatible with the 2,816-float BBFM H3 latent wire format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .v9 import _AdaLNTransformerBlock, _gn
from .v9_h3 import (
    H3LatentRxDenoiser,
    H3LatentTxProjector,
    H3RxState,
    H3TxState,
    H3_AUX_C,
    H3_AUX_VALUES,
    H3_CTX_FRAMES,
    H3_GLOBAL_VALUES,
    H3_GOP_FRAMES,
    H3_HEIGHT,
    H3_LAT_C,
    H3_LAT_H,
    H3_LAT_W,
    H3_MAIN_VALUES,
    H3_N_TOKENS,
    H3_PAD_BOT,
    H3_PAD_HEIGHT,
    H3_PAD_TOP,
    H3_WIDTH,
)

MOBILE_H3_ARCHITECTURE = "bbfm-h3-mobile-student"
DEFAULT_MOBILE_CHECKPOINT = Path("/pool0/aetv_h3_runs/bbfm-h3-mobile-student/best.pt")

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class _ResBlock2d(nn.Module):
    """Standard 2D residual block with GroupNorm + SiLU (ANE/Metal friendly)."""

    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.norm1 = _gn(ch, groups)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = _gn(ch, groups)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class _TemporalMix2d(nn.Module):
    """Causal or bidirectional 1x1 cross-frame mixer using pure 1x1 Conv2d across T frames."""

    def __init__(self, ch: int, n_frames: int = 4, *, causal: bool = False):
        super().__init__()
        self.ch = int(ch)
        self.n_frames = int(n_frames)
        self.causal = bool(causal)
        if self.causal:
            # Mix [curr, prev] per frame so T=1 and T=5 share weights identically.
            self.mix = nn.Conv2d(ch * 2, ch, 1)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)
        else:
            # Jointly mix all 4 GOP frames per spatial location without Conv3d.
            self.norm = _gn(ch * n_frames, max_g=8)
            self.mix = nn.Conv2d(ch * n_frames, ch * n_frames, 1)
            nn.init.zeros_(self.mix.weight)
            nn.init.zeros_(self.mix.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        if self.causal:
            if t == 1:
                prev = x
            else:
                prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
            pair = torch.cat([x, prev], dim=2).reshape(b * t, 2 * c, h, w)
            res = self.mix(F.silu(pair)).reshape(b, t, c, h, w)
            return x + res
        flat = x.reshape(b, t * c, h, w)
        res = self.mix(F.silu(self.norm(flat))).reshape(b, t, c, h, w)
        return x + res


class MobileH3Encoder(nn.Module):
    """Lightweight causal 2D-CNN + Spatio-Temporal ViT encoder producing H3 (z0, z1) latents."""

    def __init__(
        self,
        base_ch: int = 48,
        vit_dim: int = 320,
        vit_depth: int = 4,
        vit_heads: int = 8,
    ):
        super().__init__()
        c0 = int(base_ch)       # 48
        c1 = c0 * 2             # 96
        c2 = c0 * 4             # 192
        c3 = int(vit_dim)       # 320

        self.stem = nn.Conv2d(3, c0, 3, stride=2, padding=1)  # 112x192 -> 56x96
        self.stage0 = nn.Sequential(_ResBlock2d(c0), _ResBlock2d(c0))
        self.down1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)  # 56x96 -> 28x48
        self.stage1 = nn.Sequential(_ResBlock2d(c1), _ResBlock2d(c1))
        self.tmix1 = _TemporalMix2d(c1, causal=True)

        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)  # 28x48 -> 14x24
        self.stage2 = nn.Sequential(_ResBlock2d(c2), _ResBlock2d(c2))
        self.tmix2 = _TemporalMix2d(c2, causal=True)

        self.down3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)  # 14x24 -> 7x12
        self.stage3 = nn.Sequential(_ResBlock2d(c3), _ResBlock2d(c3))
        self.tmix3 = _TemporalMix2d(c3, causal=True)

        self.pos5 = nn.Parameter(torch.randn(1, 5, H3_N_TOKENS, c3) * 0.02)
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(c3, heads=vit_heads, mlp_ratio=3.0) for _ in range(vit_depth)]
        )
        self.norm = nn.LayerNorm(c3)

        # z0 head maps frame 0 tokens -> (24, 7, 12); z1 head maps pooled frames 1..4 -> (24, 7, 12)
        self.z0_head = nn.Conv2d(c3, H3_LAT_C, 1)
        self.z1_pool = nn.Linear(c3 * 4, c3)
        self.z1_head = nn.Conv2d(c3, H3_LAT_C, 1)

    def _encode_frames_trunk(self, x_in: torch.Tensor) -> torch.Tensor:
        # x_in: (B, 3, T, 112, 192) -> returns (B, T, C3, 7, 12)
        b, _, t, h, w = x_in.shape
        x2d = x_in.permute(0, 2, 1, 3, 4).reshape(b * t, 3, h, w)
        f0 = self.stage0(F.silu(self.stem(x2d)))
        f1 = self.stage1(F.silu(self.down1(f0)))
        f1 = self.tmix1(f1.reshape(b, t, -1, f1.shape[-2], f1.shape[-1])).reshape(b * t, -1, f1.shape[-2], f1.shape[-1])

        f2 = self.stage2(F.silu(self.down2(f1)))
        f2 = self.tmix2(f2.reshape(b, t, -1, f2.shape[-2], f2.shape[-1])).reshape(b * t, -1, f2.shape[-2], f2.shape[-1])

        f3 = self.stage3(F.silu(self.down3(f2)))
        return self.tmix3(f3.reshape(b, t, -1, H3_LAT_H, H3_LAT_W))

    def encode_single_frame(self, x_in: torch.Tensor) -> torch.Tensor:
        """Encode 1 frame (B, 3, 1, 112, 192) -> normalized z0 anchor (B, 24, 7, 12)."""
        b = x_in.shape[0]
        feat = self._encode_frames_trunk(x_in)  # (B, 1, C3, 7, 12)
        tok = feat[:, 0].flatten(2).transpose(1, 2) + self.pos5[:, 0]  # (B, 84, C3)
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok).transpose(1, 2).reshape(b, -1, H3_LAT_H, H3_LAT_W)
        return self.z0_head(tok)

    def forward(self, win5_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 5-frame causal window (B, 3, 5, 112, 192) -> (z0_norm, z1_norm)."""
        b = win5_in.shape[0]
        feats = self._encode_frames_trunk(win5_in)  # (B, 5, C3, 7, 12)
        toks = feats.flatten(3).transpose(2, 3) + self.pos5  # (B, 5, 84, C3)
        toks = toks.reshape(b, 5 * H3_N_TOKENS, -1)
        for blk in self.blocks:
            toks = blk(toks)
        toks = self.norm(toks).reshape(b, 5, H3_N_TOKENS, -1)

        f0 = toks[:, 0].transpose(1, 2).reshape(b, -1, H3_LAT_H, H3_LAT_W)
        z0 = self.z0_head(f0)

        f14_cat = toks[:, 1:].permute(0, 2, 1, 3).reshape(b, H3_N_TOKENS, -1)
        f14 = F.silu(self.z1_pool(f14_cat)).transpose(1, 2).reshape(b, -1, H3_LAT_H, H3_LAT_W)
        z1 = self.z1_head(f14)
        return z0, z1


class _UpsampleStage2d(nn.Module):
    """PixelShuffle 2x upsample + 2D ResBlocks + optional 4-frame temporal mixer."""

    def __init__(self, in_ch: int, out_ch: int, *, n_res: int = 2, temporal_mix: bool = True):
        super().__init__()
        self.up_conv = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)
        self.res = nn.Sequential(*[_ResBlock2d(out_ch) for _ in range(n_res)])
        self.tmix = _TemporalMix2d(out_ch, n_frames=H3_GOP_FRAMES, causal=False) if temporal_mix else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, in_ch, H, W)
        b, t, c, h, w = x.shape
        y = self.ps(self.up_conv(F.silu(x.reshape(b * t, c, h, w))))
        y = self.res(y).reshape(b, t, -1, h * 2, w * 2)
        if self.tmix is not None:
            y = self.tmix(y)
        return y


class MobileSeamRefiner2d(nn.Module):
    """Pure-2D confidence- & scene-cut-gated full-res refiner and seam polisher."""

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.constant_(self.gate_net[-1].bias, 1.5)

        self.in_conv = nn.Conv2d(7, base_ch, 3, padding=1)
        self.body = nn.Sequential(_ResBlock2d(base_ch), _ResBlock2d(base_ch))
        self.tmix = _TemporalMix2d(base_ch, n_frames=H3_GOP_FRAMES, causal=False)
        self.out_conv = nn.Conv2d(base_ch, 3, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        rgb_base: torch.Tensor,
        prev_rgb_last: torch.Tensor | None,
        prev_conf: torch.Tensor,
        curr_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # rgb_base: (B, 3, 4, 108, 192)
        b, _, t, h, w = rgb_base.shape
        dt = rgb_base.dtype
        hs = has_state.to(dtype=dt).view(b, 1, 1, 1)
        prev = rgb_base[:, :, 0] if prev_rgb_last is None else prev_rgb_last.to(dtype=dt)
        pc = prev_conf.to(dtype=dt).view(b, 1, 1, 1).expand(b, 1, h, w)
        cc = curr_conf.to(dtype=dt).view(b, 1, 1, 1).expand(b, 1, h, w)

        gate_in = torch.cat([rgb_base[:, :, 0], prev, pc, cc], dim=1)
        gate = torch.sigmoid(self.gate_net(gate_in)) * hs  # (B, 1, H, W)

        # Build per-frame context tensor: frame 0 uses gated prev_rgb_last; frames 1..3 use prior decoded frame
        prev_frames = torch.cat(
            [
                (gate * prev + (1.0 - gate) * rgb_base[:, :, 0]).unsqueeze(2),
                rgb_base[:, :, :-1],
            ],
            dim=2,
        )
        conf_plane = torch.cat(
            [gate.unsqueeze(2), cc.unsqueeze(2).expand(b, 1, t - 1, h, w)],
            dim=2,
        )
        inp = torch.cat([rgb_base, prev_frames, conf_plane], dim=1)  # (B, 7, 4, H, W)
        inp2d = inp.permute(0, 2, 1, 3, 4).reshape(b * t, 7, h, w)
        feat = self.body(F.silu(self.in_conv(inp2d))).reshape(b, t, -1, h, w)
        feat = self.tmix(feat).reshape(b * t, -1, h, w)
        delta = self.out_conv(F.silu(feat)).reshape(b, t, 3, h, w).permute(0, 2, 1, 3, 4)
        out = (rgb_base + delta).clamp(0.0, 1.0)
        return out, gate.unsqueeze(2)


class MobileH3Decoder(nn.Module):
    """Lightweight 8-layer ViT + 2D PixelShuffle decoder reconstructing 4 frames from [z0, z1]."""

    def __init__(
        self,
        vit_dim: int = 512,
        vit_depth: int = 8,
        vit_heads: int = 8,
    ):
        super().__init__()
        self.vit_dim = int(vit_dim)
        self.in_proj = nn.Linear(H3_LAT_C, vit_dim)
        self.pos = nn.Parameter(torch.randn(1, 2 * H3_N_TOKENS, vit_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(vit_dim, heads=vit_heads, mlp_ratio=4.0) for _ in range(vit_depth)]
        )
        self.norm = nn.LayerNorm(vit_dim)

        c0 = 384
        self.expand_frames = nn.Linear(vit_dim * 2, H3_GOP_FRAMES * c0)
        self.base_res = _ResBlock2d(c0)
        self.base_tmix = _TemporalMix2d(c0, n_frames=H3_GOP_FRAMES, causal=False)

        self.up1 = _UpsampleStage2d(c0, 256, n_res=2, temporal_mix=True)   # 7x12 -> 14x24
        self.up2 = _UpsampleStage2d(256, 160, n_res=2, temporal_mix=True)  # 14x24 -> 28x48
        self.up3 = _UpsampleStage2d(160, 96, n_res=2, temporal_mix=False)  # 28x48 -> 56x96
        self.up4 = _UpsampleStage2d(96, 48, n_res=1, temporal_mix=False)   # 56x96 -> 112x192
        self.rgb_head = nn.Conv2d(48, 3, 3, padding=1)

    def forward(self, z0_clean: torch.Tensor, z1_clean: torch.Tensor) -> torch.Tensor:
        """Decode normalized (z0_clean, z1_clean) each (B, 24, 7, 12) -> RGB (B, 3, 4, 108, 192)."""
        b = z0_clean.shape[0]
        t0 = z0_clean.flatten(2).transpose(1, 2)  # (B, 84, 24)
        t1 = z1_clean.flatten(2).transpose(1, 2)
        toks = self.in_proj(torch.cat([t0, t1], dim=1)) + self.pos  # (B, 168, vit_dim)
        for blk in self.blocks:
            toks = blk(toks)
        toks = self.norm(toks)

        pair = torch.cat([toks[:, :H3_N_TOKENS], toks[:, H3_N_TOKENS:]], dim=-1)  # (B, 84, 2*vit_dim)
        f = self.expand_frames(pair).reshape(b, H3_N_TOKENS, H3_GOP_FRAMES, -1)
        f = f.permute(0, 2, 3, 1).reshape(b, H3_GOP_FRAMES, -1, H3_LAT_H, H3_LAT_W)
        f = self.base_res(f.reshape(b * H3_GOP_FRAMES, -1, H3_LAT_H, H3_LAT_W)).reshape(
            b, H3_GOP_FRAMES, -1, H3_LAT_H, H3_LAT_W
        )
        f = self.base_tmix(f)

        f = self.up1(f)
        f = self.up2(f)
        f = self.up3(f)
        f = self.up4(f)
        rgb_pad = torch.sigmoid(self.rgb_head(F.silu(f.reshape(b * H3_GOP_FRAMES, -1, H3_PAD_HEIGHT, H3_WIDTH))))
        rgb_pad = rgb_pad.reshape(b, H3_GOP_FRAMES, 3, H3_PAD_HEIGHT, H3_WIDTH).permute(0, 2, 1, 3, 4)
        return rgb_pad[:, :, :, H3_PAD_TOP : H3_PAD_TOP + H3_HEIGHT, :]


class MobileH3JSCC(nn.Module):
    """Standalone wire-compatible mobile student JSCC codec (exact 2,816-float BBFM interface)."""

    architecture = MOBILE_H3_ARCHITECTURE

    def __init__(
        self,
        *,
        enc_base_ch: int = 48,
        enc_vit_dim: int = 320,
        enc_vit_depth: int = 4,
        dec_vit_dim: int = 512,
        dec_vit_depth: int = 8,
        tx_dim: int = 256,
        tx_depth: int = 4,
        rx_dim: int = 384,
        rx_depth: int = 8,
        refiner_ch: int = 32,
    ):
        super().__init__()
        self.height = H3_HEIGHT
        self.width = H3_WIDTH
        self.config: dict[str, Any] = {
            "enc_base_ch": int(enc_base_ch),
            "enc_vit_dim": int(enc_vit_dim),
            "enc_vit_depth": int(enc_vit_depth),
            "dec_vit_dim": int(dec_vit_dim),
            "dec_vit_depth": int(dec_vit_depth),
            "tx_dim": int(tx_dim),
            "tx_depth": int(tx_depth),
            "rx_dim": int(rx_dim),
            "rx_depth": int(rx_depth),
            "refiner_ch": int(refiner_ch),
        }

        self.register_buffer("im_mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)

        self.encoder = MobileH3Encoder(
            base_ch=enc_base_ch, vit_dim=enc_vit_dim, vit_depth=enc_vit_depth
        )
        self.tx_proj = H3LatentTxProjector(
            d_model=tx_dim, depth=tx_depth, heads=max(2, tx_dim // 32),
            lat_h=H3_LAT_H, lat_w=H3_LAT_W, aux_c=H3_AUX_C,
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(33, 96),
            nn.SiLU(inplace=True),
            nn.Linear(96, H3_GLOBAL_VALUES),
        )
        self.rx_denoiser = H3LatentRxDenoiser(
            d_model=rx_dim, depth=rx_depth, heads=max(2, rx_dim // 48),
            lat_h=H3_LAT_H, lat_w=H3_LAT_W, aux_c=H3_AUX_C, global_values=H3_GLOBAL_VALUES,
        )
        self.decoder = MobileH3Decoder(
            vit_dim=dec_vit_dim, vit_depth=dec_vit_depth
        )
        self.px_refiner = MobileSeamRefiner2d(base_ch=refiner_ch)

    def _to_input(self, x01: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x01.shape
        flat = x01.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        padded = F.pad(flat, (0, 0, H3_PAD_TOP, H3_PAD_BOT), mode="reflect")
        padded = padded.view(b, t, c, H3_PAD_HEIGHT, w).permute(0, 2, 1, 3, 4)
        return (padded.float() - self.im_mean) / self.im_std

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

        win5 = torch.cat([anchor, video], dim=2)
        z0_norm, z1_norm = self.encoder(self._to_input(win5))
        z_main, z_aux = self.tx_proj(z0_norm, z1_norm, hs)

        vf = video.float()
        thumb = F.adaptive_avg_pool2d(vf.mean(dim=2), (2, 3)).flatten(1)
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

        out_z = torch.cat([z_main.reshape(b, H3_MAIN_VALUES), z_aux.reshape(b, H3_AUX_VALUES), g_anchor], dim=1)
        rms = torch.sqrt(torch.mean(out_z.float() ** 2, dim=1, keepdim=True) + 1e-6)
        y_tx = (out_z.float() / rms).to(video.dtype)
        next_tx = H3TxState(prev_frames=video[:, :, -H3_CTX_FRAMES:].detach())
        if return_latents:
            return y_tx, next_tx, z0_norm, z1_norm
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

        z_main = y_rx[:, :H3_MAIN_VALUES].reshape(b, H3_LAT_C, H3_LAT_H, H3_LAT_W)
        w_main = w_rx[:, :H3_MAIN_VALUES].reshape(b, H3_LAT_C, H3_LAT_H, H3_LAT_W)
        z_aux = y_rx[:, H3_MAIN_VALUES : H3_MAIN_VALUES + H3_AUX_VALUES].reshape(b, H3_AUX_C, H3_LAT_H, H3_LAT_W)
        w_aux = w_rx[:, H3_MAIN_VALUES : H3_MAIN_VALUES + H3_AUX_VALUES].reshape(b, H3_AUX_C, H3_LAT_H, H3_LAT_W)
        g_rx = y_rx[:, H3_MAIN_VALUES + H3_AUX_VALUES :]
        gw_rx = w_rx[:, H3_MAIN_VALUES + H3_AUX_VALUES :]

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

        rgb_base = self.decoder(z0_clean, z1_clean)
        rgb, gate_px = self.px_refiner(rgb_base, prev_rgb_last, prev_conf, curr_conf, has_state)

        with torch.no_grad():
            next_z0 = self.encoder.encode_single_frame(self._to_input(rgb[:, :, -1:].detach()))

        next_state = H3RxState(
            prev_z0=next_z0.detach(),
            prev_z1=z1_clean.detach() if detach_state else z1_clean,
            prev_rgb=rgb[:, :, -H3_CTX_FRAMES:].detach() if detach_state else rgb[:, :, -H3_CTX_FRAMES:],
            prev_conf=curr_conf.detach(),
        )
        if return_latents:
            return rgb, next_state, gate_lat, gate_px, z0_cold, z1_clean
        return rgb, next_state, gate_lat, gate_px


class MobileH3BBFMCodec:
    """Standalone inference wrapper for MobileH3JSCC (no H3-VisualVAE weights needed)."""

    def __init__(self, checkpoint: str | Path | None = None, device: str = "auto"):
        ckpt_path = Path(checkpoint or DEFAULT_MOBILE_CHECKPOINT).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Mobile H3 checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = payload.get("model_config", {})
        state = payload.get("model_state_dict", payload)

        dev_name = "cuda" if (device in ("auto", "directml") and torch.cuda.is_available()) else (
            "cpu" if device in ("auto", "directml") else device
        )
        self.device = torch.device(dev_name)
        self.checkpoint_path = ckpt_path
        self.codec = MobileH3JSCC(**cfg)
        self.codec.load_state_dict(state, strict=True)
        self.codec.eval().to(self.device)
        self.provider = "PyTorch CUDA (fp32)" if self.device.type == "cuda" else "PyTorch CPU"
        self._tx_state: H3TxState | None = None
        self._rx_state: H3RxState | None = None

    def reset(self) -> None:
        self._tx_state = None
        self._rx_state = None

    def encode_gop(self, frames: np.ndarray) -> np.ndarray:
        arr = np.asarray(frames)
        if arr.shape != (H3_GOP_FRAMES, H3_HEIGHT, H3_WIDTH, 3):
            raise ValueError(f"Expected ({H3_GOP_FRAMES}, {H3_HEIGHT}, {H3_WIDTH}, 3) RGB frames, got {arr.shape}")
        t = (
            torch.from_numpy(np.ascontiguousarray(arr))
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
            / 255.0
        )
        with torch.inference_mode():
            y, self._tx_state = self.codec.encode_gop(t, tx_state=self._tx_state)
        return y[0].detach().float().cpu().numpy().astype(np.float32)

    def decode_gop(self, y_rx: np.ndarray, w_rx: np.ndarray | None = None) -> np.ndarray:
        yv = torch.from_numpy(np.ascontiguousarray(np.asarray(y_rx, dtype=np.float32).reshape(1, 2816))).to(
            device=self.device, dtype=torch.float32
        )
        wv = (
            torch.ones_like(yv)
            if w_rx is None
            else torch.from_numpy(np.ascontiguousarray(np.asarray(w_rx, dtype=np.float32).reshape(1, 2816))).to(
                device=self.device, dtype=torch.float32
            )
        )
        with torch.inference_mode():
            rgb, self._rx_state, _, _ = self.codec.decode_gop(yv, wv, rx_state=self._rx_state)
        out = rgb[0].detach().float().clamp(0.0, 1.0).mul(255.0).round().byte()
        return out.permute(1, 2, 3, 0).cpu().numpy()
