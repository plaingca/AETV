"""AETV-V9-H3 V2 (`v9-h3-v2-widepipe-jscc`): Zero-regression Wide-Pipe residual extension
on top of converged AETVH3Codec (V1) over the exact 2,816-float BBFM `VIDEO_PROTECTION` wire
format (192x108 @ 4 fps).

Design principle:
  At step 0, `load_from_v1_checkpoint()` copies 100% of V1 weights (`enc_lora` 32->64 rank-padded,
  `dec_lora` 16->48 rank-padded, boundary convs/embedders, `tx_proj`, `global_encoder`,
  `rx_denoiser`, `px_refiner`) and sets all new Wide-Pipe residual heads to zero (or tiny 1e-4
  on `px_enhancer.out_rgb`), guaranteeing >= V1 PSNR (27.72 dB clean_pcm) from Step 0:
    1. `tx_wide` (14M): fuses 1024-ch pre-`conv_out` H3 features + direct 108p 3D PixelDetailStem
       + recurrent `prev_z1` to output residual `dz_main`, `dz_aux`, `dg_res`, and `sp_power`.
    2. `rx_wide` (28M): fuses V1 denoiser outputs, raw reliability-weighted latents, and
       persistent `64`-ch recurrent spatial state `prev_h` to output residual `ddz0`, `ddz1`,
       `rx_lat_feat`, and bottlenecked LayerScaled `vit_inject` (breaking the 24-ch ViT input).
    3. `px_enhancer` (9M): 3-scale 3D U-Net (`ch=[64,128,192]`) refining V1 `px_refiner` output
       using bidirectional motion diffs, spatial `(w_mean, w_min)`, `rx_lat_feat`, and `ViT3D` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from aetv.v9 import FullResPixelRefiner, _AdaLNTransformerBlock, _ReplicateConv3d, _gn
from aetv.v9_h3 import (
    DEFAULT_H3_VAE_DIR,
    H3LatentRxDenoiser,
    H3LatentTxProjector,
    H3_AUX_C,
    H3_CTX_FRAMES,
    H3_FPS,
    H3_GLOBAL_VALUES,
    H3_GOP_FRAMES,
    H3_HEIGHT,
    H3_LAT_C,
    H3_LAT_H,
    H3_LAT_W,
    H3_ROPE_REF,
    H3_WIDTH,
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _inject_h3_encoder_lora,
    _inject_h3_vit_lora,
    _install_h3_hooks,
    _load_h3_backbone,
)

H3_V2_ARCHITECTURE = "v9-h3-v2-widepipe-jscc"


@dataclass(frozen=True)
class H3TxStateV2:
    prev_frames: torch.Tensor          # (B, 3, 1, 108, 192)
    prev_z1: torch.Tensor | None = None  # (B, 24, 7, 12)

    def detach(self) -> "H3TxStateV2":
        return H3TxStateV2(
            self.prev_frames.detach(),
            None if self.prev_z1 is None else self.prev_z1.detach(),
        )


@dataclass(frozen=True)
class H3RxStateV2:
    prev_z0: torch.Tensor     # (B, 24, 7, 12)
    prev_z1: torch.Tensor     # (B, 24, 7, 12)
    prev_h: torch.Tensor      # (B, state_ch, 7, 12)
    prev_rgb: torch.Tensor    # (B, 3, 1, 108, 192)
    prev_conf: torch.Tensor   # (B, 1)

    def detach(self) -> "H3RxStateV2":
        return H3RxStateV2(
            self.prev_z0.detach(),
            self.prev_z1.detach(),
            self.prev_h.detach(),
            self.prev_rgb.detach(),
            self.prev_conf.detach(),
        )


class H3WideTxResidual(nn.Module):
    """TX Wide-Pipe residual extension combining 1,024-ch pre-`conv_out` H3 features,
    a direct 3D pixel-detail stem on the 108p GOP frames, and recurrent `prev_z1`."""

    def __init__(
        self,
        d_model: int = 384,
        depth: int = 6,
        heads: int = 6,
        lat_h: int = H3_LAT_H,
        lat_w: int = H3_LAT_W,
        aux_c: int = H3_AUX_C,
        global_values: int = H3_GLOBAL_VALUES,
        pre_ch: int = 1024,
        px_stem_ch: int = 192,
    ):
        super().__init__()
        self.lat_h = int(lat_h)
        self.lat_w = int(lat_w)
        self.n_tokens = self.lat_h * self.lat_w
        self.aux_c = int(aux_c)
        self.global_values = int(global_values)

        # Direct 112x192x4 -> 7x12x1 pixel-detail stem (bypassing frozen H3 encoder bottleneck)
        self.px_stem = nn.Sequential(
            nn.Conv3d(3, 32, 3, stride=(1, 2, 2), padding=1),
            _gn(32),
            nn.SiLU(inplace=True),
            nn.Conv3d(32, 64, 3, stride=(2, 2, 2), padding=1),
            _gn(64),
            nn.SiLU(inplace=True),
            nn.Conv3d(64, 128, 3, stride=(2, 2, 2), padding=1),
            _gn(128),
            nn.SiLU(inplace=True),
            nn.Conv3d(128, px_stem_ch, 3, stride=(1, 2, 2), padding=1),
            _gn(px_stem_ch),
            nn.SiLU(inplace=True),
        )
        self.h_pre_norm = nn.LayerNorm(pre_ch * 2)
        self.px_norm = nn.LayerNorm(px_stem_ch)

        in_dim = H3_LAT_C * 3 + 2 + pre_ch * 2 + px_stem_ch
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [_AdaLNTransformerBlock(d_model, heads=heads, mlp_ratio=3.0) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(d_model)

        self.dz_main = nn.Linear(d_model, H3_LAT_C)
        self.dz_aux = nn.Linear(d_model, self.aux_c)
        self.dg_res = nn.Linear(d_model, self.global_values)
        self.sp_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(inplace=True),
            nn.Linear(d_model // 2, 1),
        )
        for head in (self.dz_main, self.dz_aux, self.dg_res, self.sp_head[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        z_main_v1: torch.Tensor,
        z_aux_v1: torch.Tensor,
        z0_norm: torch.Tensor,
        z1_norm: torch.Tensor,
        has_state: torch.Tensor,
        h_pre_0: torch.Tensor,
        h_pre_1: torch.Tensor,
        gop_pad: torch.Tensor,
        prev_z1: torch.Tensor | None = None,
        has_prev_z1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = z1_norm.shape[0]
        dt = z1_norm.dtype
        z0_tok = z0_norm.flatten(2).transpose(1, 2)
        z1_tok = z1_norm.flatten(2).transpose(1, 2)
        if prev_z1 is None:
            pz1_tok = z1_tok.new_zeros(z1_tok.shape)
            hpz1 = z1_tok.new_zeros((b, self.n_tokens, 1))
        else:
            pz1_tok = prev_z1.to(dtype=dt).flatten(2).transpose(1, 2)
            hp_flag = has_state if has_prev_z1 is None else has_prev_z1
            hpz1 = hp_flag.to(dtype=dt).view(b, 1, 1).expand(b, self.n_tokens, 1)
            pz1_tok = pz1_tok * hpz1
        hs_tok = has_state.to(dtype=dt).view(b, 1, 1).expand(b, self.n_tokens, 1)

        hp_cat = self.h_pre_norm(
            torch.cat(
                [h_pre_1.to(dt).flatten(2).transpose(1, 2), h_pre_0.to(dt).flatten(2).transpose(1, 2)],
                dim=-1,
            )
        )
        px_feat = self.px_stem(gop_pad.to(dtype=dt)).squeeze(2)
        px_tok = self.px_norm(px_feat.flatten(2).transpose(1, 2))

        h = (
            self.in_proj(torch.cat([z1_tok, z0_tok, pz1_tok, hs_tok, hpz1, hp_cat, px_tok], dim=-1))
            + self.pos.to(dt)
        )
        for blk in self.blocks:
            if self.training and h.requires_grad:
                h = torch_checkpoint(blk, h, None, use_reentrant=False)
            else:
                h = blk(h)
        h = self.norm(h)

        z_main = z_main_v1 + self.dz_main(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        z_aux = z_aux_v1 + self.dz_aux(h).transpose(1, 2).reshape(b, self.aux_c, self.lat_h, self.lat_w)
        dg_res = self.dg_res(h.mean(dim=1))

        sp = torch.exp(torch.tanh(self.sp_head(h)) * 0.42).transpose(1, 2).reshape(
            b, 1, self.lat_h, self.lat_w
        )
        sp = sp / sp.float().pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-4)
        z_main = z_main * sp.to(dt)
        z_aux = z_aux * sp.to(dt)
        return z_main, z_aux, dg_res


class H3WideRxResidual(nn.Module):
    """RX Wide-Pipe residual denoiser with persistent cross-GOP state `prev_h` and
    bottlenecked LayerScaled `vit_inject_z0/z1` into `ViT3DDecoder`."""

    def __init__(
        self,
        d_model: int = 512,
        depth: int = 8,
        heads: int = 8,
        state_ch: int = 64,
        rx_feat_ch: int = 64,
        vit_dim: int = 2048,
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
        self.state_ch = int(state_ch)
        self.rx_feat_ch = int(rx_feat_ch)
        self.global_values = int(global_values)

        cond_dim = 2 * self.global_values + 3
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 192), nn.SiLU(inplace=True), nn.Linear(192, 192)
        )

        # z1_v1(24) + z0_v1(24) + z_main*w(24) + w_main(24) + z_aux*w(9) + w_aux(9) + g_ph(64) + gate(1) + hs(1) = 180
        in_tok = H3_LAT_C * 4 + self.aux_c * 2 + self.state_ch + 2
        self.in_proj = nn.Linear(in_tok, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                _AdaLNTransformerBlock(d_model, heads=heads, mlp_ratio=3.0, cond_dim=192)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

        self.ddz1_head = nn.Linear(d_model, H3_LAT_C)
        self.ddz0_head = nn.Linear(d_model, H3_LAT_C)
        self.ddz0_cold_head = nn.Linear(d_model, H3_LAT_C)
        self.state_head = nn.Linear(d_model, self.state_ch)
        self.rx_feat_head = nn.Linear(d_model, self.rx_feat_ch)

        self.vit_inject_z0 = nn.Linear(d_model, vit_dim)
        self.vit_inject_z1 = nn.Linear(d_model, vit_dim)

        for head in (
            self.ddz1_head,
            self.ddz0_head,
            self.ddz0_cold_head,
            self.vit_inject_z0,
            self.vit_inject_z1,
        ):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        z0_v1: torch.Tensor,
        z1_v1: torch.Tensor,
        z0_cold_v1: torch.Tensor,
        gate_lat: torch.Tensor,
        z_main: torch.Tensor,
        w_main: torch.Tensor,
        z_aux: torch.Tensor,
        w_aux: torch.Tensor,
        g_rx: torch.Tensor,
        gw_rx: torch.Tensor,
        prev_h: torch.Tensor | None,
        prev_conf: torch.Tensor,
        curr_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        b = z_main.shape[0]
        dt = z_main.dtype
        hs = has_state.to(dtype=dt).view(b, 1, 1, 1)
        ph = (
            z_main.new_zeros((b, self.state_ch, self.lat_h, self.lat_w))
            if prev_h is None
            else prev_h.to(dtype=dt) * hs
        )
        g_ph = ph * gate_lat.to(dtype=dt)

        tok_in = (
            torch.cat(
                [
                    z1_v1.to(dt),
                    z0_v1.to(dt),
                    z_main * w_main,
                    w_main,
                    z_aux * w_aux,
                    w_aux,
                    g_ph,
                    gate_lat.to(dt),
                    hs.expand(b, 1, self.lat_h, self.lat_w),
                ],
                dim=1,
            )
            .flatten(2)
            .transpose(1, 2)
        )
        cond_vec = self.cond_mlp(
            torch.cat(
                [
                    g_rx * gw_rx,
                    gw_rx,
                    curr_conf.to(dt),
                    prev_conf.to(dt),
                    has_state.to(dt).view(b, 1),
                ],
                dim=1,
            )
        )
        h = self.in_proj(tok_in) + self.pos.to(dt)
        for blk in self.blocks:
            if self.training and h.requires_grad:
                h = torch_checkpoint(blk, h, cond_vec, use_reentrant=False)
            else:
                h = blk(h, cond_vec)
        h = self.norm(h)

        z1_clean = z1_v1 + self.ddz1_head(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        z0_clean = z0_v1 + self.ddz0_head(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        z0_cold = z0_cold_v1 + self.ddz0_cold_head(h).transpose(1, 2).reshape(b, H3_LAT_C, self.lat_h, self.lat_w)

        next_h = 2.0 * torch.tanh(
            self.state_head(h).transpose(1, 2).reshape(b, self.state_ch, self.lat_h, self.lat_w)
        )
        rx_lat_feat = self.rx_feat_head(h).transpose(1, 2).reshape(
            b, self.rx_feat_ch, self.lat_h, self.lat_w
        )
        vit_delta = 0.01 * torch.cat(
            [self.vit_inject_z0(h), self.vit_inject_z1(h)], dim=1
        )
        return z0_clean, z1_clean, z0_cold, next_h, rx_lat_feat, vit_delta


class _NAFSEBlock3d(nn.Module):
    def __init__(self, c: int, expansion: int = 2):
        super().__init__()
        mid = c * expansion
        self.norm1 = _gn(c)
        self.pw1 = nn.Conv3d(c, mid, 1)
        self.dw = nn.Conv3d(mid, mid, (3, 3, 3), padding=0, groups=mid)
        self.pw2 = nn.Conv3d(mid // 2, c, 1)
        self.norm2 = _gn(c)
        self.c3 = _ReplicateConv3d(c, c, (1, 3, 3))
        se_c = max(8, c // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(c, se_c, 1),
            nn.SiLU(inplace=True),
            nn.Conv3d(se_c, c, 1),
            nn.Sigmoid(),
        )
        self.beta = nn.Parameter(torch.ones(1, c, 1, 1, 1))
        self.gamma = nn.Parameter(torch.ones(1, c, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw1(self.norm1(x))
        h = F.pad(h, (1, 1, 1, 1, 0, 0), mode="reflect")
        h = F.pad(h, (0, 0, 0, 0, 1, 1), mode="replicate")
        h = self.dw(h)
        h1, h2 = h.chunk(2, dim=1)
        h = self.pw2(h1 * h2)
        x = x + h * self.beta
        h_sp = self.c3(F.silu(self.norm2(x)))
        return x + h_sp * self.se(h_sp) * self.gamma


class _ResBlock3d(nn.Module):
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


class FullResPixelEnhancerV2(nn.Module):
    """3-scale 108x192 3D U-Net video restoration enhancer applied after V1 `px_refiner`."""

    def __init__(
        self,
        ch0: int = 64,
        ch1: int = 128,
        ch2: int = 192,
        rx_feat_ch: int = 64,
        vit_dim: int = 2048,
        vit_feat_ch: int = 48,
        lat_h: int = H3_LAT_H,
        lat_w: int = H3_LAT_W,
    ):
        super().__init__()
        self.lat_h = int(lat_h)
        self.lat_w = int(lat_w)
        self.vit_feat_ch = int(vit_feat_ch)

        self.vit_feat_proj = nn.Sequential(
            nn.LayerNorm(vit_dim),
            nn.Linear(vit_dim, vit_feat_ch),
        )
        self.vit_feat_scale = nn.Parameter(torch.full((1,), 0.25))

        # rgb_v1(3) + prev_seq(3) + diff_prev(3) + diff_next(3) + gate_seq(1) + w_mean(1) + w_min(1) + conf(1) = 16
        self.stem = _ReplicateConv3d(16, ch0, (3, 3, 3))
        self.enc0 = nn.Sequential(_ResBlock3d(ch0), _ResBlock3d(ch0))
        self.down0 = nn.Conv3d(ch0, ch1, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.enc1 = nn.Sequential(_ResBlock3d(ch1), _ResBlock3d(ch1))
        self.down1 = nn.Conv3d(ch1, ch2, (1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))

        lat_tot = rx_feat_ch + vit_feat_ch
        self.t_lat_emb = nn.Parameter(torch.zeros(1, lat_tot, H3_GOP_FRAMES, 1, 1))
        self.bot_fuse = nn.Conv3d(ch2 + lat_tot, ch2, 1)
        self.bot = nn.Sequential(_ResBlock3d(ch2), _ResBlock3d(ch2), _ResBlock3d(ch2))

        self.up1_fuse = nn.Conv3d(ch2 + ch1, ch1, 1)
        self.dec1 = nn.Sequential(_ResBlock3d(ch1), _ResBlock3d(ch1))
        self.up0_fuse = nn.Conv3d(ch1 + ch0, ch0, 1)
        self.dec0 = nn.Sequential(_ResBlock3d(ch0), _ResBlock3d(ch0))

        self.out_norm = _gn(ch0)
        self.out_rgb = _ReplicateConv3d(ch0, 3, (3, 3, 3))
        nn.init.zeros_(self.out_rgb.conv.weight)
        nn.init.zeros_(self.out_rgb.conv.bias)

    @staticmethod
    def _upsample_sp(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        b, c, t, h, w = x.shape
        flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        up = F.interpolate(flat, size=size, mode="bilinear", align_corners=False)
        return up.view(b, t, c, size[0], size[1]).permute(0, 2, 1, 3, 4)

    def _run_unet(self, inp: torch.Tensor, lat_bot: torch.Tensor) -> torch.Tensor:
        s0 = self.enc0(self.stem(inp))
        s1 = self.enc1(self.down0(s0))
        d2 = self.down1(s1)
        b2 = self.bot(self.bot_fuse(torch.cat([d2, lat_bot], dim=1)))

        u1 = self._upsample_sp(b2, s1.shape[-2:])
        u1 = self.dec1(self.up1_fuse(torch.cat([u1, s1], dim=1)))

        u0 = self._upsample_sp(u1, s0.shape[-2:])
        u0 = self.dec0(self.up0_fuse(torch.cat([u0, s0], dim=1)))
        return self.out_rgb(F.silu(self.out_norm(u0)))

    def forward(
        self,
        rgb_v1: torch.Tensor,
        w_main: torch.Tensor,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
        prev_rgb_last: torch.Tensor | None,
        gate_px: torch.Tensor,
        curr_conf: torch.Tensor,
        pad_top: int = 2,
    ) -> torch.Tensor:
        b, _, t, h, w = rgb_v1.shape
        dt = rgb_v1.dtype
        p0 = rgb_v1[:, :, 0] if prev_rgb_last is None else prev_rgb_last.to(dtype=dt)
        gp = gate_px.to(dtype=dt)
        p_t0 = gp * p0.unsqueeze(2) + (1.0 - gp) * rgb_v1[:, :, 0:1]
        prev_seq = torch.cat([p_t0, rgb_v1[:, :, :-1]], dim=2)
        next_seq = torch.cat([rgb_v1[:, :, 1:], rgb_v1[:, :, -1:]], dim=2)
        gate_seq = torch.cat([gp, rgb_v1.new_ones((b, 1, t - 1, h, w))], dim=2)
        conf_seq = curr_conf.to(dt).view(b, 1, 1, 1, 1).expand(b, 1, t, h, w)

        w_mean = w_main.mean(dim=1, keepdim=True)
        w_min = w_main.amin(dim=1, keepdim=True)
        w_pair = torch.cat([w_mean, w_min], dim=1).to(dtype=dt)
        pad_h = ((h + 15) // 16) * 16
        w_hi = F.interpolate(w_pair, size=(pad_h, w), mode="bilinear", align_corners=False)
        w_crop = w_hi[:, :, pad_top : pad_top + h, :].unsqueeze(2).expand(b, 2, t, h, w)

        inp = torch.cat(
            [
                rgb_v1,
                prev_seq,
                rgb_v1 - prev_seq,
                next_seq - rgb_v1,
                gate_seq,
                w_crop,
                conf_seq,
            ],
            dim=1,
        )

        vit_map = (
            (self.vit_feat_scale.clamp(-1.0, 1.0).to(dt) * self.vit_feat_proj(vit_z1_tokens.to(dtype=dt)))
            .transpose(1, 2)
            .reshape(b, self.vit_feat_ch, self.lat_h, self.lat_w)
        )
        bot_h = (h + 3) // 4
        bot_w = (w + 3) // 4
        lat_2d = torch.cat([rx_lat_feat.to(dtype=dt), vit_map], dim=1)
        lat_bot = F.interpolate(lat_2d, size=(bot_h, bot_w), mode="bilinear", align_corners=False)
        lat_bot = lat_bot.unsqueeze(2).expand(-1, -1, t, -1, -1) + self.t_lat_emb.to(dtype=dt)

        if self.training and (inp.requires_grad or lat_bot.requires_grad):
            delta = torch_checkpoint(self._run_unet, inp, lat_bot, use_reentrant=False)
        else:
            delta = self._run_unet(inp, lat_bot)
        return (rgb_v1 + delta).clamp(0.0, 1.0)


class AETVH3CodecV2(nn.Module):
    """Zero-regression Wide-Pipe H3-VisualVAE JSCC codec extending converged V1."""

    architecture = H3_V2_ARCHITECTURE

    def __init__(
        self,
        enc_lora_rank: int = 64,
        dec_lora_rank: int = 48,
        tx_dim: int = 256,
        tx_depth: int = 4,
        rx_dim: int = 384,
        rx_depth: int = 8,
        refiner_channels: int = 48,
        tx_wide_dim: int = 384,
        tx_wide_depth: int = 6,
        rx_wide_dim: int = 512,
        rx_wide_depth: int = 8,
        state_ch: int = 64,
        rx_feat_ch: int = 64,
        enh_ch0: int = 64,
        enh_ch1: int = 128,
        enh_ch2: int = 192,
        vit_feat_ch: int = 48,
        rope_ref: tuple[int, int, int] = H3_ROPE_REF,
        vae_dir: str | Path = DEFAULT_H3_VAE_DIR,
        height: int = H3_HEIGHT,
        width: int = H3_WIDTH,
        aux_channels: int = H3_AUX_C,
        global_values: int = H3_GLOBAL_VALUES,
        spatial_power_alloc: bool = False,
        full_encoder: bool = False,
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
        self.full_encoder = bool(full_encoder)
        self.rope_ref = tuple(int(v) for v in rope_ref)
        self.tx_prev_dropout = 0.20

        self.config: dict[str, Any] = {
            "enc_lora_rank": self.enc_lora_rank,
            "dec_lora_rank": self.dec_lora_rank,
            "full_encoder": self.full_encoder,
            "tx_dim": int(tx_dim),
            "tx_depth": int(tx_depth),
            "rx_dim": int(rx_dim),
            "rx_depth": int(rx_depth),
            "refiner_channels": int(refiner_channels),
            "tx_wide_dim": int(tx_wide_dim),
            "tx_wide_depth": int(tx_wide_depth),
            "rx_wide_dim": int(rx_wide_dim),
            "rx_wide_depth": int(rx_wide_depth),
            "state_ch": int(state_ch),
            "rx_feat_ch": int(rx_feat_ch),
            "enh_ch0": int(enh_ch0),
            "enh_ch1": int(enh_ch1),
            "enh_ch2": int(enh_ch2),
            "vit_feat_ch": int(vit_feat_ch),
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

        self.h3, l_mean, l_std = _load_h3_backbone(
            vae_dir, base_dtype=torch.bfloat16, load_weights=load_base_weights
        )
        _install_h3_hooks(self.rope_ref)

        for p in self.h3.parameters():
            p.requires_grad_(False)

        if self.full_encoder:
            self.h3.encoder.float()
            self.h3.quant_conv.float()
            for mod in (self.h3.encoder, self.h3.quant_conv):
                for p in mod.parameters():
                    p.requires_grad_(True)
        else:
            _inject_h3_encoder_lora(self.h3.encoder, rank=self.enc_lora_rank, min_channels=64)
            for mod in (
                self.h3.encoder.conv_in,
                self.h3.encoder.norm_out,
                self.h3.encoder.conv_out,
                self.h3.quant_conv,
            ):
                mod.float()
                for p in mod.parameters():
                    p.requires_grad_(True)

        _inject_h3_vit_lora(self.h3.decoder, rank=self.dec_lora_rank)
        for mod in (
            self.h3.post_quant_conv,
            self.h3.decoder.x_embedder,
            self.h3.decoder.norm_out,
            self.h3.decoder.proj_out,
        ):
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

        self.h3.encoder.gradient_checkpointing = True
        self.h3.decoder.gradient_checkpointing = True

        self.register_buffer("lat_mean", l_mean, persistent=True)
        self.register_buffer("lat_std", l_std, persistent=True)
        self.register_buffer(
            "im_mean", torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False
        )

        # Exact converged V1 core modules
        self.tx_proj = H3LatentTxProjector(
            d_model=tx_dim,
            depth=tx_depth,
            heads=max(2, tx_dim // 32),
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            aux_c=self.aux_channels,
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
            d_model=rx_dim,
            depth=rx_depth,
            heads=max(2, rx_dim // 48),
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            aux_c=self.aux_channels,
            global_values=self.global_values,
        )
        self.px_refiner = FullResPixelRefiner(base_ch=refiner_channels, motion_diff=True)

        # Zero-regression Wide-Pipe residual extensions
        vit_dim = int(self.h3.decoder.x_embedder.out_features)
        self.tx_wide = H3WideTxResidual(
            d_model=tx_wide_dim,
            depth=tx_wide_depth,
            heads=max(2, tx_wide_dim // 64),
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            aux_c=self.aux_channels,
            global_values=self.global_values,
            pre_ch=int(self.h3.encoder.conv_out.in_channels),
        )
        self.rx_wide = H3WideRxResidual(
            d_model=rx_wide_dim,
            depth=rx_wide_depth,
            heads=max(2, rx_wide_dim // 64),
            state_ch=state_ch,
            rx_feat_ch=rx_feat_ch,
            vit_dim=vit_dim,
            lat_h=self.lat_h,
            lat_w=self.lat_w,
            aux_c=self.aux_channels,
            global_values=self.global_values,
        )
        self.px_enhancer = FullResPixelEnhancerV2(
            ch0=enh_ch0,
            ch1=enh_ch1,
            ch2=enh_ch2,
            rx_feat_ch=rx_feat_ch,
            vit_dim=vit_dim,
            vit_feat_ch=vit_feat_ch,
            lat_h=self.lat_h,
            lat_w=self.lat_w,
        )

    def to_device_preserving_bf16_base(self, device: torch.device | str) -> "AETVH3CodecV2":
        self.to(device=device)
        for p in self.h3.parameters():
            if not p.requires_grad and p.is_floating_point():
                p.data = p.data.to(dtype=torch.bfloat16)
        return self

    def adapter_state_dict(self, *, bf16: bool = True) -> dict[str, torch.Tensor]:
        keep_names = {k for k, p in self.named_parameters() if p.requires_grad}
        for k, _ in self.named_parameters():
            if k.startswith(("tx_proj.", "global_encoder.", "rx_denoiser.", "px_refiner.", "tx_wide.", "rx_wide.", "px_enhancer.")):
                keep_names.add(k)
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
            raise RuntimeError(f"Unexpected keys in H3-V2 adapter checkpoint: {unexpected[:5]}")
        trainable_names = {k for k, p in self.named_parameters() if p.requires_grad}
        missing_trainable = [k for k in missing if k in trainable_names]
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in H3-V2 adapter checkpoint: {missing_trainable[:5]}")

    def load_from_v2_lora_checkpoint(self, v2_state: dict[str, torch.Tensor]) -> dict[str, int]:
        """Load an earlier V2 LoRA checkpoint (e.g., `s2/best_ema.pt`), mathematically merging
        encoder LoRAs into `h3.encoder` when `self.full_encoder=True`, rank-padding decoder LoRAs,
        and skipping reshaped `vit_inject` / `px_enhancer` heads so Step-0 stays bit-exact."""
        own = self.state_dict()
        new_sd: dict[str, torch.Tensor] = {}
        copied_exact = 0
        padded_dec = 0
        merged_enc = 0

        # 1. Collect encoder LoRA pairs so we can merge them cleanly when full_encoder=True
        enc_lora_downs: dict[str, torch.Tensor] = {}
        enc_lora_ups: dict[str, torch.Tensor] = {}
        for k, v in v2_state.items():
            if k.startswith("h3.encoder.") and k.endswith(".lora_down.weight"):
                enc_lora_downs[k[: -len(".lora_down.weight")]] = v
            elif k.startswith("h3.encoder.") and k.endswith(".lora_up.weight"):
                enc_lora_ups[k[: -len(".lora_up.weight")]] = v

        if self.full_encoder:
            for prefix, down in enc_lora_downs.items():
                up = enc_lora_ups.get(prefix)
                w_key = f"{prefix}.weight"
                if up is not None and w_key in own:
                    w_base = own[w_key].float()
                    delta_w = torch.einsum(
                        "or,rikhw->oikhw",
                        up.squeeze(-1).squeeze(-1).squeeze(-1).float(),
                        down.float(),
                    ).to(device=w_base.device)
                    new_sd[w_key] = (w_base + delta_w).to(dtype=own[w_key].dtype)
                    merged_enc += 1

        for k, v in v2_state.items():
            if k.startswith(("px_enhancer.", "rx_wide.vit_inject_")):
                continue
            if self.full_encoder and k.startswith("h3.encoder.") and (".lora_down." in k or ".lora_up." in k):
                continue
            if k not in own:
                continue
            dst = own[k]
            if v.shape == dst.shape:
                new_sd[k] = v.to(dtype=dst.dtype)
                copied_exact += 1
            elif k.startswith("h3.decoder.") and k.endswith(".lora_down.weight") and v.ndim == 2:
                if v.shape[1] == dst.shape[1] and v.shape[0] <= dst.shape[0]:
                    t = dst.clone()
                    t[: v.shape[0], :] = v.to(dtype=dst.dtype)
                    new_sd[k] = t
                    padded_dec += 1
            elif k.startswith("h3.decoder.") and k.endswith(".lora_up.weight") and v.ndim == 2:
                if v.shape[0] == dst.shape[0] and v.shape[1] <= dst.shape[1]:
                    t = torch.zeros_like(dst)
                    t[:, : v.shape[1]] = v.to(dtype=dst.dtype)
                    new_sd[k] = t
                    padded_dec += 1
        self.load_state_dict(new_sd, strict=False)
        return {"copied_exact": copied_exact, "merged_enc": merged_enc, "padded_dec": padded_dec}

    def load_from_v1_checkpoint(self, v1_state: dict[str, torch.Tensor]) -> tuple[int, int]:
        """Exact 1-to-1 warm-start of ALL V1 modules + rank-padded LoRA expansion."""
        own = self.state_dict()
        new_sd: dict[str, torch.Tensor] = {}
        copied_exact = 0
        padded_lora = 0
        for k, v in v1_state.items():
            if k not in own:
                continue
            dst = own[k]
            if v.shape == dst.shape:
                new_sd[k] = v.to(dtype=dst.dtype)
                copied_exact += 1
            elif k.endswith(".lora_down.weight") and v.ndim == dst.ndim:
                t = dst.clone()
                if v.ndim == 2 and v.shape[1] == dst.shape[1] and v.shape[0] <= dst.shape[0]:
                    t[: v.shape[0], :] = v.to(dtype=dst.dtype)
                    new_sd[k] = t
                    padded_lora += 1
                elif v.ndim == 5 and v.shape[1:] == dst.shape[1:] and v.shape[0] <= dst.shape[0]:
                    t[: v.shape[0]] = v.to(dtype=dst.dtype)
                    new_sd[k] = t
                    padded_lora += 1
            elif k.endswith(".lora_up.weight") and v.ndim == dst.ndim:
                t = torch.zeros_like(dst)
                if v.ndim == 2 and v.shape[0] == dst.shape[0] and v.shape[1] <= dst.shape[1]:
                    t[:, : v.shape[1]] = v.to(dtype=dst.dtype)
                    new_sd[k] = t
                    padded_lora += 1
                elif v.ndim == 5 and v.shape[0] == dst.shape[0] and v.shape[2:] == dst.shape[2:] and v.shape[1] <= dst.shape[1]:
                    t[:, : v.shape[1]] = v.to(dtype=dst.dtype)
                    new_sd[k] = t
                    padded_lora += 1
        self.load_state_dict(new_sd, strict=False)
        return copied_exact, padded_lora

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

    def _h3_encode_with_features(self, x01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = self._to_h3_input(x01)
        captured: list[torch.Tensor] = []

        def _pre_hook(_mod, inputs):
            captured.append(inputs[0])

        handle = self.h3.encoder.conv_out.register_forward_pre_hook(_pre_hook)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=x_in.is_cuda):
                moments = self.h3.encode(x_in)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected 1 pre-conv_out activation, captured {len(captured)}")
        return moments[:, :H3_LAT_C].float(), captured[0].float()

    def _h3_decode_frames(self, z_raw: torch.Tensor, target_frames: int) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z_raw.is_cuda):
            dec = self.h3.decode(z_raw)
        return self._from_h3_output(dec[:, :, -target_frames:])

    def _h3_decode_with_injection(
        self,
        z_raw: torch.Tensor,
        vit_delta: torch.Tensor | None,
        target_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import video_vae.vae_vit as vv

        dec = self.h3.decoder
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z_raw.is_cuda):
            z2 = self.h3.post_quant_conv(z_raw.to(dtype=self.h3.post_quant_conv.weight.dtype))
            b, _, lat_t, lat_h, lat_w = z2.shape
            patch_size = dec.config.patch_size
            patch_size_t = dec.config.patch_size_t
            num_suffix = 1 + dec.num_register_tokens

            hidden_states = vv._pack_tensors_3d(z2, 1, 1)
            with torch.autocast("cuda", enabled=False):
                hidden_states = vv._linear_with_module_dtype(
                    dec.x_embedder, hidden_states, hidden_states.dtype
                )
            if vit_delta is not None:
                hidden_states = hidden_states + vit_delta.to(dtype=hidden_states.dtype)

            num_patches = hidden_states.shape[1]
            tokens = [hidden_states]
            if dec.register_tokens is not None:
                tokens.append(dec.register_tokens.expand(b, -1, -1))
            tokens.append(torch.zeros_like(hidden_states[:, 0:1, :]))
            hidden_states = torch.cat(tokens, dim=1)

            latent_size = (lat_t, lat_h, lat_w)
            img_ids = vv.create_token_ids(latent_size, z2.device, z2.dtype).expand(b, -1, -1)
            suffix_ids = torch.zeros((b, num_suffix, 3), device=z2.device, dtype=img_ids.dtype)
            img_ids = torch.cat([img_ids, suffix_ids], dim=1)

            pack_info = {}
            if dec.t_causal:
                pack_info["mask_mod"] = vv.make_block_causal_mask_mod(
                    num_tokens=num_patches, block_size=lat_h * lat_w, suffix=True
                )
            hidden_states, img_ids, pack_info, sp_pad_len = dec._pad_for_sp(
                hidden_states, img_ids, pack_info
            )
            rotary_pos_emb = dec.pos_embed(img_ids)
            for block in dec.transformer_blocks:
                hidden_states = vv.maybe_checkpoint(
                    dec, block, hidden_states, rotary_pos_emb, pack_info
                )
            hidden_states = dec._unpad_for_sp(hidden_states, sp_pad_len)
            hidden_states = dec.norm_out(hidden_states)

            vit_z1_tokens = hidden_states[:, self.n_tokens : num_patches, :].float()

            with torch.autocast("cuda", enabled=False):
                output = vv._linear_with_module_dtype(
                    dec.proj_out, hidden_states, hidden_states.dtype
                )
            output = output[:, :num_patches, :]
            dec_vid = vv._unpack_tensors_3d(
                output,
                patch_size,
                patch_size_t,
                lat_t * patch_size_t,
                lat_h * patch_size,
                lat_w * patch_size,
            )
        return self._from_h3_output(dec_vid[:, :, -target_frames:]), vit_z1_tokens

    def _encode_single_frame_anchor(self, frame_108: torch.Tensor) -> torch.Tensor:
        z = self._h3_encode_mean(frame_108)[:, :, 0]
        return self._norm_lat(z)

    def encode_gop(
        self,
        video: torch.Tensor,
        tx_state: H3TxStateV2 | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        return_latents: bool = False,
    ):
        b = video.shape[0]
        if tx_state is None:
            hs = video.new_zeros((b, 1))
            anchor = video[:, :, 0:1]
            prev_z1 = None
            has_prev_z1 = hs
        else:
            hs = (
                video.new_ones((b, 1))
                if state_mask is None
                else state_mask.to(dtype=video.dtype, device=video.device).view(b, 1)
            )
            prev_last = tx_state.prev_frames[:, :, -1:].to(video.dtype)
            seam_mad = (
                (video[:, :, 0:1].float() - prev_last.float()).abs().mean(dim=(1, 2, 3, 4)).view(b, 1)
            )
            hs = hs * (seam_mad <= 0.18).to(hs.dtype)
            hs5 = hs.view(b, 1, 1, 1, 1)
            anchor = hs5 * prev_last + (1.0 - hs5) * video[:, :, 0:1]
            prev_z1 = tx_state.prev_z1
            if prev_z1 is None:
                has_prev_z1 = video.new_zeros((b, 1))
            elif self.training and self.tx_prev_dropout > 0.0:
                keep = (torch.rand((b, 1), device=video.device) >= self.tx_prev_dropout).to(hs.dtype)
                has_prev_z1 = hs * keep
            else:
                has_prev_z1 = hs

        win5 = torch.cat([anchor, video], dim=2)
        z_raw, h_pre = self._h3_encode_with_features(win5)
        z0_norm = self._norm_lat(z_raw[:, :, 0])
        z1_norm = self._norm_lat(z_raw[:, :, 1])
        h_pre_0 = h_pre[:, :, 0]
        h_pre_1 = h_pre[:, :, 1]

        z_main_v1, z_aux_v1 = self.tx_proj(z0_norm, z1_norm, hs)
        gop_pad = self._to_h3_input(video)
        z_main, z_aux, dg_res = self.tx_wide(
            z_main_v1,
            z_aux_v1,
            z0_norm,
            z1_norm,
            hs,
            h_pre_0,
            h_pre_1,
            gop_pad,
            prev_z1=prev_z1,
            has_prev_z1=has_prev_z1,
        )

        vf = video.float()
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
        g_anchor = 2.0 * torch.tanh(self.global_encoder(stats) + dg_res)

        out_z = torch.cat(
            [
                z_main.reshape(b, self.main_values),
                z_aux.reshape(b, self.aux_values),
                g_anchor,
            ],
            dim=1,
        )
        rms = torch.sqrt(torch.mean(out_z.float() ** 2, dim=1, keepdim=True) + 1e-6)
        y_tx = (out_z.float() / rms).to(video.dtype)
        next_tx = H3TxStateV2(
            prev_frames=video[:, :, -H3_CTX_FRAMES:].detach(),
            prev_z1=z1_norm.detach(),
        )
        if return_latents:
            return y_tx, next_tx, z0_norm.detach(), z1_norm.detach()
        return y_tx, next_tx

    def decode_gop(
        self,
        y_rx: torch.Tensor,
        w_rx: torch.Tensor | None = None,
        rx_state: H3RxStateV2 | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        detach_state: bool = True,
        return_latents: bool = False,
        return_v1: bool = False,
    ):
        b = y_rx.shape[0]
        if w_rx is None:
            w_rx = torch.ones_like(y_rx)
        finite = torch.isfinite(y_rx) & torch.isfinite(w_rx)
        w_rx = torch.where(finite, w_rx.clamp(0.0, 1.0), torch.zeros_like(w_rx))
        y_rx = torch.where(finite, y_rx.clamp(-20.0, 20.0), torch.zeros_like(y_rx))
        curr_conf = w_rx.float().mean(dim=1, keepdim=True).to(y_rx.dtype)

        z_main = y_rx[:, : self.main_values].reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        w_main = w_rx[:, : self.main_values].reshape(b, H3_LAT_C, self.lat_h, self.lat_w)
        z_aux = y_rx[:, self.main_values : self.main_values + self.aux_values].reshape(
            b, self.aux_channels, self.lat_h, self.lat_w
        )
        w_aux = w_rx[:, self.main_values : self.main_values + self.aux_values].reshape(
            b, self.aux_channels, self.lat_h, self.lat_w
        )
        g_rx = y_rx[:, self.main_values + self.aux_values :]
        gw_rx = w_rx[:, self.main_values + self.aux_values :]

        if rx_state is None:
            has_state = y_rx.new_zeros((b, 1))
            prev_conf = y_rx.new_zeros((b, 1))
            prev_z0 = prev_z1 = prev_h = prev_rgb_last = None
        else:
            has_state = (
                y_rx.new_ones((b, 1))
                if state_mask is None
                else state_mask.to(dtype=y_rx.dtype, device=y_rx.device).view(b, 1)
            )
            prev_conf = rx_state.prev_conf.to(dtype=y_rx.dtype) * has_state
            prev_z0 = rx_state.prev_z0
            prev_z1 = rx_state.prev_z1
            prev_h = rx_state.prev_h
            prev_rgb_last = rx_state.prev_rgb[:, :, -1]

        z0_v1, z1_v1, z0_cold_v1, gate_lat = self.rx_denoiser(
            z_main, w_main, z_aux, w_aux, g_rx, gw_rx, prev_z0, prev_z1, prev_conf, curr_conf, has_state
        )
        z0_clean, z1_clean, z0_cold, next_h, rx_lat_feat, vit_delta = self.rx_wide(
            z0_v1,
            z1_v1,
            z0_cold_v1,
            gate_lat,
            z_main,
            w_main,
            z_aux,
            w_aux,
            g_rx,
            gw_rx,
            prev_h,
            prev_conf,
            curr_conf,
            has_state,
        )

        z_pair = torch.stack([self._unnorm_lat(z0_clean), self._unnorm_lat(z1_clean)], dim=2)
        rec5, vit_z1_tokens = self._h3_decode_with_injection(z_pair, vit_delta, target_frames=5)
        rgb_base = rec5[:, :, 1:]

        rgb_v1, gate_px = self.px_refiner(
            rgb_base, prev_rgb_last, prev_conf, curr_conf, has_state
        )
        rgb = self.px_enhancer(
            rgb_v1,
            w_main,
            rx_lat_feat,
            vit_z1_tokens,
            prev_rgb_last,
            gate_px,
            curr_conf,
            pad_top=self.pad_top,
        )

        with torch.no_grad():
            next_z0 = self._encode_single_frame_anchor(rgb[:, :, -1:].detach())

        next_state = H3RxStateV2(
            prev_z0=next_z0.detach(),
            prev_z1=z1_clean.detach() if detach_state else z1_clean,
            prev_h=next_h.detach() if detach_state else next_h,
            prev_rgb=rgb[:, :, -H3_CTX_FRAMES:].detach()
            if detach_state
            else rgb[:, :, -H3_CTX_FRAMES:],
            prev_conf=curr_conf.detach(),
        )
        if return_latents and return_v1:
            return rgb, next_state, gate_lat, gate_px, z0_cold, z1_clean, rgb_v1
        if return_latents:
            return rgb, next_state, gate_lat, gate_px, z0_cold, z1_clean
        return rgb, next_state, gate_lat, gate_px

    def forward(self, video: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        t = video.shape[2]
        if t % H3_GOP_FRAMES != 0:
            raise ValueError(f"H3-V2 expects frame count divisible by {H3_GOP_FRAMES}, got {t}")
        tx_state, rx_state = None, None
        outs = []
        for g in range(t // H3_GOP_FRAMES):
            gop = video[:, :, g * H3_GOP_FRAMES : (g + 1) * H3_GOP_FRAMES]
            y, tx_state = self.encode_gop(gop, tx_state=tx_state)
            rgb, rx_state, _, _ = self.decode_gop(y, weights, rx_state=rx_state)
            outs.append(rgb)
        return torch.cat(outs, dim=2)
