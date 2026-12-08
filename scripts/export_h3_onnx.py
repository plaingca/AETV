#!/usr/bin/env python3
"""Export H3-BBFM Video (MobileTX, MobileAnchor, RxDenoiser, W4 ViT3DDecoder) to ONNX/DirectML."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from aetv.bbfm_video_onnx import VIDEO_ONNX_FORMAT, OnnxH3VideoCodec, check_video_bundle

DEFAULT_BUNDLE_DIR = Path("/pool0/aetv_h3_runs/bbfm-h3-apple-export")
DEFAULT_OUTPUT_DIR = Path("/pool0/aetv_h3_runs/bbfm-h3-onnx")


def _gn(c: int, max_g: int = 8) -> nn.GroupNorm:
    g = min(max_g, c)
    while c % g:
        g -= 1
    return nn.GroupNorm(g, c)


def _reflect_pad_h2(x_flat: torch.Tensor) -> torch.Tensor:
    top = x_flat[:, :, 1:3].flip(2)
    bot = x_flat[:, :, -3:-1].flip(2)
    return torch.cat([top, x_flat, bot], dim=2)


class _ResBlock2d(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.norm1 = _gn(ch, groups)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = _gn(ch, groups)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


class _TemporalMix2d(nn.Module):
    def __init__(self, ch: int, n_frames: int = 4, causal: bool = True):
        super().__init__()
        self.causal = causal
        self.mix = nn.Conv2d(ch * 2, ch, 1) if causal else nn.Conv2d(ch * n_frames, ch * n_frames, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        prev = x if t == 1 else torch.cat([x[:, :1], x[:, :-1]], dim=1)
        pair = torch.cat([x, prev], dim=2).reshape(b * t, 2 * c, h, w)
        return x + self.mix(F.silu(pair)).reshape(b, t, c, h, w)


class _AdaLNBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 3.0, cond_dim: int = 0):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))
        self.cond_proj = nn.Linear(cond_dim, dim * 4) if cond_dim > 0 else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        if self.cond_proj is not None and cond is not None:
            s1, b1, s2, b2 = self.cond_proj(cond).unsqueeze(1).chunk(4, dim=-1)
            h = self.norm1(x) * (1.0 + s1) + b1
        else:
            s2 = b2 = None
            h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        h2 = self.norm2(x)
        if s2 is not None and b2 is not None:
            h2 = h2 * (1.0 + s2) + b2
        return x + self.mlp(h2)


class _MobileEncoderCore(nn.Module):
    def __init__(self, base_ch: int = 48, vit_dim: int = 320, vit_depth: int = 4, vit_heads: int = 8):
        super().__init__()
        c0, c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4, vit_dim
        self.stem = nn.Conv2d(3, c0, 3, stride=2, padding=1)
        self.stage0 = nn.Sequential(_ResBlock2d(c0), _ResBlock2d(c0))
        self.down1 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.stage1 = nn.Sequential(_ResBlock2d(c1), _ResBlock2d(c1))
        self.tmix1 = _TemporalMix2d(c1, causal=True)
        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.stage2 = nn.Sequential(_ResBlock2d(c2), _ResBlock2d(c2))
        self.tmix2 = _TemporalMix2d(c2, causal=True)
        self.down3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.stage3 = nn.Sequential(_ResBlock2d(c3), _ResBlock2d(c3))
        self.tmix3 = _TemporalMix2d(c3, causal=True)
        self.pos5 = nn.Parameter(torch.zeros(1, 5, 84, c3))
        self.blocks = nn.ModuleList([_AdaLNBlock(c3, heads=vit_heads, mlp_ratio=3.0) for _ in range(vit_depth)])
        self.norm = nn.LayerNorm(c3)
        self.z0_head = nn.Conv2d(c3, 24, 1)
        self.z1_pool = nn.Linear(c3 * 4, c3)
        self.z1_head = nn.Conv2d(c3, 24, 1)

    def _trunk(self, x_in: torch.Tensor) -> torch.Tensor:
        b, _, t, h, w = x_in.shape
        x2d = x_in.permute(0, 2, 1, 3, 4).reshape(b * t, 3, h, w)
        f0 = self.stage0(F.silu(self.stem(x2d)))
        f1 = self.stage1(F.silu(self.down1(f0)))
        f1 = self.tmix1(f1.reshape(b, t, -1, 28, 48)).reshape(b * t, -1, 28, 48)
        f2 = self.stage2(F.silu(self.down2(f1)))
        f2 = self.tmix2(f2.reshape(b, t, -1, 14, 24)).reshape(b * t, -1, 14, 24)
        f3 = self.stage3(F.silu(self.down3(f2)))
        return self.tmix3(f3.reshape(b, t, -1, 7, 12))

    def encode_win5(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x_in.shape[0]
        feats = self._trunk(x_in)
        toks = feats.flatten(3).transpose(2, 3) + self.pos5
        toks = toks.reshape(b, 5 * 84, -1)
        for blk in self.blocks:
            toks = blk(toks)
        toks = self.norm(toks).reshape(b, 5, 84, -1)
        f0 = toks[:, 0].transpose(1, 2).reshape(b, -1, 7, 12)
        z0 = self.z0_head(f0)
        f14 = F.silu(self.z1_pool(toks[:, 1:].permute(0, 2, 1, 3).reshape(b, 84, -1)))
        z1 = self.z1_head(f14.transpose(1, 2).reshape(b, -1, 7, 12))
        return z0, z1

    def encode_single(self, x_in: torch.Tensor) -> torch.Tensor:
        b = x_in.shape[0]
        feat = self._trunk(x_in)
        tok = feat[:, 0].flatten(2).transpose(1, 2) + self.pos5[:, 0]
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok).transpose(1, 2).reshape(b, -1, 7, 12)
        return self.z0_head(tok)


class _TxProjectorCore(nn.Module):
    def __init__(self, d_model: int = 256, depth: int = 4, heads: int = 8, aux_c: int = 9):
        super().__init__()
        self.aux_c = aux_c
        self.pos = nn.Parameter(torch.zeros(1, 84, d_model))
        self.in_proj = nn.Linear(49, d_model)
        self.blocks = nn.ModuleList([_AdaLNBlock(d_model, heads=heads, mlp_ratio=3.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)
        self.log_ch_scale = nn.Parameter(torch.zeros(1, 24, 1, 1))
        self.main_delta = nn.Linear(d_model, 24)
        self.aux_head = nn.Linear(d_model, aux_c)

    def forward(self, z0_norm: torch.Tensor, z1_norm: torch.Tensor, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = z1_norm.shape[0]
        h = self.in_proj(
            torch.cat(
                [z1_norm.flatten(2).transpose(1, 2), z0_norm.flatten(2).transpose(1, 2), hs.view(b, 1, 1).expand(b, 84, 1)],
                dim=-1,
            )
        ) + self.pos
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        z_main = z1_norm * self.log_ch_scale.clamp(-1.5, 1.5).exp() + self.main_delta(h).transpose(1, 2).reshape(b, 24, 7, 12)
        z_aux = 2.0 * torch.tanh(self.aux_head(h).transpose(1, 2).reshape(b, self.aux_c, 7, 12))
        return z_main, z_aux


class ExportableMobileTX(nn.Module):
    def __init__(self, mob_bundle: dict):
        super().__init__()
        self.encoder = _MobileEncoderCore()
        self.encoder.load_state_dict(mob_bundle["mobile_encoder"], strict=True)
        self.tx_proj = _TxProjectorCore()
        self.tx_proj.load_state_dict(mob_bundle["mobile_tx_proj"], strict=True)
        self.global_encoder = nn.Sequential(nn.Linear(33, 96), nn.SiLU(), nn.Linear(96, 44))
        self.global_encoder.load_state_dict(mob_bundle["mobile_global_encoder"], strict=True)
        self.register_buffer("im_mean", mob_bundle["im_mean"].float().view(1, 3, 1, 1, 1))
        self.register_buffer("im_std", mob_bundle["im_std"].float().view(1, 3, 1, 1, 1))

    def _to_input(self, x01: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x01.shape
        padded = _reflect_pad_h2(x01.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        padded = padded.view(b, t, c, 112, w).permute(0, 2, 1, 3, 4)
        return (padded - self.im_mean) / self.im_std

    def forward(self, win5: torch.Tensor, hs: torch.Tensor) -> torch.Tensor:
        b = win5.shape[0]
        z0_norm, z1_norm = self.encoder.encode_win5(self._to_input(win5))
        z_main, z_aux = self.tx_proj(z0_norm, z1_norm, hs)

        vf = win5[:, :, 1:]
        m_all = vf.mean(dim=(2, 3, 4))
        s_all = torch.sqrt((vf - m_all.view(b, 3, 1, 1, 1)).pow(2).mean(dim=(2, 3, 4)))
        m_f0 = vf[:, :, 0].mean(dim=(2, 3))
        m_f3 = vf[:, :, -1].mean(dim=(2, 3))
        dv = vf[:, :, 1:] - vf[:, :, :-1]
        dv_m = dv.mean(dim=(2, 3, 4), keepdim=True)
        s_dv = torch.sqrt((dv - dv_m).pow(2).mean(dim=(2, 3, 4)))
        thumb = F.avg_pool2d(vf.mean(dim=2), kernel_size=(54, 64), stride=(54, 64)).flatten(1)
        stats = torch.cat([m_all, s_all, m_f0, m_f3, s_dv, thumb], dim=1)
        g_anchor = 2.0 * torch.tanh(self.global_encoder(stats))

        out_z = torch.cat([z_main.reshape(b, 2016), z_aux.reshape(b, 756), g_anchor], dim=1)
        rms = torch.sqrt(out_z.pow(2).mean(dim=1, keepdim=True) + 1e-6)
        return out_z / rms


class ExportableMobileAnchor(nn.Module):
    def __init__(self, mob_bundle: dict):
        super().__init__()
        self.encoder = _MobileEncoderCore()
        self.encoder.load_state_dict(mob_bundle["mobile_encoder"], strict=True)
        self.register_buffer("im_mean", mob_bundle["im_mean"].float().view(1, 3, 1, 1, 1))
        self.register_buffer("im_std", mob_bundle["im_std"].float().view(1, 3, 1, 1, 1))

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        padded = _reflect_pad_h2(frame[:, :, 0])
        x_in = (padded.unsqueeze(2) - self.im_mean) / self.im_std
        return self.encoder.encode_single(x_in)


class ExportableRxDenoiser(nn.Module):
    def __init__(self, mob_bundle: dict):
        super().__init__()
        d_model = 384
        self.cond_mlp = nn.Sequential(nn.Linear(91, 160), nn.SiLU(), nn.Linear(160, 160))
        self.compat_gate = nn.Sequential(nn.Conv2d(83, 96, 3, padding=1), _gn(96), nn.SiLU(), nn.Conv2d(96, 1, 1))
        self.pos = nn.Parameter(torch.zeros(1, 84, d_model))
        self.in_proj = nn.Linear(116, d_model)
        self.blocks = nn.ModuleList([_AdaLNBlock(d_model, heads=8, mlp_ratio=3.0, cond_dim=160) for _ in range(8)])
        self.norm = nn.LayerNorm(d_model)
        self.z1_head = nn.Linear(d_model, 24)
        self.z0_cold_head = nn.Linear(d_model, 24)
        self.z0_res_head = nn.Linear(d_model, 24)

        denoiser_sd = {k: v.float() for k, v in mob_bundle["rx_denoiser"].items()}
        self.load_state_dict(denoiser_sd, strict=True)
        self.register_buffer("lat_mean", mob_bundle["lat_mean"].float().view(1, 24, 1, 1))
        self.register_buffer("lat_std", mob_bundle["lat_std"].float().view(1, 24, 1, 1))

    def forward(
        self,
        y_rx: torch.Tensor,
        w_rx: torch.Tensor,
        prev_z0: torch.Tensor,
        prev_z1: torch.Tensor,
        prev_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = y_rx.shape[0]
        w_rx = w_rx.clamp(0.0, 1.0)
        y_rx = y_rx.clamp(-20.0, 20.0)
        curr_conf = w_rx.mean(dim=1, keepdim=True)
        hs = has_state.view(b, 1, 1, 1)

        z_main = y_rx[:, :2016].reshape(b, 24, 7, 12)
        w_main = w_rx[:, :2016].reshape(b, 24, 7, 12)
        z_aux = y_rx[:, 2016:2772].reshape(b, 9, 7, 12)
        w_aux = w_rx[:, 2016:2772].reshape(b, 9, 7, 12)
        g_rx = y_rx[:, 2772:]
        gw_rx = w_rx[:, 2772:]

        zm_w = z_main * w_main
        za_w = z_aux * w_aux
        pz0 = prev_z0 * hs
        pz1 = prev_z1 * hs
        pc_map = prev_conf.view(b, 1, 1, 1).expand(b, 1, 7, 12) * hs
        cc_map = curr_conf.view(b, 1, 1, 1).expand(b, 1, 7, 12)

        gate_in = torch.cat([zm_w, pz1, (zm_w - pz1).abs(), za_w, pc_map, cc_map], dim=1)
        gate_lat = torch.sigmoid(self.compat_gate(gate_in)) * hs

        tok_in = torch.cat(
            [zm_w, w_main, za_w, w_aux, pz0 * gate_lat, pz1 * gate_lat, gate_lat, hs.expand(b, 1, 7, 12)],
            dim=1,
        ).flatten(2).transpose(1, 2)
        cond_vec = self.cond_mlp(torch.cat([g_rx * gw_rx, gw_rx, curr_conf, prev_conf * has_state.view(b, 1), has_state.view(b, 1)], dim=1))

        h = self.in_proj(tok_in) + self.pos
        for blk in self.blocks:
            h = blk(h, cond_vec)
        h = self.norm(h)

        z1_clean = zm_w + self.z1_head(h).transpose(1, 2).reshape(b, 24, 7, 12)
        z0_cold = zm_w + self.z0_cold_head(h).transpose(1, 2).reshape(b, 24, 7, 12)
        z0_clean = gate_lat * pz0 + (1.0 - gate_lat) * z0_cold + self.z0_res_head(h).transpose(1, 2).reshape(b, 24, 7, 12)

        z0_u = z0_clean * self.lat_std + self.lat_mean
        z1_u = z1_clean * self.lat_std + self.lat_mean
        z_pair = torch.stack([z0_u, z1_u], dim=2)
        return z_pair, z1_clean


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return y * weight if weight is not None else y


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _ViTBlock(nn.Module):
    def __init__(self, embed_dim: int, heads: int, dim_head: int, use_scale: bool, eps: float = 1e-5):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.use_scale = use_scale
        self.eps = eps
        self.norm1_weight = nn.Parameter(torch.ones(embed_dim))
        self.to_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.to_out = nn.Linear(embed_dim, embed_dim, bias=True)
        self.norm2_weight = nn.Parameter(torch.ones(embed_dim))
        self.w1 = nn.Linear(embed_dim, embed_dim * 8, bias=True)
        self.w2 = nn.Linear(embed_dim * 4, embed_dim, bias=True)
        if use_scale:
            self.scale1 = nn.Parameter(torch.zeros(embed_dim))
            self.scale2 = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, hidden_states: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        b, n, c = hidden_states.shape
        h = _rms_norm(hidden_states, self.norm1_weight, self.eps)
        qkv = self.to_qkv(h).view(b, n, self.heads, 3 * self.dim_head)
        q, k, v = qkv.chunk(3, dim=-1)
        q = _rms_norm(q, None, self.eps)
        k = _rms_norm(k, None, self.eps)

        rot_dim = 48
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
        q = torch.cat([q_rot * rope_cos + _rotate_half(q_rot) * rope_sin, q_pass], dim=-1)
        k = torch.cat([k_rot * rope_cos + _rotate_half(k_rot) * rope_sin, k_pass], dim=-1)

        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        attn_out = self.to_out(attn.transpose(1, 2).reshape(b, n, c))
        hidden_states = hidden_states + (attn_out * self.scale1 if self.use_scale else attn_out)

        h2 = _rms_norm(hidden_states, self.norm2_weight, self.eps)
        gate, up = self.w1(h2).chunk(2, dim=-1)
        ff_out = self.w2(F.silu(gate) * up)
        return hidden_states + (ff_out * self.scale2 if self.use_scale else ff_out)


class ExportableViT3DDecoder(nn.Module):
    def __init__(self, dec_bundle: dict):
        super().__init__()
        cfg = dec_bundle["config"]
        embed_dim = int(cfg["embed_dim"])
        num_layers = int(cfg["num_layers"])
        heads = int(cfg["heads"])
        dim_head = int(cfg["dim_head"])
        use_scale = bool(cfg["use_scale"])
        n_reg = int(cfg["num_register_tokens"])

        self.post_quant_linear = nn.Linear(24, 24, bias=True)
        self.x_embedder = nn.Linear(24, embed_dim, bias=True)
        self.register_tokens = nn.Parameter(torch.zeros(1, n_reg, embed_dim))
        self.blocks = nn.ModuleList([_ViTBlock(embed_dim, heads, dim_head, use_scale) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(embed_dim, eps=1e-5, elementwise_affine=True)
        self.proj_out = nn.Linear(embed_dim, 3072, bias=True)

        self.register_buffer("rope_cos", dec_bundle["rope_cos"].float())
        self.register_buffer("rope_sin", dec_bundle["rope_sin"].float())
        self.register_buffer("im_mean", dec_bundle["im_mean"].float().view(1, 3, 1, 1, 1))
        self.register_buffer("im_std", dec_bundle["im_std"].float().view(1, 3, 1, 1, 1))

        sd = dec_bundle["decoder_state"]
        with torch.no_grad():
            self.post_quant_linear.weight.copy_(dec_bundle["post_quant_conv_weight"].float())
            self.post_quant_linear.bias.copy_(dec_bundle["post_quant_conv_bias"].float())
            self.x_embedder.weight.copy_(sd["x_embedder.weight"].float())
            self.x_embedder.bias.copy_(sd["x_embedder.bias"].float())
            self.register_tokens.copy_(sd["register_tokens"].float())
            self.norm_out.weight.copy_(sd["norm_out.weight"].float())
            self.norm_out.bias.copy_(sd["norm_out.bias"].float())
            self.proj_out.weight.copy_(sd["proj_out.weight"].float())
            self.proj_out.bias.copy_(sd["proj_out.bias"].float())
            for i, blk in enumerate(self.blocks):
                p = f"transformer_blocks.{i}"
                blk.norm1_weight.copy_(sd[f"{p}.norm1.weight"].float())
                blk.to_qkv.weight.copy_(sd[f"{p}.attn.to_qkv.weight"].float())
                blk.to_qkv.bias.copy_(sd[f"{p}.attn.to_qkv.bias"].float())
                blk.to_out.weight.copy_(sd[f"{p}.attn.to_out.weight"].float())
                blk.to_out.bias.copy_(sd[f"{p}.attn.to_out.bias"].float())
                blk.norm2_weight.copy_(sd[f"{p}.norm2.weight"].float())
                blk.w1.weight.copy_(sd[f"{p}.ff.w1.weight"].float())
                blk.w1.bias.copy_(sd[f"{p}.ff.w1.bias"].float())
                blk.w2.weight.copy_(sd[f"{p}.ff.w2.weight"].float())
                blk.w2.bias.copy_(sd[f"{p}.ff.w2.bias"].float())
                if use_scale:
                    blk.scale1.copy_(sd[f"{p}.scale1"].float())
                    blk.scale2.copy_(sd[f"{p}.scale2"].float())

    def forward(self, z_pair: torch.Tensor) -> torch.Tensor:
        b = z_pair.shape[0]
        tokens_24 = z_pair.permute(0, 2, 3, 4, 1).reshape(b, 168, 24)
        h = self.x_embedder(self.post_quant_linear(tokens_24))
        cls_zero = torch.zeros((b, 1, 2048), dtype=h.dtype, device=h.device)
        h = torch.cat([h, self.register_tokens.expand(b, -1, -1), cls_zero], dim=1)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin)
        out = self.proj_out(self.norm_out(h))[:, :168, :]
        vid = out.view(b, 2, 7, 12, 3, 4, 16, 16).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, 3, 8, 112, 192)
        rgb = vid[:, :, 4:8, 2:110, :] * self.im_std + self.im_mean
        return rgb.clamp(0.0, 1.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-12 else -10.0 * float(np.log10(mse))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--block-size", type=int, default=32)
    args = ap.parse_args()

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ref = dict(np.load(args.bundle_dir / "ref_fixture.npz"))
    mob_bundle = torch.load(args.bundle_dir / "mobile_components.pt", map_location="cpu", weights_only=False)
    dec_bundle = torch.load(args.bundle_dir / "h3_vit_decoder_merged.pt", map_location="cpu", weights_only=False)

    tx_mod = ExportableMobileTX(mob_bundle).eval()
    anc_mod = ExportableMobileAnchor(mob_bundle).eval()
    den_mod = ExportableRxDenoiser(mob_bundle).eval()
    dec_mod = ExportableViT3DDecoder(dec_bundle).eval()

    with torch.no_grad():
        t0 = time.perf_counter()
        torch.onnx.export(
            tx_mod,
            (torch.from_numpy(ref["tx_win5"]), torch.from_numpy(ref["tx_hs"])),
            str(out / "mobile_tx.onnx"),
            input_names=["win5", "hs"],
            output_names=["y_tx"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(out / "mobile_tx.onnx"))
        print(f"Exported mobile_tx.onnx ({time.perf_counter() - t0:.1f}s)", flush=True)

        t0 = time.perf_counter()
        torch.onnx.export(
            anc_mod,
            (torch.from_numpy(ref["anchor_frame"]),),
            str(out / "mobile_anchor.onnx"),
            input_names=["frame"],
            output_names=["z0_norm"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(out / "mobile_anchor.onnx"))
        print(f"Exported mobile_anchor.onnx ({time.perf_counter() - t0:.1f}s)", flush=True)

        t0 = time.perf_counter()
        torch.onnx.export(
            den_mod,
            (
                torch.from_numpy(ref["rx_y"]),
                torch.from_numpy(ref["rx_w"]),
                torch.from_numpy(ref["rx_prev_z0"]),
                torch.from_numpy(ref["rx_prev_z1"]),
                torch.from_numpy(ref["rx_prev_conf"]),
                torch.from_numpy(ref["rx_has_state"]),
            ),
            str(out / "rx_denoiser.onnx"),
            input_names=["y_rx", "w_rx", "prev_z0", "prev_z1", "prev_conf", "has_state"],
            output_names=["z_pair", "z1_clean"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(out / "rx_denoiser.onnx"))
        print(f"Exported rx_denoiser.onnx ({time.perf_counter() - t0:.1f}s)", flush=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            raw_dec = tmp_dir / "vit_decoder_fp32.onnx"
            t0 = time.perf_counter()
            torch.onnx.export(
                dec_mod,
                (torch.from_numpy(ref["ref_z_pair_unnorm"]),),
                str(raw_dec),
                input_names=["z_pair"],
                output_names=["clip_0"],
                opset_version=17,
                dynamo=False,
            )
            print(f"Exported FP32 vit_decoder graph ({time.perf_counter() - t0:.1f}s), quantizing W4 (g={args.block_size})...", flush=True)
            t0 = time.perf_counter()
            quantizer = MatMulNBitsQuantizer(
                str(raw_dec),
                block_size=args.block_size,
                is_symmetric=True,
                accuracy_level=4,
            )
            quantizer.process()
            vit_out = out / "vit_decoder.onnx"
            vit_data = out / "vit_decoder.onnx.data"
            vit_data.unlink(missing_ok=True)
            quantizer.model.save_model_to_file(str(vit_out), use_external_data_format=True)
            onnx.checker.check_model(str(vit_out))
            print(f"Saved quantized vit_decoder.onnx ({time.perf_counter() - t0:.1f}s)", flush=True)

    files = {}
    for p in sorted(out.iterdir()):
        if p.name == "manifest.json" or not p.is_file():
            continue
        files[p.name] = _sha256(p)
        print(f"  {p.name}: {p.stat().st_size / (1024 ** 2):.2f} MB", flush=True)

    manifest = {
        "format": VIDEO_ONNX_FORMAT,
        "quantization": f"int4_block{args.block_size}_symmetric",
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    check_video_bundle(out, verify=True)

    # Verify runtime & PSNR
    for dev in ("cuda", "cpu"):
        try:
            codec = OnnxH3VideoCodec(out, device=dev)
        except Exception as exc:
            print(f"Skipping {dev} verify: {exc}", flush=True)
            continue
        y_tx = codec._run_session(codec.tx_session, {"win5": ref["tx_win5"], "hs": ref["tx_hs"]})[0]
        z0 = codec._run_session(codec.anchor_session, {"frame": ref["anchor_frame"]})[0]
        z_pair, _ = codec._run_session(
            codec.denoiser_session,
            {
                "y_rx": ref["rx_y"],
                "w_rx": ref["rx_w"],
                "prev_z0": ref["rx_prev_z0"],
                "prev_z1": ref["rx_prev_z1"],
                "prev_conf": ref["rx_prev_conf"],
                "has_state": ref["rx_has_state"],
            },
        )
        t_dec = time.perf_counter()
        rgb_out = codec._run_session(codec.decoder_session, {"z_pair": ref["ref_z_pair_unnorm"]})[0]
        dec_ms = (time.perf_counter() - t_dec) * 1000.0
        psnr = _psnr(rgb_out, ref["ref_rgb4_base"])
        print(
            f"ONNX [{codec.provider}] TX_max={np.max(np.abs(y_tx - ref['ref_y_tx'])):.2e}  "
            f"Anchor_max={np.max(np.abs(z0 - ref['ref_z0_norm'])):.2e}  "
            f"Den_max={np.max(np.abs(z_pair - ref['ref_z_pair_unnorm'])):.2e}  "
            f"ViT3D_PSNR={psnr:.2f} dB  dec={dec_ms:.1f} ms",
            flush=True,
        )
        assert psnr >= 33.0, f"Quantized ONNX ViT3D PSNR too low: {psnr:.2f} dB"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
