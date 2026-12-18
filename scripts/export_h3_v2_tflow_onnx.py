#!/usr/bin/env python3
"""Export H3-V2 Sharp + TFlow-RX V3-HR (384x216 @ 4 fps) to an ONNX/DirectML bundle."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aetv.bbfm_video import (
    H3BBFMCodec,
    VIDEO_GOP_FRAMES,
    VIDEO_HEIGHT,
    VIDEO_LATENTS,
    VIDEO_WIDTH,
    VideoReceiver,
    VideoTransmitter,
)
from aetv.bbfm_video_onnx import (
    TFLOW_RX_MODELS,
    VIDEO_ONNX_V2_FORMAT,
    OnnxH3VideoCodec,
    check_video_bundle,
)
from aetv.h3_rx_flow import H3SDTurboTemporalRefiner, H3V2FlowExtractor
from aetv.v9_h3 import DEFAULT_H3_VAE_DIR, LoRALinear
from aetv.v9_h3_v2 import AETVH3CodecV2, H3_GLOBAL_VALUES, H3_LAT_C, _ReplicateConv3d
from scripts.export_h3_onnx import (
    _ReplicateConv3dONNX,
    _StaticTemporalIsolatedGN,
    _ViTBlock,
    _convert_conv_or_lora,
    _convert_teacher_encoder_tree,
    _psnr,
    _reflect_pad_h2,
    _sha256,
)

DEFAULT_V2_SHARP_CKPT = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-sharp/best_ema.pt")
DEFAULT_TFLOW_CKPT = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-flow-rx-v3-hr/best_ema.pt")
DEFAULT_OUTPUT_DIR = Path("/pool0/aetv_h3_runs/bbfm-h3-v2-tflow-onnx")


class _GlobalAvgPool3dONNX(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3, 4), keepdim=True)


def _patch_3d_modules_for_onnx(root: nn.Module) -> None:
    """Replace custom replicate Conv3d & AdaptiveAvgPool3d(1) with opset-17 ONNX equivalents."""
    for mod in list(root.modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, _ReplicateConv3d):
                conv = child.conv
                k = conv.kernel_size
                rep = _ReplicateConv3dONNX(
                    conv.in_channels,
                    conv.out_channels,
                    (int(k[0]), int(k[1]), int(k[2])),
                )
                with torch.no_grad():
                    rep.conv.weight.copy_(conv.weight.float())
                    if conv.bias is not None and rep.conv.bias is not None:
                        rep.conv.bias.copy_(conv.bias.float())
                setattr(mod, child_name, rep)
            elif isinstance(child, nn.AdaptiveAvgPool3d):
                setattr(mod, child_name, _GlobalAvgPool3dONNX())


def _merge_lora_linears(root: nn.Module) -> int:
    merged = 0
    for mod in list(root.modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                base = child.base
                w = base.weight.float() + float(child.scale) * (
                    child.lora_up.weight.float() @ child.lora_down.weight.float()
                )
                lin = nn.Linear(base.in_features, base.out_features, bias=(base.bias is not None))
                with torch.no_grad():
                    lin.weight.copy_(w)
                    if base.bias is not None and lin.bias is not None:
                        lin.bias.copy_(base.bias.float())
                setattr(mod, child_name, lin)
                merged += 1
    return merged


def _reflect_pad_h4(x_flat: torch.Tensor) -> torch.Tensor:
    top = x_flat[:, :, 1:5].flip(2)
    bot = x_flat[:, :, -5:-1].flip(2)
    return torch.cat([top, x_flat, bot], dim=2)


class _EncoderPreConvOutCapture(nn.Module):
    def __init__(self, conv_out: nn.Module):
        super().__init__()
        self.conv_out = conv_out
        self.last_h_pre: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_h_pre = x
        return self.conv_out(x)


class ExportableH3V2TX(nn.Module):
    """Static-shape H3-V2 Sharp TX (`(win5, hs, prev_z1, has_prev_z1) -> (y_tx, z1_norm, z0_norm)`)."""

    def __init__(self, codec: AETVH3CodecV2):
        super().__init__()
        self.register_buffer("im_mean", codec.im_mean.detach().float().clone())
        self.register_buffer("im_std", codec.im_std.detach().float().clone())
        self.register_buffer("lat_mean", codec.lat_mean.detach().float().clone())
        self.register_buffer("lat_std", codec.lat_std.detach().float().clone())

        self.encoder = copy.deepcopy(codec.h3.encoder).float()
        _convert_teacher_encoder_tree(self.encoder)
        self._pre_cap = _EncoderPreConvOutCapture(self.encoder.conv_out)
        self.encoder.conv_out = self._pre_cap

        self.quant_conv = _convert_conv_or_lora(copy.deepcopy(codec.h3.quant_conv).float())
        self.tx_proj = copy.deepcopy(codec.tx_proj).float()
        self.tx_wide = copy.deepcopy(codec.tx_wide).float()
        _patch_3d_modules_for_onnx(self.tx_wide)
        self.global_encoder = copy.deepcopy(codec.global_encoder).float()
        self.main_values = int(codec.main_values)
        self.aux_values = int(codec.aux_values)
        self.thumb_shape = tuple(int(v) for v in codec.thumb_shape)

    def _to_input(self, x01: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x01.shape
        x2d = x01.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        padded = _reflect_pad_h2(x2d).view(b, t, c, 112, w).permute(0, 2, 1, 3, 4)
        return (padded - self.im_mean) / self.im_std

    def forward(
        self,
        win5: torch.Tensor,
        hs: torch.Tensor,
        prev_z1: torch.Tensor,
        has_prev_z1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = win5.shape[0]
        enc_dt = next(self.encoder.parameters()).dtype
        enc_in = self._to_input(win5).to(dtype=enc_dt)
        moments = self.quant_conv(self.encoder(enc_in)).float()[:, :H3_LAT_C]
        h_pre = self._pre_cap.last_h_pre
        assert h_pre is not None
        h_pre = h_pre.float()
        z0_norm = (moments[:, :, 0] - self.lat_mean) / self.lat_std
        z1_norm = (moments[:, :, 1] - self.lat_mean) / self.lat_std

        z_main_v1, z_aux_v1 = self.tx_proj(z0_norm, z1_norm, hs)
        gop_pad = self._to_input(win5[:, :, 1:])
        z_main, z_aux, dg_res = self.tx_wide(
            z_main_v1,
            z_aux_v1,
            z0_norm,
            z1_norm,
            hs,
            h_pre[:, :, 0],
            h_pre[:, :, 1],
            gop_pad,
            prev_z1=prev_z1,
            has_prev_z1=has_prev_z1,
        )

        vf = win5[:, :, 1:]
        m_all = vf.mean(dim=(2, 3, 4))
        s_all = torch.sqrt((vf - m_all.view(b, 3, 1, 1, 1)).pow(2).mean(dim=(2, 3, 4)))
        m_f0 = vf[:, :, 0].mean(dim=(2, 3))
        m_f3 = vf[:, :, -1].mean(dim=(2, 3))
        dv = vf[:, :, 1:] - vf[:, :, :-1]
        dv_m = dv.mean(dim=(2, 3, 4), keepdim=True)
        s_dv = torch.sqrt((dv - dv_m).pow(2).mean(dim=(2, 3, 4)))
        kh, kw = 108 // self.thumb_shape[0], 192 // self.thumb_shape[1]
        thumb = F.avg_pool2d(vf.mean(dim=2), kernel_size=(kh, kw), stride=(kh, kw)).flatten(1)
        stats = torch.cat([m_all, s_all, m_f0, m_f3, s_dv, thumb], dim=1)
        g_anchor = 2.0 * torch.tanh(self.global_encoder(stats) + dg_res)

        out_z = torch.cat(
            [z_main.reshape(b, self.main_values), z_aux.reshape(b, self.aux_values), g_anchor],
            dim=1,
        )
        rms = torch.sqrt(out_z.pow(2).mean(dim=1, keepdim=True) + 1e-6)
        return out_z / rms, z1_norm, z0_norm


class ExportableH3V2RxDenoiser(nn.Module):
    """Static-shape H3-V2 RX Denoiser + WidePipe."""

    def __init__(self, codec: AETVH3CodecV2):
        super().__init__()
        self.rx_denoiser = copy.deepcopy(codec.rx_denoiser).float()
        self.rx_wide = copy.deepcopy(codec.rx_wide).float()
        _patch_3d_modules_for_onnx(self.rx_denoiser)
        _patch_3d_modules_for_onnx(self.rx_wide)
        self.register_buffer("lat_mean", codec.lat_mean.detach().float().clone())
        self.register_buffer("lat_std", codec.lat_std.detach().float().clone())
        self.main_values = int(codec.main_values)
        self.aux_values = int(codec.aux_values)
        self.aux_channels = int(codec.aux_channels)
        self.lat_h = int(codec.lat_h)
        self.lat_w = int(codec.lat_w)

    def forward(
        self,
        y_rx: torch.Tensor,
        w_rx: torch.Tensor,
        prev_z0: torch.Tensor,
        prev_z1: torch.Tensor,
        prev_h: torch.Tensor,
        prev_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = y_rx.shape[0]
        w_rx = w_rx.clamp(0.0, 1.0)
        y_rx = y_rx.clamp(-20.0, 20.0)
        curr_conf = w_rx.mean(dim=1, keepdim=True)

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

        z0_v1, z1_v1, z0_cold_v1, gate_lat = self.rx_denoiser(
            z_main, w_main, z_aux, w_aux, g_rx, gw_rx, prev_z0, prev_z1, prev_conf, curr_conf, has_state
        )
        z0_clean, z1_clean, _, next_h, rx_lat_feat, vit_delta = self.rx_wide(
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
        z0_u = z0_clean * self.lat_std + self.lat_mean
        z1_u = z1_clean * self.lat_std + self.lat_mean
        z_pair = torch.stack([z0_u, z1_u], dim=2)
        return z_pair, z1_clean, next_h, rx_lat_feat, vit_delta


def _build_dec_bundle_from_codec(codec: AETVH3CodecV2) -> dict:
    import video_vae.vae_vit as vv

    dec_copy = copy.deepcopy(codec.h3.decoder).float().eval()
    _merge_lora_linears(dec_copy)
    pqc = copy.deepcopy(codec.h3.post_quant_conv).float().eval()

    img_ids = vv.create_token_ids((2, codec.lat_h, codec.lat_w), torch.device("cpu"), torch.float32).expand(1, -1, -1)
    suffix_ids = torch.zeros((1, 1 + dec_copy.num_register_tokens, 3), dtype=torch.float32)
    rope_cos, rope_sin = dec_copy.pos_embed(torch.cat([img_ids, suffix_ids], dim=1))
    b0 = dec_copy.transformer_blocks[0]
    cfg = {
        "embed_dim": int(dec_copy.x_embedder.out_features),
        "num_layers": len(dec_copy.transformer_blocks),
        "heads": int(b0.attn.heads),
        "dim_head": int(b0.attn.dim_head),
        "use_scale": bool(getattr(b0, "use_scale", False)),
        "num_register_tokens": int(dec_copy.num_register_tokens),
    }
    return {
        "config": cfg,
        "decoder_state": dec_copy.state_dict(),
        "post_quant_conv_weight": pqc.weight.detach().float().reshape(H3_LAT_C, H3_LAT_C),
        "post_quant_conv_bias": pqc.bias.detach().float(),
        "rope_cos": rope_cos.detach().float(),
        "rope_sin": rope_sin.detach().float(),
        "im_mean": codec.im_mean.detach().float(),
        "im_std": codec.im_std.detach().float(),
    }


class ExportableH3V2ViTDecoder(nn.Module):
    """Static-shape ViT3DDecoder with `vit_delta` injection and `vit_z1_tokens` output."""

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

    def forward(self, z_pair: torch.Tensor, vit_delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = z_pair.shape[0]
        tokens_24 = z_pair.permute(0, 2, 3, 4, 1).reshape(b, 168, 24)
        h = self.x_embedder(self.post_quant_linear(tokens_24)) + vit_delta
        cls_zero = torch.zeros((b, 1, 2048), dtype=h.dtype, device=h.device)
        h = torch.cat([h, self.register_tokens.expand(b, -1, -1), cls_zero], dim=1)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin)
        h_norm = self.norm_out(h)
        vit_z1_tokens = h_norm[:, 84:168, :]
        out = self.proj_out(h_norm)[:, :168, :]
        vid = out.view(b, 2, 7, 12, 3, 4, 16, 16).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, 3, 8, 112, 192)
        rgb = vid[:, :, 4:8, 2:110, :] * self.im_std + self.im_mean
        return rgb.clamp(0.0, 1.0), vit_z1_tokens


class ExportableH3V2PxEnhancer(nn.Module):
    """Static-shape V1 `px_refiner` + V2 `px_enhancer`."""

    def __init__(self, codec: AETVH3CodecV2):
        super().__init__()
        self.px_refiner = copy.deepcopy(codec.px_refiner).float()
        self.px_enhancer = copy.deepcopy(codec.px_enhancer).float()
        _patch_3d_modules_for_onnx(self.px_refiner)
        _patch_3d_modules_for_onnx(self.px_enhancer)
        self.pad_top = int(codec.pad_top)

    def forward(
        self,
        rgb_base: torch.Tensor,
        w_main: torch.Tensor,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
        prev_rgb_last: torch.Tensor,
        prev_conf: torch.Tensor,
        curr_conf: torch.Tensor,
        has_state: torch.Tensor,
    ) -> torch.Tensor:
        rgb_v1, gate_px = self.px_refiner(rgb_base, prev_rgb_last, prev_conf, curr_conf, has_state)
        rgb_v2 = self.px_enhancer(
            rgb_v1,
            w_main,
            rx_lat_feat,
            vit_z1_tokens,
            prev_rgb_last,
            gate_px,
            curr_conf,
            pad_top=self.pad_top,
        )
        return rgb_v2


class ExportableTFlowVaeEnc(nn.Module):
    def __init__(self, refiner: H3SDTurboTemporalRefiner):
        super().__init__()
        self.encoder = copy.deepcopy(refiner.vae.encoder)
        self.quant_conv = copy.deepcopy(refiner.vae.quant_conv)
        self.scaling_factor = float(refiner.scaling_factor)

    def forward(self, rgb_v2: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = rgb_v2.shape
        flat = rgb_v2.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        up = F.interpolate(flat, size=(216, 384), mode="bicubic", align_corners=False)
        padded = _reflect_pad_h4(up).clamp(0.0, 1.0) * 2.0 - 1.0
        dt = self.encoder.conv_in.weight.dtype
        moments = self.quant_conv(self.encoder(padded.to(dtype=dt)))
        z = moments[:, :4].float() * self.scaling_factor
        return z.view(b, t, 4, 28, 48).permute(0, 2, 1, 3, 4).contiguous()


class ExportableTFlowCtx(nn.Module):
    def __init__(self, refiner: H3SDTurboTemporalRefiner):
        super().__init__()
        self.ctx_embed = copy.deepcopy(refiner.ctx_embed).float()

    def forward(
        self,
        w_main: torch.Tensor,
        rx_lat_feat: torch.Tensor,
        vit_z1_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_mean = w_main.float().mean(dim=1, keepdim=True)
        w_min = w_main.float().amin(dim=1, keepdim=True)
        w_up = F.interpolate(torch.cat([w_mean, w_min], dim=1), size=(28, 48), mode="bilinear", align_corners=False)
        w_up5 = w_up.unsqueeze(2).expand(1, 2, 5, 28, 48)
        ctx_5f = self.ctx_embed(rx_lat_feat, vit_z1_tokens, w_mean, w_min, t=5)
        return ctx_5f, w_up5


class ExportableTFlowUNetStep(nn.Module):
    def __init__(self, refiner: H3SDTurboTemporalRefiner):
        super().__init__()
        self.step_scale = float(refiner.step_scale)
        self.cond_in = copy.deepcopy(refiner.cond_in).float()
        self.temporal_blocks = copy.deepcopy(refiner.temporal_blocks).float()
        self.unet = copy.deepcopy(refiner.unet)
        for mod in self.unet.modules():
            mod._forward_hooks.clear()
            mod._forward_pre_hooks.clear()
        _merge_lora_linears(self.unet)
        self._cur_cond_res: torch.Tensor | None = None

        def _conv_in_hook(_mod, _inp, out):
            assert self._cur_cond_res is not None
            return out + self._cur_cond_res.to(dtype=out.dtype)

        self.unet.conv_in.register_forward_hook(_conv_in_hook)

        def _make_temp_hook(key: str):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (self.temporal_blocks[key](out[0], 1, 5), *out[1:])
                return self.temporal_blocks[key](out, 1, 5)

            return _hook

        self.unet.mid_block.register_forward_hook(_make_temp_hook("mid"))
        self.unet.up_blocks[1].register_forward_hook(_make_temp_hook("up1"))
        self.unet.up_blocks[2].register_forward_hook(_make_temp_hook("up2"))
        self.unet.up_blocks[3].register_forward_hook(_make_temp_hook("up3"))

        self.register_buffer(
            "is_anchor_map",
            torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32).view(1, 1, 5, 1, 1).expand(1, 1, 5, 28, 48).clone(),
        )
        self.register_buffer(
            "fpos_map",
            torch.linspace(-1.0, 1.0, 5, dtype=torch.float32).view(1, 1, 5, 1, 1).expand(1, 1, 5, 28, 48).clone(),
        )

    def forward(
        self,
        z_5f: torch.Tensor,
        z_cond_5f: torch.Tensor,
        w_up5: torch.Tensor,
        hp_map: torch.Tensor,
        ctx_5f: torch.Tensor,
        ts_val: torch.Tensor,
        step_id_val: torch.Tensor,
    ) -> torch.Tensor:
        step_map = step_id_val.float().view(1, 1, 1, 1, 1).expand(1, 1, 5, 28, 48)
        cond_5d = torch.cat([z_cond_5f, w_up5, self.is_anchor_map, hp_map, self.fpos_map, step_map], dim=1)
        cond_flat = cond_5d.permute(0, 2, 1, 3, 4).reshape(5, 10, 28, 48).float()
        self._cur_cond_res = self.cond_in(cond_flat)

        unet_dt = self.unet.conv_in.weight.dtype
        z_in = z_5f.permute(0, 2, 1, 3, 4).reshape(5, 4, 28, 48).to(dtype=unet_dt)
        ts = ts_val.float().view(1).expand(5)
        out_unet = self.unet(z_in, ts, encoder_hidden_states=ctx_5f.to(dtype=unet_dt), return_dict=False)[0]
        return (-self.step_scale * out_unet.float()).view(1, 5, 4, 28, 48).permute(0, 2, 1, 3, 4).contiguous()


class ExportableTFlowVaeDec(nn.Module):
    def __init__(self, refiner: H3SDTurboTemporalRefiner):
        super().__init__()
        self.post_quant_conv = copy.deepcopy(refiner.vae.post_quant_conv)
        self.decoder = copy.deepcopy(refiner.vae.decoder)
        self.scaling_factor = float(refiner.scaling_factor)

    def forward(self, z_out_4f: torch.Tensor) -> torch.Tensor:
        dt = self.decoder.conv_in.weight.dtype
        z_flat = (z_out_4f.permute(0, 2, 1, 3, 4).reshape(4, 4, 28, 48) / self.scaling_factor).to(dtype=dt)
        dec = self.decoder(self.post_quant_conv(z_flat)).float()
        cropped = (dec[:, :, 4:220, :].clamp(-1.0, 1.0) + 1.0) * 0.5
        return cropped.view(1, 4, 3, 216, 384).permute(0, 2, 1, 3, 4).contiguous()


def _export_and_check(
    mod: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    out_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    fp16: bool = False,
    half_submods: tuple[str, ...] = (),
    external_data: bool = False,
    use_cuda: bool = False,
) -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    m = mod.to(device=dev, dtype=(torch.float16 if fp16 else torch.float32)).eval()
    for attr in half_submods:
        getattr(m, attr).to(dtype=torch.float16)
    ins = tuple(t.to(device=dev, dtype=(torch.float16 if fp16 else torch.float32)) for t in inputs)

    with torch.no_grad():
        if external_data:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_onnx = Path(tmp) / out_path.name
                torch.onnx.export(
                    m,
                    ins,
                    str(tmp_onnx),
                    input_names=input_names,
                    output_names=output_names,
                    opset_version=17,
                    dynamo=False,
                )
                data_path = out_path.with_name(out_path.name + ".data")
                data_path.unlink(missing_ok=True)
                model = onnx.load(str(tmp_onnx), load_external_data=True)
                onnx.save_model(
                    model,
                    str(out_path),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=data_path.name,
                    size_threshold=1024,
                )
                del model
        else:
            out_path.with_name(out_path.name + ".data").unlink(missing_ok=True)
            torch.onnx.export(
                m,
                ins,
                str(out_path),
                input_names=input_names,
                output_names=output_names,
                opset_version=17,
                dynamo=False,
            )
    onnx.checker.check_model(str(out_path))
    m.cpu()
    del m, ins
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print(f"Exported {out_path.name} ({'FP16' if fp16 else 'FP32'}, {time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2-ckpt", type=Path, default=DEFAULT_V2_SHARP_CKPT)
    ap.add_argument("--tflow-ckpt", type=Path, default=DEFAULT_TFLOW_CKPT)
    ap.add_argument("--vae-dir", type=Path, default=DEFAULT_H3_VAE_DIR)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--file-prefix", default="")
    ap.add_argument("--manifest-name", default="manifest.json")
    ap.add_argument("--mode", default="")
    ap.add_argument("--pt-output", type=Path, default=None)
    ap.add_argument("--block-size", type=int, default=32)
    args = ap.parse_args()

    pfx = str(args.file_prefix)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load PyTorch H3-V2 Sharp + TFlow-RX V3-HR and run a 2-GOP reference pass
    v2_ckpt = torch.load(args.v2_ckpt, map_location="cpu", weights_only=False)
    v2_cfg = v2_ckpt.get("model_config", {})
    codec = AETVH3CodecV2(
        dec_lora_rank=int(v2_cfg.get("dec_lora_rank", 64)),
        full_encoder=bool(v2_cfg.get("full_encoder", True)),
        vae_dir=args.vae_dir,
        load_base_weights=True,
    )
    codec.load_adapter_state_dict(v2_ckpt["model_state_dict"])
    codec.h3.encoder.gradient_checkpointing = False
    codec.h3.decoder.gradient_checkpointing = False
    codec.eval()

    rng = np.random.default_rng(123)
    gop0_u8 = rng.integers(20, 235, size=(4, 108, 192, 3), dtype=np.uint8)
    gop1_u8 = np.clip(gop0_u8.astype(np.int32) + rng.integers(-12, 13, size=gop0_u8.shape), 0, 255).astype(np.uint8)
    g0_t = torch.from_numpy(gop0_u8).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    g1_t = torch.from_numpy(gop1_u8).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0

    ref_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    codec.to_device_preserving_bf16_base(ref_dev).eval()
    ext = H3V2FlowExtractor(codec)
    tflow_ckpt = torch.load(args.tflow_ckpt, map_location="cpu", weights_only=False)
    refiner = H3SDTurboTemporalRefiner(
        lora_rank=int(tflow_ckpt.get("model_config", {}).get("lora_rank", 32)),
        step_scale=float(tflow_ckpt.get("model_config", {}).get("step_scale", 0.35)),
    ).to_device_preserving_bf16_base(ref_dev).eval()
    refiner.load_adapter_state_dict(tflow_ckpt["model_state_dict"])

    with torch.inference_mode():
        y0_pt, tx_s = codec.encode_gop(g0_t.to(ref_dev))
        y1_pt, _ = codec.encode_gop(g1_t.to(ref_dev), tx_state=tx_s)

        rb0_pt, rx_s, _, _ = codec.decode_gop(y0_pt.float(), torch.ones_like(y0_pt))
        wm0, rf0, vt0 = ext.pop()
        _, pt_2x_0, pz = refiner.refine_gop(rb0_pt, wm0, rf0, vt0, prev_z_ref=None)

        rb1_pt, _, _, _ = codec.decode_gop(y1_pt.float(), torch.ones_like(y1_pt), rx_state=rx_s)
        wm1, rf1, vt1 = ext.pop()
        _, pt_2x_1, _ = refiner.refine_gop(rb1_pt, wm1, rf1, vt1, prev_z_ref=pz)

        y0_np = y0_pt[0].float().cpu().numpy()
        y1_np = y1_pt[0].float().cpu().numpy()
        pt_rb1_np = rb1_pt.float().cpu().numpy()
        pt_2x_0_u8 = (pt_2x_0[0].float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 3, 0).cpu().numpy())
        pt_2x_1_u8 = (pt_2x_1[0].float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 3, 0).cpu().numpy())

    ext.remove()
    codec.cpu()
    refiner.cpu()
    torch.cuda.empty_cache()

    # 2. Build exportable modules & verify CPU parity for H3-V2 pieces
    tx_mod = ExportableH3V2TX(codec).eval()
    rx_den_mod = ExportableH3V2RxDenoiser(codec).eval()
    dec_bundle = _build_dec_bundle_from_codec(codec)
    vit_mod = ExportableH3V2ViTDecoder(dec_bundle).eval()
    px_mod = ExportableH3V2PxEnhancer(codec).eval()

    del codec
    gc.collect()

    dummy_win5 = torch.cat([g0_t[:, :, 0:1], g0_t], dim=2)
    dummy_hs = torch.zeros((1, 1), dtype=torch.float32)
    dummy_pz1 = torch.zeros((1, 24, 7, 12), dtype=torch.float32)
    dummy_hpz1 = torch.zeros((1, 1, ), dtype=torch.float32)
    with torch.no_grad():
        y0_exp, z1_exp, _ = tx_mod(dummy_win5, dummy_hs, dummy_pz1, dummy_hpz1)
        y0_exp_np = y0_exp[0].numpy()
        tx_diff = float(np.max(np.abs(y0_exp_np - y0_np)))
        tx_rmse = float(np.sqrt(np.mean((y0_exp_np - y0_np) ** 2)))
        tx_cos = float(np.dot(y0_exp_np, y0_np) / (np.linalg.norm(y0_exp_np) * np.linalg.norm(y0_np)))
        print(
            f"Pre-export H3-V2 TX vs PyTorch ({ref_dev}): rmse={tx_rmse:.2e} cos={tx_cos:.6f} max_abs={tx_diff:.2e}",
            flush=True,
        )
        assert tx_rmse < 2e-2 and tx_cos > 0.9995, f"TX wrapper mismatch: rmse={tx_rmse} cos={tx_cos} max={tx_diff}"

    # Export H3-V2 graphs
    _export_and_check(
        tx_mod,
        (dummy_win5, dummy_hs, dummy_pz1, dummy_hpz1),
        out / f"{pfx}tx_v2.onnx",
        input_names=["win5", "hs", "prev_z1", "has_prev_z1"],
        output_names=["y_tx", "z1_norm", "z0_norm"],
        fp16=False,
        half_submods=("encoder", "quant_conv"),
        use_cuda=True,
    )
    del tx_mod

    dummy_y = torch.from_numpy(y0_np).reshape(1, VIDEO_LATENTS)
    dummy_w = torch.ones_like(dummy_y)
    dummy_pz0 = torch.zeros((1, 24, 7, 12), dtype=torch.float32)
    dummy_ph = torch.zeros((1, 64, 7, 12), dtype=torch.float32)
    dummy_pc = torch.zeros((1, 1), dtype=torch.float32)
    with torch.no_grad():
        zp_ex, _, nh_ex, rf_ex, vd_ex = rx_den_mod(dummy_y, dummy_w, dummy_pz0, dummy_pz1, dummy_ph, dummy_pc, dummy_hs)
        ref_z_pair = zp_ex.clone()
        ref_vdelta = vd_ex.clone()
        ref_rfeat = rf_ex.clone()

    _export_and_check(
        rx_den_mod,
        (dummy_y, dummy_w, dummy_pz0, dummy_pz1, dummy_ph, dummy_pc, dummy_hs),
        out / f"{pfx}rx_denoiser.onnx",
        input_names=["y_rx", "w_rx", "prev_z0", "prev_z1", "prev_h", "prev_conf", "has_state"],
        output_names=["z_pair", "z1_clean", "next_h", "rx_lat_feat", "vit_delta"],
        fp16=False,
        use_cuda=True,
    )
    del rx_den_mod

    with torch.no_grad():
        ref_rb, ref_vt = vit_mod(ref_z_pair, ref_vdelta)
        ref_rb = ref_rb.clone()
        ref_vt = ref_vt.clone()

    with tempfile.TemporaryDirectory() as tmp:
        raw_vit = Path(tmp) / "vit_decoder_fp32.onnx"
        t0 = time.perf_counter()
        torch.onnx.export(
            vit_mod.cpu(),
            (ref_z_pair.cpu(), ref_vdelta.cpu()),
            str(raw_vit),
            input_names=["z_pair", "vit_delta"],
            output_names=["rgb_base", "vit_z1_tokens"],
            opset_version=17,
            dynamo=False,
        )
        raw_model = onnx.load(str(raw_vit), load_external_data=False)
        exclude_nodes = [
            n.name
            for n in raw_model.graph.node
            if n.op_type in ("MatMul", "Gemm") and not n.name.startswith("/blocks.")
        ]
        print(f"Quantizing ViT3DDecoder W4_asym g={args.block_size} (excluding {len(exclude_nodes)} nodes)...", flush=True)
        quantizer = MatMulNBitsQuantizer(
            str(raw_vit),
            block_size=args.block_size,
            is_symmetric=False,
            accuracy_level=4,
            nodes_to_exclude=exclude_nodes,
        )
        quantizer.process()
        vit_out = out / f"{pfx}vit_decoder.onnx"
        out.joinpath(f"{pfx}vit_decoder.onnx.data").unlink(missing_ok=True)
        quantizer.model.save_model_to_file(str(vit_out), use_external_data_format=True)
        onnx.checker.check_model(str(vit_out))
        print(f"Saved quantized {vit_out.name} ({time.perf_counter() - t0:.1f}s)", flush=True)
    del vit_mod
    gc.collect()

    dummy_wm = torch.ones((1, 24, 7, 12), dtype=torch.float32)
    dummy_prev_rgb = torch.zeros((1, 3, 108, 192), dtype=torch.float32)
    dummy_cc = torch.ones((1, 1), dtype=torch.float32)
    with torch.no_grad():
        ref_rgb_v2 = px_mod(ref_rb, dummy_wm, ref_rfeat, ref_vt, dummy_prev_rgb, dummy_pc, dummy_cc, dummy_hs).clone()

    _export_and_check(
        px_mod,
        (ref_rb, dummy_wm, ref_rfeat, ref_vt, dummy_prev_rgb, dummy_pc, dummy_cc, dummy_hs),
        out / f"{pfx}px_enhancer.onnx",
        input_names=["rgb_base", "w_main", "rx_lat_feat", "vit_z1_tokens", "prev_rgb_last", "prev_conf", "curr_conf", "has_state"],
        output_names=["rgb_v2"],
        fp16=False,
        use_cuda=True,
    )
    del px_mod
    gc.collect()

    # 3. Export TFlow-RX V3-HR graphs
    vae_enc_mod = ExportableTFlowVaeEnc(refiner).eval()
    with torch.no_grad():
        ref_z_cond = vae_enc_mod.float()(ref_rgb_v2).clone()
    _export_and_check(
        vae_enc_mod,
        (ref_rgb_v2,),
        out / f"{pfx}tflow_vae_enc.onnx",
        input_names=["rgb_v2"],
        output_names=["z_cond"],
        fp16=False,
        half_submods=("encoder", "quant_conv"),
        use_cuda=True,
    )
    del vae_enc_mod

    ctx_mod = ExportableTFlowCtx(refiner).eval()
    with torch.no_grad():
        ref_ctx5, ref_wup5 = ctx_mod(dummy_wm, ref_rfeat, ref_vt)
    _export_and_check(
        ctx_mod,
        (dummy_wm, ref_rfeat, ref_vt),
        out / f"{pfx}tflow_ctx.onnx",
        input_names=["w_main", "rx_lat_feat", "vit_z1_tokens"],
        output_names=["ctx_5f", "w_up5"],
        fp16=False,
        use_cuda=True,
    )
    del ctx_mod

    unet_mod = ExportableTFlowUNetStep(refiner).eval()
    dummy_z5 = ref_z_cond[:, :, 0:1].expand(1, 4, 5, 28, 48).clone()
    dummy_hp5 = torch.zeros((1, 1, 5, 28, 48), dtype=torch.float32)
    dummy_ts = torch.tensor([500.0], dtype=torch.float32)
    dummy_sid = torch.tensor([0.0], dtype=torch.float32)
    _export_and_check(
        unet_mod,
        (dummy_z5, dummy_z5, ref_wup5, dummy_hp5, ref_ctx5, dummy_ts, dummy_sid),
        out / f"{pfx}tflow_unet.onnx",
        input_names=["z_5f", "z_cond_5f", "w_up5", "hp_map", "ctx_5f", "ts_val", "step_id_val"],
        output_names=["delta_5f"],
        fp16=False,
        half_submods=("unet",),
        external_data=True,
        use_cuda=True,
    )
    del unet_mod

    vae_dec_mod = ExportableTFlowVaeDec(refiner).eval()
    _export_and_check(
        vae_dec_mod,
        (ref_z_cond,),
        out / f"{pfx}tflow_vae_dec.onnx",
        input_names=["z_out_4f"],
        output_names=["rgb_2x"],
        fp16=False,
        half_submods=("post_quant_conv", "decoder"),
        use_cuda=True,
    )
    del vae_dec_mod, refiner
    gc.collect()

    # 4. Write manifest & verify checksums (and optional combined .pt)
    expected_onnx_files = [
        f"{pfx}tx_v2.onnx",
        f"{pfx}rx_denoiser.onnx",
        f"{pfx}vit_decoder.onnx",
        f"{pfx}vit_decoder.onnx.data",
        f"{pfx}px_enhancer.onnx",
        f"{pfx}tflow_vae_enc.onnx",
        f"{pfx}tflow_ctx.onnx",
        f"{pfx}tflow_unet.onnx",
        f"{pfx}tflow_unet.onnx.data",
        f"{pfx}tflow_vae_dec.onnx",
    ]
    files = {}
    for fname in sorted(expected_onnx_files):
        p = out / fname
        if p.is_file():
            files[fname] = _sha256(p)
            print(f"  {fname}: {p.stat().st_size / (1024 ** 2):.2f} MB", flush=True)

    component_names = ("tx_v2", "rx_denoiser", "vit_decoder", "px_enhancer", *TFLOW_RX_MODELS)
    manifest = {
        "format": VIDEO_ONNX_V2_FORMAT,
        "encoder": f"{pfx}tx_v2.onnx",
        "components": {name: f"{pfx}{name}.onnx" for name in component_names},
        "rx_refiner": "h3_sdturbo_temporal_v3_hr_fp16",
        "quantization": f"vit_int4_block{args.block_size}_asymmetric_blocks_only",
        "output_resolution": [384, 216],
        "step": int(v2_ckpt.get("step", 0)),
        "tflow_step": int(tflow_ckpt.get("step", 0)),
        "tflow_rx_files": list(TFLOW_RX_MODELS),
        "files": files,
    }
    if args.mode:
        manifest["mode"] = str(args.mode)
    manifest_path = out / args.manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    check_video_bundle(manifest_path, verify=True)

    if args.pt_output is not None:
        pt_out = args.pt_output.resolve()
        pt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": "hf-sc22-h3-v2-tflow",
                "mode": args.mode or "HF-SC22",
                "step": int(v2_ckpt.get("step", 0)),
                "tflow_step": int(tflow_ckpt.get("step", 0)),
                "v2_config": v2_cfg,
                "v2_state_dict": v2_ckpt["model_state_dict"],
                "tflow_config": tflow_ckpt.get("model_config", {}),
                "tflow_state_dict": tflow_ckpt["model_state_dict"],
            },
            pt_out,
        )
        print(f"Saved combined PyTorch checkpoint: {pt_out} ({pt_out.stat().st_size / (1024 ** 2):.2f} MB)", flush=True)

    # 5. End-to-end 2-GOP parity + latency verification on CUDA and CPU
    for dev in ("cuda", "cpu"):
        try:
            onnx_tx = OnnxH3VideoCodec(manifest_path, device=dev, encode=True)
            onnx_rx = OnnxH3VideoCodec(manifest_path, device=dev, encode=False)
        except Exception as exc:
            print(f"Skipping {dev} parity check: {exc}", flush=True)
            continue

        t0 = time.perf_counter()
        oy0 = onnx_tx.encode_gop(gop0_u8)
        oy1 = onnx_tx.encode_gop(gop1_u8)
        tx_ms = (time.perf_counter() - t0) * 500.0

        t1 = time.perf_counter()
        rec0 = onnx_rx.decode_gop(oy0)
        rec1 = onnx_rx.decode_gop(oy1)
        rx_ms = (time.perf_counter() - t1) * 500.0

        tx_err0 = float(np.max(np.abs(oy0 - y0_np)))
        tx_err1 = float(np.max(np.abs(oy1 - y1_np)))
        tx_rmse0 = float(np.sqrt(np.mean((oy0 - y0_np) ** 2)))
        tx_rmse1 = float(np.sqrt(np.mean((oy1 - y1_np) ** 2)))
        tx_cos0 = float(np.dot(oy0, y0_np) / (np.linalg.norm(oy0) * np.linalg.norm(y0_np)))
        tx_cos1 = float(np.dot(oy1, y1_np) / (np.linalg.norm(oy1) * np.linalg.norm(y1_np)))
        psnr0 = _psnr(rec0.astype(np.float32) / 255.0, pt_2x_0_u8.astype(np.float32) / 255.0)
        psnr1 = _psnr(rec1.astype(np.float32) / 255.0, pt_2x_1_u8.astype(np.float32) / 255.0)
        print(
            f"ONNX [{onnx_tx.provider}] TX rmse=({tx_rmse0:.2e}, {tx_rmse1:.2e}) cos=({tx_cos0:.6f}, {tx_cos1:.6f}) max=({tx_err0:.2e}, {tx_err1:.2e}) ({tx_ms:.1f} ms/GOP) | "
            f"RX_shape={rec1.shape} ({rx_ms:.1f} ms/GOP) | "
            f"TFlow 384x216 parity PSNR=({psnr0:.2f}, {psnr1:.2f}) dB",
            flush=True,
        )
        assert tx_rmse0 < 2e-2 and tx_rmse1 < 2e-2 and tx_cos0 > 0.9995 and tx_cos1 > 0.9995
        assert rec1.shape == (4, 216, 384, 3), f"Expected (4, 216, 384, 3), got {rec1.shape}"
        assert psnr0 >= 30.0 and psnr1 >= 30.0, f"RX 384x216 parity PSNR too low: {psnr0}, {psnr1}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
