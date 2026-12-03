"""Export and publish fixed-shape AETV inference graphs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AETV_MODES
from .models import AETVAutoencoder


class _AC16Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, frames):
        return self.model.encode_gop(frames)


class _AC16Decoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, latents, weights):
        return self.model.decode_gop(latents, weights)[0]


class _DecoderForExport(torch.nn.Module):
    def __init__(self, decoder: torch.nn.Module, output_shape: tuple[int, int, int]):
        super().__init__()
        self.decoder = decoder
        self.output_shape = output_shape

    def forward(self, latents: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents, weights, self.output_shape)


class _OnnxRMSNorm(nn.Module):
    """Opset-18 compatible RMSNorm decomposition for ONNX export."""

    def __init__(self, mod: nn.RMSNorm):
        super().__init__()
        self.eps = float(mod.eps if mod.eps is not None else 1e-5)
        self.weight = mod.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return y * self.weight if self.weight is not None else y


def _replace_rms_norm_for_onnx(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, _OnnxRMSNorm(child))
        else:
            _replace_rms_norm_for_onnx(child)


class _OnnxFastPadConv3d(nn.Module):
    """Native Conv3d with Concat-based reflect/replicate/zero padding for fast ORT CUDA & TensorRT.

    Eliminates ORT CUDA's slow 5D Pad(mode='reflect'/'replicate') kernel (~29 ms/op) while keeping
    native 5D Conv3d so both cuDNN and TensorRT can select optimal NDHWC FP16 Tensor Core kernels.
    """

    def __init__(self, conv3d: nn.Conv3d):
        super().__init__()
        self.padding = conv3d.padding
        self.kernel_size = conv3d.kernel_size
        self.pad_mode = getattr(conv3d, "pad_mode", "constant")
        self.pad_mode_t = getattr(conv3d, "pad_mode_t", "constant")
        self.causal = getattr(conv3d, "causal", True)
        self.conv = nn.Conv3d(
            conv3d.in_channels,
            conv3d.out_channels,
            conv3d.kernel_size,
            stride=conv3d.stride,
            padding=0,
            dilation=conv3d.dilation,
            groups=conv3d.groups,
            bias=conv3d.bias is not None,
        ).to(device=conv3d.weight.device, dtype=conv3d.weight.dtype)
        self.conv.weight.data.copy_(conv3d.weight.detach())
        if conv3d.bias is not None and self.conv.bias is not None:
            self.conv.bias.data.copy_(conv3d.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if sum(self.padding) > 0:
            ph, pw = self.padding[1], self.padding[2]
            if ph > 0:
                if self.pad_mode == "reflect" and ph == 1:
                    x = torch.cat([x[..., 1:2, :], x, x[..., -2:-1, :]], dim=-2)
                elif self.pad_mode == "replicate" and ph == 1:
                    x = torch.cat([x[..., :1, :], x, x[..., -1:, :]], dim=-2)
                else:
                    x = F.pad(x, (0, 0, ph, ph, 0, 0), mode=self.pad_mode)
            if pw > 0:
                if self.pad_mode == "reflect" and pw == 1:
                    x = torch.cat([x[..., :, 1:2], x, x[..., :, -2:-1]], dim=-1)
                elif self.pad_mode == "replicate" and pw == 1:
                    x = torch.cat([x[..., :, :1], x, x[..., :, -1:]], dim=-1)
                else:
                    x = F.pad(x, (pw, pw, 0, 0, 0, 0), mode=self.pad_mode)
            d = x.shape[2]
            if d > 1:
                pt_l = self.padding[0] * 2 if self.causal else self.padding[0]
                pt_r = 0 if self.causal else self.padding[0]
                if pt_l > 0 or pt_r > 0:
                    if self.pad_mode_t == "constant":
                        z1 = x[:, :, :1, :, :] * 0.0
                        parts = []
                        if pt_l > 0:
                            parts.append(z1.expand(-1, -1, pt_l, -1, -1))
                        parts.append(x)
                        if pt_r > 0:
                            parts.append(z1.expand(-1, -1, pt_r, -1, -1))
                        x = torch.cat(parts, dim=2)
                    else:
                        x = F.pad(x, (0, 0, 0, 0, pt_l, pt_r), mode=self.pad_mode_t)
            else:
                if self.pad_mode_t == "constant":
                    z1 = x[:, :, :1, :, :] * 0.0
                    x = torch.cat([z1.expand(-1, -1, self.kernel_size[0] - 1, -1, -1), x], dim=2)
                else:
                    x = x.expand(-1, -1, self.kernel_size[0], -1, -1)
        return self.conv(x)


class _OnnxMeanPool3d(nn.Module):
    """Fast ReduceMean replacement for AdaptiveAvgPool3d(1) in ORT CUDA / TensorRT."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.float().mean(dim=(2, 3, 4), keepdim=True).to(x.dtype)


def _optimize_3d_modules_for_onnx(module: nn.Module) -> None:
    """Replace slow 5D reflect/replicate Pad and AdaptiveAvgPool3d(1) ops while keeping native Conv3d."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d) and hasattr(child, "_apply_padding"):
            setattr(module, name, _OnnxFastPadConv3d(child))
        elif isinstance(child, nn.AdaptiveAvgPool3d) and child.output_size in (1, (1, 1, 1)):
            setattr(module, name, _OnnxMeanPool3d())
        else:
            _optimize_3d_modules_for_onnx(child)

    for m in module.modules():
        cls_name = m.__class__.__name__
        if cls_name == "Downsample3D" and getattr(m, "space_stride", 1) == 2:
            pad_mode = getattr(m, "pad_mode", "constant")

            def _fast_down_forward(x, _m=m, _mode=pad_mode):
                if _mode == "reflect":
                    x = torch.cat([x, x[..., -2:-1, :]], dim=-2)
                    x = torch.cat([x, x[..., :, -2:-1]], dim=-1)
                elif _mode == "replicate":
                    x = torch.cat([x, x[..., -1:, :]], dim=-2)
                    x = torch.cat([x, x[..., :, -1:]], dim=-1)
                else:
                    x = F.pad(x, (0, 1, 0, 1, 0, 0), mode=_mode)
                return _m.conv(x)

            m.forward = _fast_down_forward
        elif cls_name == "_ReplicateConv3d" and getattr(m, "tp", 0) == 1:

            def _fast_rep_forward(x, _m=m):
                x = torch.cat([x[:, :, :1], x, x[:, :, -1:]], dim=2)
                return _m.conv(x)

            m.forward = _fast_rep_forward


class _QuadRFH3EncoderExport(nn.Module):
    """Explicit-state ONNX export wrapper for ``QuadRFH3Codec.encode_gop``."""

    def __init__(self, codec):
        super().__init__()
        self.codec = codec

    def forward(self, video: torch.Tensor, prev_frame: torch.Tensor, has_state: torch.Tensor):
        c = self.codec
        b = video.shape[0]
        seam_mad = (video[:, :, 0:1].float() - prev_frame.float()).abs().mean(dim=(1, 2, 3, 4)).view(b, 1)
        hs = has_state.float() * (seam_mad <= 0.18).float()
        hs5 = hs.view(b, 1, 1, 1, 1).to(video.dtype)
        anchor = hs5 * prev_frame + (1.0 - hs5) * video[:, :, 0:1]
        win5 = torch.cat([anchor, video], dim=2)
        x_in = ((win5.float() - c.im_mean) / c.im_std).to(video.dtype)
        moments = c.h3.encode(x_in)
        z_raw = moments[:, :24]
        z0_norm = ((z_raw[:, :, 0].float() - c.lat_mean) / c.lat_std).to(video.dtype)
        z1_norm = ((z_raw[:, :, 1].float() - c.lat_mean) / c.lat_std).to(video.dtype)
        z_main, z_aux = c.tx_proj(z0_norm, z1_norm, hs.to(video.dtype))

        vf = video.float()
        v_mean = vf.mean(dim=2)
        th, tw = c.thumb_shape
        h, w = v_mean.shape[-2], v_mean.shape[-1]
        rows = []
        for i in range(th):
            r0 = (i * h) // th
            r1 = ((i + 1) * h + th - 1) // th
            cols = []
            for j in range(tw):
                c0 = (j * w) // tw
                c1 = ((j + 1) * w + tw - 1) // tw
                cols.append(v_mean[:, :, r0:r1, c0:c1].mean(dim=(2, 3), keepdim=True))
            rows.append(torch.cat(cols, dim=3))
        thumb = torch.cat(rows, dim=2).flatten(1)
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
        ).to(video.dtype)
        g_anchor = 2.0 * torch.tanh(c.global_encoder(stats))
        out_z = torch.cat([z_main.reshape(b, c.main_values), z_aux.reshape(b, c.aux_values), g_anchor], dim=1)
        rms = torch.sqrt(torch.mean(out_z.float() ** 2, dim=1, keepdim=True) + 1e-6)
        y_tx = (out_z.float() / rms).to(video.dtype)
        return y_tx, video[:, :, -1:]


class _QuadRFH3DecoderExport(nn.Module):
    """Explicit-state ONNX export wrapper for ``QuadRFH3Codec.decode_gop``."""

    def __init__(self, codec):
        super().__init__()
        self.codec = codec

    def forward(
        self,
        y_rx: torch.Tensor,
        w_rx: torch.Tensor,
        prev_z0: torch.Tensor,
        prev_z1: torch.Tensor,
        prev_rgb: torch.Tensor,
        prev_conf: torch.Tensor,
        has_state: torch.Tensor,
    ):
        c = self.codec
        dt = y_rx.dtype
        b = y_rx.shape[0]
        w_rx = w_rx.clamp(0.0, 1.0)
        y_rx = y_rx.clamp(-20.0, 20.0)
        curr_conf = w_rx.float().mean(dim=1, keepdim=True).to(dt)

        z_main = y_rx[:, : c.main_values].reshape(b, 24, c.lat_h, c.lat_w)
        w_main = w_rx[:, : c.main_values].reshape(b, 24, c.lat_h, c.lat_w)
        z_aux = y_rx[:, c.main_values : c.main_values + c.aux_values].reshape(b, c.aux_channels, c.lat_h, c.lat_w)
        w_aux = w_rx[:, c.main_values : c.main_values + c.aux_values].reshape(b, c.aux_channels, c.lat_h, c.lat_w)
        g_rx = y_rx[:, c.main_values + c.aux_values :]
        gw_rx = w_rx[:, c.main_values + c.aux_values :]

        pconf = prev_conf.to(dt) * has_state.to(dt)
        z0_clean, z1_clean, _, _ = c.rx_denoiser(
            z_main,
            w_main,
            z_aux,
            w_aux,
            g_rx,
            gw_rx,
            prev_z0,
            prev_z1,
            pconf,
            curr_conf,
            has_state.to(dt),
        )
        z0_raw = (z0_clean.float() * c.lat_std + c.lat_mean).to(dt)
        z1_raw = (z1_clean.float() * c.lat_std + c.lat_mean).to(dt)
        z_pair = torch.stack([z0_raw, z1_raw], dim=2)
        dec = c.h3.decode(z_pair)
        rec5 = (dec[:, :, -5:].float() * c.im_std + c.im_mean).clamp(0.0, 1.0).to(dt)
        rgb_base = rec5[:, :, 1:]
        rgb, _ = c.px_refiner(rgb_base, prev_rgb[:, :, -1], pconf, curr_conf, has_state.to(dt))

        x_anc = ((rgb[:, :, -1:].float() - c.im_mean) / c.im_std).to(dt)
        next_z0_raw = c.h3.encode(x_anc)[:, :24, 0]
        next_z0 = ((next_z0_raw.float() - c.lat_mean) / c.lat_std).to(dt)
        return rgb, next_z0, z1_clean, rgb[:, :, -1:], curr_conf


def export_quadrf_h3_onnx(
    checkpoint: Path,
    output_dir: Path,
    *,
    runtime_name: str | None = None,
    dtype: str = "fp16",
    device: str | torch.device = "cuda",
) -> Path:
    """Export a merged ``QuadRFH3Codec`` checkpoint to explicit-state ONNX graphs.

    Because the 2.42B ViT3D decoder exceeds the 2 GiB protobuf limit, decoder weights are
    consolidated into a single external data file (``<stem>.decoder.onnx.data``).
    """
    from .quadrf_h3_jscc import QuadRFH3Codec, install_compilable_h3_sdpa

    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch_dtype = torch.float16 if dtype == "fp16" else torch.float32

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") == "aetv-quadrf-h3-inference-v1":
        if payload.get("decoder_quantization", "none") != "none":
            raise ValueError("Export ONNX from an unquantized BF16/FP32 checkpoint before FP8/INT8 quantization")
        model = QuadRFH3Codec.load_inference_checkpoint(checkpoint, device=dev)
    else:
        cfg = dict(payload.get("model_config") or {})
        model = QuadRFH3Codec(
            enc_lora_rank=int(cfg.get("enc_lora_rank", 32)),
            dec_lora_rank=int(cfg.get("dec_lora_rank", 16)),
            tx_dim=int(cfg.get("tx_dim", 256)),
            tx_depth=int(cfg.get("tx_depth", 4)),
            rx_dim=int(cfg.get("rx_dim", 384)),
            rx_depth=int(cfg.get("rx_depth", 8)),
            refiner_channels=int(cfg.get("refiner_channels", 48)),
            rope_ref=tuple(cfg.get("rope_ref", (9, 24, 24))),
            height=int(cfg.get("height", 288)),
            width=int(cfg.get("width", 512)),
            aux_channels=int(cfg.get("aux_channels", 9)),
            global_values=int(cfg.get("global_values", 48)),
            spatial_power_alloc=bool(cfg.get("spatial_power_alloc", True)),
            waveform_mode=str(cfg.get("waveform_mode", "dfts_ofdm")),
        ).to_device_preserving_bf16_base(dev)
        state = payload.get("model_state_dict") or payload.get("model")
        if state is None:
            raise KeyError(f"{checkpoint} has no model_state_dict")
        if bool(payload.get("adapter_only", True)):
            model.load_adapter_state_dict(state)
        else:
            model.load_state_dict(state, strict=True)
        model.eval()
        model.merge_lora_for_inference()

    c = model.codec
    install_compilable_h3_sdpa()
    _replace_rms_norm_for_onnx(c.h3.decoder)
    _optimize_3d_modules_for_onnx(c.h3.encoder)
    _optimize_3d_modules_for_onnx(c.h3.quant_conv)
    _optimize_3d_modules_for_onnx(c.h3.post_quant_conv)
    _optimize_3d_modules_for_onnx(c.px_refiner)

    import video_vae.vae_vit as vv

    rope_ref = c.rope_ref

    def _onnx_tl_token_ids(patch_dims, device, dtype, id_type="length_normalized", flatten=True):
        coords_list = []
        for d, r in zip(patch_dims, rope_ref):
            coords = (torch.arange(0.5, d, dtype=torch.float32, device=device) / float(r)) * 2.0 - 1.0
            coords_list.append(coords)
        coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
        if flatten:
            coords = coords.flatten(0, len(patch_dims) - 1)
        return coords.unsqueeze(0).to(dtype)

    vv.create_token_ids = _onnx_tl_token_ids
    prev_fp32_norm = os.environ.get("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM")
    os.environ["MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM"] = "0"

    c.to(dtype=torch_dtype)
    c.im_mean.data = c.im_mean.data.float()
    c.im_std.data = c.im_std.data.float()
    c.lat_mean.data = c.lat_mean.data.float()
    c.lat_std.data = c.lat_std.data.float()

    stem = runtime_name or checkpoint.stem
    encoder_path = output_dir / f"{stem}.encoder.onnx"
    decoder_path = output_dir / f"{stem}.decoder.onnx"
    decoder_data_name = f"{stem}.decoder.onnx.data"
    decoder_data_path = output_dir / decoder_data_name
    metadata_path = output_dir / f"{stem}.runtime.json"

    try:
        with torch.inference_mode():
            v_in = torch.zeros(1, 3, model.gop_frames, model.height, model.width, device=dev, dtype=torch_dtype)
            pf_in = torch.zeros(1, 3, 1, model.height, model.width, device=dev, dtype=torch_dtype)
            hs_in = torch.ones(1, 1, device=dev, dtype=torch_dtype)
            torch.onnx.export(
                _QuadRFH3EncoderExport(c).eval(),
                (v_in, pf_in, hs_in),
                str(encoder_path),
                input_names=["frames", "prev_frame", "has_state"],
                output_names=["latents", "next_prev_frame"],
                opset_version=18,
                dynamo=False,
            )

            # Export decoder into a sibling staging dir, then consolidate external tensors into one .onnx.data file.
            y_in = torch.zeros(1, model.latents_per_gop, device=dev, dtype=torch_dtype)
            w_in = torch.ones(1, model.latents_per_gop, device=dev, dtype=torch_dtype)
            pz0 = torch.zeros(1, 24, c.lat_h, c.lat_w, device=dev, dtype=torch_dtype)
            pz1 = torch.zeros(1, 24, c.lat_h, c.lat_w, device=dev, dtype=torch_dtype)
            prgb = torch.zeros(1, 3, 1, model.height, model.width, device=dev, dtype=torch_dtype)
            pconf = torch.ones(1, 1, device=dev, dtype=torch_dtype)
            staging_dir = Path(tempfile.mkdtemp(prefix=f".{stem}_dec_stage_", dir=output_dir))
            try:
                staged_dec = staging_dir / decoder_path.name
                torch.onnx.export(
                    _QuadRFH3DecoderExport(c).eval(),
                    (y_in, w_in, pz0, pz1, prgb, pconf, hs_in),
                    str(staged_dec),
                    input_names=["latents", "weights", "prev_z0", "prev_z1", "prev_rgb", "prev_conf", "has_state"],
                    output_names=["frames", "next_z0", "next_z1", "next_rgb", "next_conf"],
                    opset_version=18,
                    dynamo=False,
                )
                if decoder_data_path.exists():
                    decoder_data_path.unlink()
                dec_proto = onnx.load(str(staged_dec), load_external_data=True)
                onnx.save_model(
                    dec_proto,
                    str(decoder_path),
                    save_as_external_data=True,
                    all_tensors_to_one_file=True,
                    location=decoder_data_name,
                    size_threshold=1024,
                )
            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)
    finally:
        if prev_fp32_norm is None:
            os.environ.pop("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", None)
        else:
            os.environ["MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM"] = prev_fp32_norm

    onnx.checker.check_model(str(encoder_path))
    onnx.checker.check_model(str(decoder_path))

    metadata_path.write_text(
        json.dumps(
            {
                "format": "aetv-onnx-v2-recurrent",
                "mode": "Q250",
                "dtype": dtype,
                "step": payload.get("step"),
                "source_checkpoint": checkpoint.name,
                "source_sha256": _sha256(checkpoint),
                "architecture": model.architecture,
                "encoder": encoder_path.name,
                "decoder": decoder_path.name,
                "decoder_data": decoder_data_name,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    release_files = [metadata_path, encoder_path, decoder_path]
    if decoder_data_path.is_file():
        release_files.append(decoder_data_path)
    release_path = output_dir / f"{stem}.release.json"
    release_path.write_text(
        json.dumps(
            {path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)} for path in release_files},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return metadata_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_checkpoint(
    checkpoint: Path,
    output_dir: Path,
    *,
    runtime_name: str | None = None,
) -> Path:
    """Capture encoder/decoder ONNX graphs from a native training checkpoint."""
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("architecture") == "quadrf-h3-250k-16fps-jscc":
        return export_quadrf_h3_onnx(checkpoint, output_dir, runtime_name=runtime_name)
    args = payload.get("args", {}) or {}
    mode_name = payload.get("mode") or args.get("mode")
    if mode_name not in AETV_MODES:
        raise ValueError(f"{checkpoint} has unknown mode {mode_name!r}")
    mode = AETV_MODES[mode_name]
    ac16 = payload.get("architecture") == "ac16-asymmetric-context-v4"
    if ac16:
        from .ac16 import AsymmetricContextCodecV4
        model = AsymmetricContextCodecV4(**payload["model_config"])
    else:
        model = AETVAutoencoder(
            mode=mode,
            width=int(args.get("model_width", 128)),
            latent_channels=int(args.get("latent_channels", 3)),
            compact=bool(args.get("compact", False)),
            causal=mode.causal,
        )
    state = payload.get("model_state_dict") or payload.get("model")
    if state is None:
        raise KeyError(f"{checkpoint} has no model_state_dict")
    model.load_state_dict(state, strict=True)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = runtime_name or checkpoint.stem
    encoder_path = output_dir / f"{stem}.encoder.onnx"
    decoder_path = output_dir / f"{stem}.decoder.onnx"
    metadata_path = output_dir / f"{stem}.runtime.json"
    frames = torch.zeros(1, 3, mode.gop_frames, mode.height, mode.width)
    latents = torch.zeros(1, mode.latents_per_gop)
    weights = torch.ones_like(latents)

    with torch.inference_mode():
        torch.onnx.export(
            _AC16Encoder(model) if ac16 else model.encoder,
            (frames,),
            encoder_path,
            input_names=["frames"],
            output_names=["latents"],
            opset_version=18,
            dynamo=False,
        )
        torch.onnx.export(
            _AC16Decoder(model) if ac16 else _DecoderForExport(model.decoder, (mode.gop_frames, mode.height, mode.width)),
            (latents, weights),
            decoder_path,
            input_names=["latents", "weights"],
            output_names=["frames"],
            opset_version=18,
            dynamo=False,
        )

    onnx.checker.check_model(str(encoder_path))
    onnx.checker.check_model(str(decoder_path))
    metadata_path.write_text(
        json.dumps(
            {
                "format": "aetv-onnx-v1",
                "mode": mode_name,
                "step": payload.get("step"),
                "source_checkpoint": checkpoint.name,
                "source_sha256": _sha256(checkpoint),
                "architecture": payload.get("architecture", "aetv-autoencoder"),
                "encoder": encoder_path.name,
                "decoder": decoder_path.name,
                "model_width": int(args.get("model_width", 128)),
                "latent_channels": int(args.get("latent_channels", 3)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    release_path = output_dir / f"{stem}.release.json"
    release_path.write_text(
        json.dumps(
            {
                path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                for path in (metadata_path, encoder_path, decoder_path)
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return metadata_path


def publish_runtime_bundles(
    manifests: list[Path],
    *,
    repo_id: str,
    revision: str = "main",
    create_pr: bool = False,
) -> str:
    """Upload runtime bundles to Hugging Face in one atomic Hub commit."""
    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise RuntimeError("install huggingface-hub to publish runtime models") from exc

    operations = []
    for manifest in manifests:
        manifest = Path(manifest)
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        paths = [
            manifest,
            manifest.with_name(metadata["encoder"]),
            manifest.with_name(metadata["decoder"]),
            manifest.with_name(manifest.name.replace(".runtime.json", ".release.json")),
        ]
        if decoder_data := metadata.get("decoder_data"):
            data_path = manifest.with_name(decoder_data)
            if data_path.is_file():
                paths.append(data_path)
        operations.extend(
            CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
            for path in paths
        )
    result = HfApi().create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        operations=operations,
        commit_message="Publish AETV ONNX runtime models",
        create_pr=create_pr,
    )
    return result.pr_url or result.commit_url
