"""H3-QuadRF-250k (`quadrf-h3-250k-16fps-jscc`): 5.8 GHz Narrowband Beamformed Video JSCC.

Combines MiniMax `H3-VisualVAE` (`f16t4d24`, native `512x288 @ 16 fps`, ZERO vertical padding,
`18x32 = 576` tokens, `rope_ref=(9, 24, 24)`) + spatial-power-allocated Cross-GOP JSCC +
low-PAPR DFT-s-OFDM IQ modem with 4x time-frequency MRC spreading (`19,056` JSCC floats / 250 ms GOP).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quadrf_phy import (
    BAND_Q250,
    QUADRF_LATENTS_PER_GOP,
    demodulate_quadrf_gop,
    modulate_quadrf_gop,
)
from .v9_h3 import (
    DEFAULT_H3_VAE_DIR,
    AETVH3Codec,
    H3RxState,
    H3TxState,
    LoRALinear,
    LoRASpatialConv3d,
)

QUADRF_H3_ARCHITECTURE = "quadrf-h3-250k-16fps-jscc"
DEFAULT_H3_WARMSTART = Path("/pool0/aetv_h3_runs/v11-h3-6k-8fps-overnight/stage1/best.pt")

QUADRF_H3_HEIGHT = 288
QUADRF_H3_WIDTH = 512
QUADRF_H3_FPS = 16.0
QUADRF_H3_GOP_FRAMES = 4
QUADRF_H3_AUX_C = 9
QUADRF_H3_GLOBAL = 48
QUADRF_H3_ROPE_REF = (9, 24, 24)

_VALID_QUANT_MODES = ("auto", "fp8", "fp8_rowwise", "int8", "none")


def supports_fp8_scaled_mm(device: torch.device | str) -> bool:
    """Return True when ``device`` supports native FP8 E4M3 ``torch._scaled_mm`` (Ada/Hopper/Blackwell, sm >= 8.9)."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (major, minor) >= (8, 9) and hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn")


class FP8Linear(nn.Module):
    """Dynamic FP8 E4M3 linear layer backed by ``torch._scaled_mm`` (2x smaller weights, native sm >= 8.9 Tensor Cores)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        rowwise: bool = False,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rowwise = bool(rowwise)
        self.register_buffer("weight_fp8", torch.empty((self.out_features, self.in_features), dtype=torch.float8_e4m3fn))
        scale_shape = (1, self.out_features) if self.rowwise else (1,)
        self.register_buffer("weight_scale", torch.ones(scale_shape, dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros(self.out_features, dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, rowwise: bool = False) -> "FP8Linear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            rowwise=rowwise,
        ).to(linear.weight.device)
        w = linear.weight.detach().float()
        if rowwise:
            w_scale = (w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0).to(torch.float32)
            w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            mod.weight_fp8.copy_(w_fp8.contiguous())
            mod.weight_scale.copy_(w_scale.t().contiguous())
        else:
            w_scale = (w.abs().amax().clamp_min(1e-12) / 448.0).to(torch.float32).reshape(1)
            w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            mod.weight_fp8.copy_(w_fp8.contiguous())
            mod.weight_scale.copy_(w_scale)
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.bfloat16).contiguous())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        if self.rowwise:
            x_scale = (x2d.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0).to(torch.float32)
        else:
            x_scale = (x2d.abs().amax().clamp_min(1e-12) / 448.0).to(torch.float32).reshape(1)
        x_fp8 = (x2d / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_fp8.t(),
            scale_a=x_scale,
            scale_b=self.weight_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.reshape(*orig_shape, self.out_features)


class Int8WeightOnlyLinear(nn.Module):
    """Per-channel symmetric INT8 weight-only linear layer (2x VRAM reduction on all CUDA GPUs)."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight_int8", torch.empty((self.out_features, self.in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((self.out_features, 1), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.zeros(self.out_features, dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "Int8WeightOnlyLinear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
        ).to(linear.weight.device)
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        w_int8 = (w / scale).round().clamp(-127, 127).to(torch.int8)
        mod.weight_int8.copy_(w_int8.contiguous())
        mod.weight_scale.copy_(scale.to(torch.bfloat16).contiguous())
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.bfloat16).contiguous())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.weight_scale.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


def install_compilable_h3_sdpa() -> None:
    """Replace ``video_vae.attention.flash_attn`` with a ``torch.compile``-compatible SDPA wrapper.

    The bundled ``video_vae/flash.py`` decorates ``flash_attn`` with ``@torch.compiler.disable``,
    causing 36 graph breaks per decode. For unmasked attention (``causal_decoder=False``), calling
    ``F.scaled_dot_product_attention`` directly enables full-graph compilation and CUDA graphs.
    """
    import video_vae.attention as va
    import video_vae.flash as vf

    orig_flash_attn = vf.flash_attn

    def _compilable_flash_attn(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        causal: bool = False,
        mask_mod=None,
        block_sparse=None,
        aux_tensors=None,
    ) -> torch.Tensor:
        if mask_mod is not None or block_sparse is not None:
            return orig_flash_attn(
                query,
                key,
                value,
                causal=causal,
                mask_mod=mask_mod,
                block_sparse=block_sparse,
                aux_tensors=aux_tensors,
            )
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=0.0,
            is_causal=causal,
        )
        return out.transpose(1, 2)

    va.flash_attn = _compilable_flash_attn


class QuadRFH3Codec(nn.Module):
    """5.8 GHz QuadRF narrowband (192 kHz OBW99) neural JSCC video codec at 512x288 @ 16 fps."""

    architecture = QUADRF_H3_ARCHITECTURE

    def __init__(
        self,
        *,
        enc_lora_rank: int = 32,
        dec_lora_rank: int = 16,
        tx_dim: int = 256,
        tx_depth: int = 4,
        rx_dim: int = 384,
        rx_depth: int = 8,
        refiner_channels: int = 48,
        rope_ref: tuple[int, int, int] = QUADRF_H3_ROPE_REF,
        vae_dir: str | Path = DEFAULT_H3_VAE_DIR,
        height: int = QUADRF_H3_HEIGHT,
        width: int = QUADRF_H3_WIDTH,
        aux_channels: int = QUADRF_H3_AUX_C,
        global_values: int = QUADRF_H3_GLOBAL,
        spatial_power_alloc: bool = True,
        waveform_mode: str = "dfts_ofdm",
        load_base_weights: bool = True,
    ):
        super().__init__()
        self.waveform_mode = str(waveform_mode)
        self.codec = AETVH3Codec(
            enc_lora_rank=enc_lora_rank,
            dec_lora_rank=dec_lora_rank,
            tx_dim=tx_dim,
            tx_depth=tx_depth,
            rx_dim=rx_dim,
            rx_depth=rx_depth,
            refiner_channels=refiner_channels,
            rope_ref=rope_ref,
            vae_dir=vae_dir,
            height=height,
            width=width,
            aux_channels=aux_channels,
            global_values=global_values,
            spatial_power_alloc=spatial_power_alloc,
            load_base_weights=load_base_weights,
        )
        if self.codec.latents_per_gop != QUADRF_LATENTS_PER_GOP:
            raise ValueError(
                f"Expected latents_per_gop={QUADRF_LATENTS_PER_GOP}, got {self.codec.latents_per_gop}"
            )
        self.height = self.codec.height
        self.width = self.codec.width
        self.latents_per_gop = self.codec.latents_per_gop
        self.gop_frames = QUADRF_H3_GOP_FRAMES
        self.fps = QUADRF_H3_FPS
        self.band = BAND_Q250.name
        self.config: dict[str, Any] = {
            **self.codec.config,
            "architecture": self.architecture,
            "band": self.band,
            "fps": self.fps,
            "waveform_mode": self.waveform_mode,
        }
        self._lora_merged: bool = False
        self._decoder_quantization: str = "none"
        self._compiled_for_inference: bool = False

    def to_device_preserving_bf16_base(self, device: torch.device | str) -> "QuadRFH3Codec":
        self.codec.to_device_preserving_bf16_base(device)
        return self

    @torch.no_grad()
    def merge_lora_for_inference(self) -> None:
        """Fold the loaded VAE adapters into their base weights for BF16 inference (idempotent)."""
        if self.training:
            raise RuntimeError("Switch the QuadRF codec to eval mode before merging LoRA")
        if self._lora_merged:
            return

        for parent in list(self.codec.h3.modules()):
            for name, adapter in list(parent.named_children()):
                if not isinstance(adapter, (LoRALinear, LoRASpatialConv3d)):
                    continue
                base = adapter.base
                # Compose the low-rank kernels in float32 after matching the
                # parameter casts used by the BF16 inference path.
                down = adapter.lora_down.weight.flatten(1).to(torch.bfloat16).float()
                up = adapter.lora_up.weight.flatten(1).to(torch.bfloat16).float()
                with torch.autocast(device_type=base.weight.device.type, enabled=False):
                    delta = (up @ down).reshape_as(base.weight)
                    base.weight.copy_(base.weight.float() + adapter.scale * delta)
                setattr(parent, name, base)
        self._lora_merged = True

    @torch.no_grad()
    def quantize_decoder_for_inference(self, mode: str = "auto") -> str:
        """Quantize the 36-layer 2.42B ViT3D decoder Linear layers in-place.

        Modes:
          - ``"auto"``: ``"fp8"`` on CUDA sm >= 8.9 (RTX 40xx/50xx/H100), ``"int8"`` on older CUDA, ``"none"`` on CPU.
          - ``"fp8"``: per-tensor dynamic FP8 E4M3 via ``torch._scaled_mm`` (~2.0x faster decode, 2x smaller VRAM, ~-0.10 dB).
          - ``"fp8_rowwise"``: per-channel/per-token FP8 E4M3 via ``torch._scaled_mm`` (~1.8x faster decode, 2x smaller VRAM, ~-0.09 dB).
          - ``"int8"``: per-channel symmetric INT8 weight-only (2x smaller VRAM on all CUDA GPUs, ~-0.02 dB).
          - ``"none"``: keep BF16 weights.
        """
        if self.training:
            raise RuntimeError("Switch the QuadRF codec to eval mode before quantizing the decoder")
        if mode not in _VALID_QUANT_MODES:
            raise ValueError(f"Unknown quantization mode {mode!r}; expected one of {_VALID_QUANT_MODES}")
        if not self._lora_merged:
            self.merge_lora_for_inference()

        device = next(self.codec.h3.decoder.parameters()).device
        resolved = mode
        if resolved == "auto":
            if supports_fp8_scaled_mm(device):
                resolved = "fp8"
            elif device.type == "cuda":
                resolved = "int8"
            else:
                resolved = "none"

        if resolved in ("fp8", "fp8_rowwise") and not supports_fp8_scaled_mm(device):
            raise RuntimeError(
                f"Quantization mode {resolved!r} requires a CUDA GPU with compute capability >= 8.9 (got {device})"
            )

        if resolved == "none" or resolved == self._decoder_quantization:
            return self._decoder_quantization

        if self._decoder_quantization != "none":
            raise RuntimeError(
                f"Decoder is already quantized ({self._decoder_quantization!r}); reload before re-quantizing"
            )

        for block in self.codec.h3.decoder.transformer_blocks:
            for parent, attr in (
                (block.attn, "to_qkv"),
                (block.attn, "to_out"),
                (block.ff, "w1"),
                (block.ff, "w2"),
            ):
                child = getattr(parent, attr)
                if not isinstance(child, nn.Linear):
                    continue
                if resolved == "fp8":
                    qmod = FP8Linear.from_linear(child, rowwise=False)
                elif resolved == "fp8_rowwise":
                    qmod = FP8Linear.from_linear(child, rowwise=True)
                elif resolved == "int8":
                    qmod = Int8WeightOnlyLinear.from_linear(child)
                else:
                    continue
                setattr(parent, attr, qmod)

        self._decoder_quantization = resolved
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return resolved

    def compile_decoder_for_inference(self, *, compile_mode: str = "default") -> None:
        """Compile the decoder, refiner, denoiser, and encoder using graph-break-free SDPA."""
        if self.training:
            raise RuntimeError("Switch the QuadRF codec to eval mode before compiling the decoder")
        if self._compiled_for_inference:
            return

        install_compilable_h3_sdpa()
        self.codec.h3.decode = torch.compile(self.codec.h3.decode, mode=compile_mode, dynamic=False)
        self.codec.h3.encode = torch.compile(self.codec.h3.encode, mode=compile_mode, dynamic=False)
        self.codec.px_refiner.forward = torch.compile(
            self.codec.px_refiner.forward, mode=compile_mode, dynamic=False
        )
        self.codec.rx_denoiser.forward = torch.compile(
            self.codec.rx_denoiser.forward, mode=compile_mode, dynamic=False
        )
        self.codec.tx_proj.forward = torch.compile(
            self.codec.tx_proj.forward, mode=compile_mode, dynamic=False
        )
        self._compiled_for_inference = True

    @torch.inference_mode()
    def warmup_inference(self, *, streams: list[Any] | None = None) -> None:
        """Pre-warm cold-start and steady-state encode/decode graphs (optionally on target CUDA streams)."""
        device = next(self.codec.rx_denoiser.parameters()).device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        video = torch.zeros(1, 3, self.gop_frames, self.height, self.width, device=device, dtype=torch.float32)

        def _run_once():
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                y0, tx_s = self.encode_gop(video, tx_state=None)
                y1, _ = self.encode_gop(video, tx_state=tx_s)
                w = torch.ones_like(y1, dtype=dtype)
                _, rx_s, _, _ = self.decode_gop(y0.to(dtype), w, rx_state=None)
                self.decode_gop(y1.to(dtype), w, rx_state=rx_s)

        if streams and device.type == "cuda":
            for s in streams:
                with torch.cuda.stream(s):
                    _run_once()
                s.synchronize()
        else:
            _run_once()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    def optimize_for_inference(
        self,
        *,
        quantize: str = "auto",
        compile_model: bool = True,
        compile_mode: str = "default",
        warmup: bool = True,
        warmup_streams: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare the codec for low-latency production full-duplex inference.

        Folds LoRA adapters, casts 3D CNN encoder boundary layers and ``px_refiner`` to BF16
        (preserving contiguous NCDHW layout), quantizes the 2.42B ViT3D decoder (FP8 on sm >= 8.9,
        INT8 on older CUDA), removes ``flash_attn`` compiler graph breaks, compiles hot subgraphs,
        and pre-warms cold-start + steady-state shapes.
        """
        self.eval()
        self.merge_lora_for_inference()
        device = next(self.codec.rx_denoiser.parameters()).device

        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # Cast 3D CNN encoder boundary layers & pixel refiner to BF16 (keep contiguous NCDHW)
            self.codec.h3.encoder.to(dtype=torch.bfloat16)
            self.codec.h3.quant_conv.to(dtype=torch.bfloat16)
            self.codec.px_refiner.to(dtype=torch.bfloat16)

        resolved_quant = self.quantize_decoder_for_inference(quantize)
        if compile_model and device.type == "cuda":
            self.compile_decoder_for_inference(compile_mode=compile_mode)
        if warmup:
            self.warmup_inference(streams=warmup_streams)

        info: dict[str, Any] = {
            "quantization": resolved_quant,
            "compiled": self._compiled_for_inference,
            "compile_mode": compile_mode if self._compiled_for_inference else None,
            "device": str(device),
        }
        if device.type == "cuda":
            info["allocated_gb"] = round(torch.cuda.memory_allocated(device) / 1e9, 3)
        return info

    def save_inference_checkpoint(self, path: str | Path) -> Path:
        """Save a self-contained merged (+ optionally quantized) inference checkpoint.

        Eliminates the 20s startup merge overhead and shrinks the FP8 bundle from ~5.3 GB to ~2.8 GB.
        """
        if self.training:
            raise RuntimeError("Switch the QuadRF codec to eval mode before saving an inference checkpoint")
        if self._compiled_for_inference:
            raise RuntimeError("Save the inference checkpoint before calling torch.compile")
        if not self._lora_merged:
            self.merge_lora_for_inference()

        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        payload = {
            "format": "aetv-quadrf-h3-inference-v1",
            "architecture": self.architecture,
            "model_config": dict(self.config),
            "merged_lora": True,
            "decoder_quantization": self._decoder_quantization,
            "state_dict": sd,
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_inference_checkpoint(
        cls,
        path: str | Path,
        device: torch.device | str = "cuda",
        *,
        vae_dir: str | Path = DEFAULT_H3_VAE_DIR,
        compile_model: bool = False,
        compile_mode: str = "default",
        warmup: bool = False,
        warmup_streams: list[Any] | None = None,
    ) -> "QuadRFH3Codec":
        """Load a self-contained merged/quantized inference checkpoint saved by ``save_inference_checkpoint``."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != "aetv-quadrf-h3-inference-v1":
            raise ValueError(f"Unsupported QuadRF inference checkpoint format: {payload.get('format')!r}")

        cfg = dict(payload["model_config"])
        model = cls(
            enc_lora_rank=0,
            dec_lora_rank=0,
            tx_dim=int(cfg.get("tx_dim", 256)),
            tx_depth=int(cfg.get("tx_depth", 4)),
            rx_dim=int(cfg.get("rx_dim", 384)),
            rx_depth=int(cfg.get("rx_depth", 8)),
            refiner_channels=int(cfg.get("refiner_channels", 48)),
            rope_ref=tuple(cfg.get("rope_ref", QUADRF_H3_ROPE_REF)),
            vae_dir=vae_dir,
            height=int(cfg.get("height", QUADRF_H3_HEIGHT)),
            width=int(cfg.get("width", QUADRF_H3_WIDTH)),
            aux_channels=int(cfg.get("aux_channels", QUADRF_H3_AUX_C)),
            global_values=int(cfg.get("global_values", QUADRF_H3_GLOBAL)),
            spatial_power_alloc=bool(cfg.get("spatial_power_alloc", True)),
            waveform_mode=str(cfg.get("waveform_mode", "dfts_ofdm")),
            load_base_weights=False,
        )
        model.eval()
        model._lora_merged = True

        quant = str(payload.get("decoder_quantization", "none"))
        if quant in ("fp8", "fp8_rowwise", "int8"):
            rowwise = quant == "fp8_rowwise"
            for block in model.codec.h3.decoder.transformer_blocks:
                for parent, attr in (
                    (block.attn, "to_qkv"),
                    (block.attn, "to_out"),
                    (block.ff, "w1"),
                    (block.ff, "w2"),
                ):
                    child = getattr(parent, attr)
                    if isinstance(child, nn.Linear):
                        if quant in ("fp8", "fp8_rowwise"):
                            qmod = FP8Linear(
                                child.in_features,
                                child.out_features,
                                bias=child.bias is not None,
                                rowwise=rowwise,
                            )
                        else:
                            qmod = Int8WeightOnlyLinear(
                                child.in_features,
                                child.out_features,
                                bias=child.bias is not None,
                            )
                        setattr(parent, attr, qmod)
            model._decoder_quantization = quant

        model.load_state_dict(payload["state_dict"], strict=True)
        dev = torch.device(device)
        model.to(device=dev)
        if dev.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            model.codec.h3.encoder.to(dtype=torch.bfloat16)
            model.codec.h3.quant_conv.to(dtype=torch.bfloat16)
            model.codec.px_refiner.to(dtype=torch.bfloat16)
            if compile_model:
                model.compile_decoder_for_inference(compile_mode=compile_mode)
            if warmup:
                model.warmup_inference(streams=warmup_streams)
        return model

    def adapter_state_dict(self, *, bf16: bool = True) -> dict[str, torch.Tensor]:
        return self.codec.adapter_state_dict(bf16=bf16)

    def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.codec.load_adapter_state_dict(state)

    def warmstart_from_h3_hf(self, ckpt_path: str | Path = DEFAULT_H3_WARMSTART) -> tuple[int, int]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_cfg = ck.get("model_config", {})
        src_h = int(src_cfg.get("height", 128))
        src_w = int(src_cfg.get("width", 224))
        sh = ((src_h + 15) // 16)
        sw = src_w // 16
        return self.codec.load_warmstart_state_dict(ck["model_state_dict"], src_lat_hw=(sh, sw))

    def encode_gop(
        self,
        video: torch.Tensor,
        tx_state: H3TxState | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        return_latents: bool = False,
    ):
        return self.codec.encode_gop(
            video, tx_state=tx_state, state_mask=state_mask, return_latents=return_latents
        )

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
        return self.codec.decode_gop(
            y_rx,
            w_rx,
            rx_state=rx_state,
            state_mask=state_mask,
            detach_state=detach_state,
            return_latents=return_latents,
        )

    def encode_iq(
        self,
        video: torch.Tensor,
        tx_state: H3TxState | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        waveform_mode: str | None = None,
    ) -> tuple[torch.Tensor, H3TxState]:
        y_lat, next_tx = self.encode_gop(video, tx_state=tx_state, state_mask=state_mask)
        iq = modulate_quadrf_gop(y_lat, waveform_mode=(waveform_mode or self.waveform_mode))
        return iq, next_tx

    def decode_iq(
        self,
        iq_rx: torch.Tensor,
        rx_state: H3RxState | None = None,
        state_mask: torch.Tensor | None = None,
        *,
        waveform_mode: str | None = None,
        detach_state: bool = True,
        coarse_cfo: bool = True,
    ) -> tuple[torch.Tensor, H3RxState, dict[str, float]]:
        y_mrc, w_mrc, diag = demodulate_quadrf_gop(
            iq_rx, waveform_mode=(waveform_mode or self.waveform_mode), coarse_cfo=coarse_cfo
        )
        rgb, next_rx, _, _ = self.decode_gop(
            y_mrc.to(dtype=next(self.codec.rx_denoiser.parameters()).dtype),
            w_mrc.to(dtype=next(self.codec.rx_denoiser.parameters()).dtype),
            rx_state=rx_state,
            state_mask=state_mask,
            detach_state=detach_state,
        )
        return rgb, next_rx, diag
