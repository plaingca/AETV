"""4,800-baud BBFM PCM transport and H3-VisualVAE codec for 192x108 @ 4 fps video."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy import linalg, signal

from . import bbfm
from .bbfm_pilot_mmse import PilotMMSE
from .ffmpeg import ffmpeg_executable

VIDEO_WIDTH = 192
VIDEO_HEIGHT = 108
VIDEO_FPS = 4.0
VIDEO_GOP_FRAMES = 4
VIDEO_GOP_BLOCKS = 5
VIDEO_BLOCK_COORDS = bbfm.LATENT_FRAMES * bbfm.LATENT_DIM  # 640 floats / 200 ms block
VIDEO_MAIN_VALUES = 24 * 7 * 12  # 2,016 (H3 main slot z1)
VIDEO_AUX_VALUES = 9 * 7 * 12    # 756 (H3 aux parity slot)
VIDEO_SPATIAL_VALUES = VIDEO_MAIN_VALUES + VIDEO_AUX_VALUES  # 2,772
VIDEO_GLOBAL_VALUES = 44
VIDEO_LATENTS = VIDEO_SPATIAL_VALUES + VIDEO_GLOBAL_VALUES  # 2,816 exact

VIDEO_TAG_SLOTS = 8
VIDEO_GLOBAL_SLOTS = VIDEO_GLOBAL_VALUES
VIDEO_SPATIAL_SLOTS_PER_BLOCK = VIDEO_BLOCK_COORDS - VIDEO_TAG_SLOTS - VIDEO_GLOBAL_SLOTS  # 588
VIDEO_REPEAT_COUNT = VIDEO_GOP_BLOCKS * VIDEO_SPATIAL_SLOTS_PER_BLOCK - VIDEO_SPATIAL_VALUES  # 168
VIDEO_GOP_SAMPLES = VIDEO_GOP_BLOCKS * bbfm.BLOCK_SAMPLES  # 8,000 samples (1.000 s @ 8 kHz)

VIDEO_BLOCK_TAGS = 1.25 * linalg.hadamard(8, dtype=float)[1 : 1 + VIDEO_GOP_BLOCKS]
_TAG_NORM = float(np.linalg.norm(VIDEO_BLOCK_TAGS[0]))

DEFAULT_VIDEO_ONNX_CANDIDATES = (
    Path("/pool0/aetv_h3_runs/bbfm-h3-v2-tflow-onnx"),
    Path("/pool0/aetv_h3_runs/bbfm-h3-onnx"),
)
DEFAULT_VIDEO_CHECKPOINT_CANDIDATES = (
    Path("/pool0/aetv_h3_runs/bbfm-h3-video-4fps/best.pt"),
    Path("/pool0/aetv_h3_runs/v9-h3-4fps/best.pt"),
)
DEFAULT_VIDEO_VAE_CANDIDATES = (
    Path("/pool0/aetv_h3_vae/FL2VA/video_vae"),
)


def _build_slot_layout() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic (5, 588) slot assignment with disjoint 2x repeats for latents 0..167."""
    rng = np.random.default_rng(20261208)
    # Blocks 0..4 hold [555, 555, 554, 554, 554] primary + [33, 33, 34, 34, 34] repeats = 588 each.
    # Repeat copy of latent i is placed in (primary_block[i] + 2) % 5, so primary counts for 0..167
    # are [34, 34, 34, 33, 33] across blocks 0..4.
    repeat_primary_blocks = rng.permutation(
        np.concatenate([np.full(c, b, dtype=np.int64) for b, c in enumerate((34, 34, 34, 33, 33))])
    )
    rest_primary_blocks = rng.permutation(
        np.concatenate([np.full(c, b, dtype=np.int64) for b, c in enumerate((521, 521, 520, 521, 521))])
    )
    primary_blocks = np.concatenate([repeat_primary_blocks, rest_primary_blocks])
    repeat_blocks = (repeat_primary_blocks + 2) % VIDEO_GOP_BLOCKS

    layout = np.empty((VIDEO_GOP_BLOCKS, VIDEO_SPATIAL_SLOTS_PER_BLOCK), dtype=np.int64)
    for b in range(VIDEO_GOP_BLOCKS):
        prim = np.flatnonzero(primary_blocks == b)
        rep = np.flatnonzero(repeat_blocks == b)
        combined = np.concatenate([prim, rep])
        assert combined.size == VIDEO_SPATIAL_SLOTS_PER_BLOCK
        layout[b] = rng.permutation(combined)
    return layout, primary_blocks, repeat_blocks


VIDEO_SLOT_LAYOUT, VIDEO_PRIMARY_BLOCKS, VIDEO_REPEAT_BLOCKS = _build_slot_layout()
VIDEO_SLOT_LAYOUT_FLAT = VIDEO_SLOT_LAYOUT.reshape(-1)


def pack_video_gop(y_lat: np.ndarray) -> np.ndarray:
    """Pack a 2,816-float H3 GOP vector into 5 x 640-float BBFM payload blocks."""
    vec = np.asarray(y_lat, dtype=np.float32).reshape(-1)
    if vec.size != VIDEO_LATENTS:
        raise ValueError(f"Expected {VIDEO_LATENTS} H3 latents, got {vec.size}")

    blocks = np.empty((VIDEO_GOP_BLOCKS, VIDEO_BLOCK_COORDS), dtype=np.float32)
    blocks[:, :VIDEO_TAG_SLOTS] = VIDEO_BLOCK_TAGS.astype(np.float32)
    blocks[:, VIDEO_TAG_SLOTS : VIDEO_TAG_SLOTS + VIDEO_GLOBAL_SLOTS] = vec[VIDEO_SPATIAL_VALUES:][None, :]
    blocks[:, VIDEO_TAG_SLOTS + VIDEO_GLOBAL_SLOTS :] = vec[VIDEO_SLOT_LAYOUT]
    return blocks


def detect_block_phase(
    block_coords: np.ndarray, expected: int | None = None
) -> tuple[int, float, float]:
    """Identify which 200 ms block (0..4) within a 1.0 s GOP a BBFM block carries."""
    coords = np.asarray(block_coords, dtype=np.float64).reshape(-1)
    tag = coords[:VIDEO_TAG_SLOTS]
    tag_norm = float(np.linalg.norm(tag))
    if not np.isfinite(tag_norm) or tag_norm < 1e-8:
        idx = 0 if expected is None else int(expected) % VIDEO_GOP_BLOCKS
        return idx, 0.0, float("inf")

    sims = (VIDEO_BLOCK_TAGS @ tag) / (_TAG_NORM * tag_norm)
    order = np.argsort(sims)[::-1]
    best = int(order[0])
    margin = float(sims[best] - sims[order[1]])
    if expected is not None:
        exp = int(expected) % VIDEO_GOP_BLOCKS
        if exp != best and margin < 0.15 and sims[exp] > 0.35:
            best = exp
    tag_mse = float(np.mean((tag - VIDEO_BLOCK_TAGS[best]) ** 2))
    return best, margin, tag_mse


def unpack_video_gop(
    blocks: np.ndarray,
    noises: np.ndarray,
    present: np.ndarray,
    *,
    compand: float = bbfm.VIDEO_PROTECTION.compand,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """MRC-combine up to 5 received 200 ms BBFM blocks into (y_rx, w_rx) for H3 decode."""
    blk = np.asarray(blocks, dtype=np.float64).reshape(VIDEO_GOP_BLOCKS, VIDEO_BLOCK_COORDS)
    nse = np.asarray(noises, dtype=np.float64).reshape(VIDEO_GOP_BLOCKS, VIDEO_BLOCK_COORDS)
    pres = np.asarray(present, dtype=bool).reshape(VIDEO_GOP_BLOCKS)

    y_rx = np.zeros(VIDEO_LATENTS, dtype=np.float64)
    w_rx = np.zeros(VIDEO_LATENTS, dtype=np.float64)

    if not np.any(pres):
        return y_rx.astype(np.float32), w_rx.astype(np.float32), {
            "blocks_present": 0,
            "mean_weight": 0.0,
            "tag_mse": float("inf"),
        }

    # Global anchor slots (5x diversity)
    y_g = blk[:, VIDEO_TAG_SLOTS : VIDEO_TAG_SLOTS + VIDEO_GLOBAL_SLOTS]
    n_g = nse[:, VIDEO_TAG_SLOTS : VIDEO_TAG_SLOTS + VIDEO_GLOBAL_SLOTS]
    valid_g = pres[:, None] & np.isfinite(n_g) & np.isfinite(y_g)
    jac_g = np.maximum(compand * (1.0 - np.tanh(compand * np.clip(y_g, -4.5, 4.5)) ** 2), 0.18)
    var_g = np.where(valid_g, np.maximum(n_g, 1e-6) / (jac_g ** 2), np.inf)
    prec_g = np.where(valid_g, 1.0 / np.maximum(var_g, 1e-4), 0.0)
    sum_prec_g = prec_g.sum(axis=0)
    y_rx[VIDEO_SPATIAL_VALUES:] = np.where(
        sum_prec_g > 0, (prec_g * np.where(valid_g, y_g, 0.0)).sum(axis=0) / np.maximum(sum_prec_g, 1e-12), 0.0
    )
    w_rx[VIDEO_SPATIAL_VALUES:] = np.clip(sum_prec_g / (1.0 + sum_prec_g), 0.0, 1.0)

    # Spatial slots (2,772 unique + 168 2x-diversity repeats)
    y_s = blk[:, VIDEO_TAG_SLOTS + VIDEO_GLOBAL_SLOTS :].reshape(-1)
    n_s = nse[:, VIDEO_TAG_SLOTS + VIDEO_GLOBAL_SLOTS :].reshape(-1)
    pres_s = np.repeat(pres, VIDEO_SPATIAL_SLOTS_PER_BLOCK)
    valid_s = pres_s & np.isfinite(n_s) & np.isfinite(y_s)
    jac_s = np.maximum(compand * (1.0 - np.tanh(compand * np.clip(y_s, -4.5, 4.5)) ** 2), 0.18)
    var_s = np.where(valid_s, np.maximum(n_s, 1e-6) / (jac_s ** 2), np.inf)
    prec_s = np.where(valid_s, 1.0 / np.maximum(var_s, 1e-4), 0.0)

    sum_prec_s = np.zeros(VIDEO_SPATIAL_VALUES, dtype=np.float64)
    sum_py_s = np.zeros(VIDEO_SPATIAL_VALUES, dtype=np.float64)
    np.add.at(sum_prec_s, VIDEO_SLOT_LAYOUT_FLAT, prec_s)
    np.add.at(sum_py_s, VIDEO_SLOT_LAYOUT_FLAT, prec_s * np.where(valid_s, y_s, 0.0))

    y_rx[:VIDEO_SPATIAL_VALUES] = np.where(
        sum_prec_s > 0, sum_py_s / np.maximum(sum_prec_s, 1e-12), 0.0
    )
    w_rx[:VIDEO_SPATIAL_VALUES] = np.clip(sum_prec_s / (1.0 + sum_prec_s), 0.0, 1.0)

    tag_mses = [
        float(np.mean((blk[b, :VIDEO_TAG_SLOTS] - VIDEO_BLOCK_TAGS[b]) ** 2))
        for b in range(VIDEO_GOP_BLOCKS)
        if pres[b]
    ]
    diag: dict[str, float | int] = {
        "blocks_present": int(np.sum(pres)),
        "mean_weight": float(np.mean(w_rx)),
        "tag_mse": float(np.mean(tag_mses)) if tag_mses else float("inf"),
    }
    return y_rx.astype(np.float32), w_rx.astype(np.float32), diag


class VideoGopAssembler:
    """Reassemble 200 ms BBFM LatentBlocks into 1.0 s GOPs using block phase tags."""

    def __init__(self, *, min_blocks: int = 2):
        if not 1 <= min_blocks <= VIDEO_GOP_BLOCKS:
            raise ValueError("min_blocks must be between 1 and 5")
        self.min_blocks = int(min_blocks)
        self.gops_emitted = 0
        self.last_diag: dict[str, float | int] | None = None
        self.reset()

    def reset(self) -> None:
        self._blocks = np.zeros((VIDEO_GOP_BLOCKS, VIDEO_BLOCK_COORDS), dtype=np.float32)
        self._noises = np.full((VIDEO_GOP_BLOCKS, VIDEO_BLOCK_COORDS), np.inf, dtype=np.float32)
        self._present = np.zeros(VIDEO_GOP_BLOCKS, dtype=bool)
        self._last_idx: int | None = None

    def _emit_if_ready(self) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]] | None:
        count = int(np.sum(self._present))
        if count < self.min_blocks:
            self.reset()
            return None
        y_rx, w_rx, diag = unpack_video_gop(self._blocks, self._noises, self._present)
        self.gops_emitted += 1
        self.last_diag = diag
        self.reset()
        return y_rx, w_rx, diag

    def push_block(
        self, block: bbfm.LatentBlock
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]] | None:
        coords = np.asarray(block.coordinates, dtype=np.float32).reshape(VIDEO_BLOCK_COORDS)
        noise = np.asarray(block.noise, dtype=np.float32).reshape(VIDEO_BLOCK_COORDS)
        expected = None if self._last_idx is None else (self._last_idx + 1) % VIDEO_GOP_BLOCKS
        idx, _, _ = detect_block_phase(coords, expected=expected)

        emitted = None
        if self._last_idx is not None and idx <= self._last_idx:
            emitted = self._emit_if_ready()

        self._blocks[idx] = coords
        self._noises[idx] = noise
        self._present[idx] = True
        self._last_idx = idx

        if idx == VIDEO_GOP_BLOCKS - 1:
            tail = self._emit_if_ready()
            if tail is not None:
                emitted = tail
        return emitted

    def finish(self) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]] | None:
        return self._emit_if_ready()


class VideoTransmitter:
    """Transmit H3 video GOP latents over 4,800-baud BBFM 8 kHz signed-byte PCM."""

    def __init__(self, drive: float = 0.90):
        self.tx = bbfm.Transmitter(drive=drive, protection=bbfm.VIDEO_PROTECTION)

    @property
    def samples(self) -> int:
        return self.tx.samples

    @property
    def clipped(self) -> int:
        return self.tx.clipped

    def gop(self, y_lat: np.ndarray) -> bytes:
        chunks = [self.tx.block(block) for block in pack_video_gop(y_lat)]
        return b"".join(chunks)

    def finish(self) -> bytes:
        return self.tx.finish()


class VideoReceiver:
    """Acquire and assemble 1.0 s H3 video GOPs from BBFM 8 kHz signed-byte PCM."""

    def __init__(
        self,
        *,
        mode: str = "edge",
        pilot_mmse: bool = False,
        deemphasis: bool | None = None,
        min_blocks: int = 2,
    ):
        self.mode = mode
        self.pilot_mmse = bool(pilot_mmse)
        self.deemphasis = self.pilot_mmse if deemphasis is None else bool(deemphasis)
        slope = bbfm.RATE / (2 * np.pi * 180)
        self._deemph_taps = [1 + slope, -slope]
        self._deemph_state = np.zeros(1)
        pilot_eq = PilotMMSE() if self.pilot_mmse else None
        if mode == "flat":
            self.receiver = bbfm.Receiver(protection=bbfm.VIDEO_PROTECTION)
        elif mode == "adaptive":
            self.receiver = bbfm.AdaptiveReceiver(
                protection=bbfm.VIDEO_PROTECTION, pilot_equalizer=pilot_eq
            )
        elif mode == "edge":
            self.receiver = bbfm.PassbandReceiver(
                protection=bbfm.VIDEO_PROTECTION, pilot_equalizer=pilot_eq
            )
        else:
            raise ValueError(f"Unknown BBFM receiver mode: {mode}")
        self.assembler = VideoGopAssembler(min_blocks=min_blocks)

    @property
    def stats(self) -> bbfm.BBFMStats:
        return self.receiver.stats

    def gap(self) -> list[tuple[np.ndarray, np.ndarray, dict[str, float | int]]]:
        out = []
        flushed = self.assembler.finish()
        if flushed is not None:
            out.append(flushed)
        self._deemph_state.fill(0)
        self.receiver.gap()
        return out

    def push_chunk(
        self, chunk: bytes | None
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, dict[str, float | int]]], bool]:
        """Push one PCM chunk (or None on gap). Returns (gops, burst_ended)."""
        if chunk is None:
            return self.gap(), True
        if self.deemphasis and chunk:
            pcm = np.frombuffer(chunk, np.int8).astype(float)
            corrected, self._deemph_state = signal.lfilter(
                self._deemph_taps, [1.0], pcm, zi=self._deemph_state
            )
            chunk = np.rint(np.clip(corrected, -128, 127)).astype(np.int8).tobytes()
        ends_before = self.receiver.stats.ends
        gops = []
        for block in self.receiver.push_blocks(chunk):
            gop = self.assembler.push_block(block)
            if gop is not None:
                gops.append(gop)
        ended = self.receiver.stats.ends != ends_before
        if ended:
            flushed = self.assembler.finish()
            if flushed is not None:
                gops.append(flushed)
        return gops, ended

    def finish(self) -> list[tuple[np.ndarray, np.ndarray, dict[str, float | int]]]:
        flushed = self.assembler.finish()
        return [flushed] if flushed is not None else []


def resolve_video_checkpoint(path: str | Path | None = None) -> Path:
    """Locate an H3 Video ONNX bundle directory or `.pt` checkpoint."""
    from .bbfm_video_onnx import is_video_onnx_bundle

    if path:
        p = Path(path).expanduser()
        if is_video_onnx_bundle(p) or p.is_file():
            return p
        if p.is_dir():
            for name in ("best.pt", "adapter.pt", "model.pt", "latest.pt"):
                if (p / name).is_file():
                    return p / name
        raise FileNotFoundError(f"H3 video checkpoint not found at {p}")

    env = os.environ.get("AETV_BBFM_VIDEO_CHECKPOINT", "").strip()
    if env:
        return resolve_video_checkpoint(env)

    for candidate in DEFAULT_VIDEO_CHECKPOINT_CANDIDATES:
        if is_video_onnx_bundle(candidate) or candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No H3 BBFM video checkpoint found. Set --checkpoint or select a local model folder in Setup."
    )


def resolve_h3_vae_dir(vae_dir: str | Path | None = None, checkpoint: Path | None = None) -> Path:
    """Locate the MiniMax H3-VisualVAE directory."""
    from .v9_h3 import DEFAULT_H3_VAE_DIR

    if vae_dir:
        p = Path(vae_dir).expanduser()
        if (p / "config.json").is_file():
            return p
        if (p / "video_vae" / "config.json").is_file():
            return p / "video_vae"
        raise FileNotFoundError(f"H3-VisualVAE directory missing config.json: {p}")

    if checkpoint is not None:
        for parent in (checkpoint.parent, checkpoint.parent.parent):
            if (parent / "video_vae" / "config.json").is_file():
                return parent / "video_vae"

    env = os.environ.get("AETV_H3_VAE_DIR", "").strip()
    if env:
        return resolve_h3_vae_dir(env)

    if (DEFAULT_H3_VAE_DIR / "config.json").is_file():
        return DEFAULT_H3_VAE_DIR
    raise FileNotFoundError(
        f"H3-VisualVAE weights not found at {DEFAULT_H3_VAE_DIR}. Set AETV_H3_VAE_DIR or --vae-dir."
    )


class H3BBFMCodec:
    """Stateful recurrent H3-VisualVAE + JSCC encoder/decoder for 192x108 @ 4 fps BBFM."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        vae_dir: str | Path | None = None,
        device: str = "auto",
    ):
        import torch
        from .v9_h3 import AETVH3Codec
        from .v9_h3_v2 import AETVH3CodecV2, H3_V2_ARCHITECTURE

        ckpt_path = resolve_video_checkpoint(checkpoint)
        vae_path = resolve_h3_vae_dir(vae_dir, ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch = payload.get("architecture", "")
        cfg = payload.get("model_config", {})
        state = payload.get("model_state_dict", payload)

        if device in ("auto", "directml"):
            dev_name = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev_name = device
        if dev_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for H3 video codec, but no CUDA GPU is available.")

        self._torch = torch
        self.device = torch.device(dev_name)
        self.checkpoint_path = ckpt_path
        self.vae_dir = vae_path

        if arch == H3_V2_ARCHITECTURE:
            self.codec = AETVH3CodecV2(
                enc_lora_rank=int(cfg.get("enc_lora_rank", 64)),
                dec_lora_rank=int(cfg.get("dec_lora_rank", 48)),
                tx_dim=int(cfg.get("tx_dim", 256)),
                tx_depth=int(cfg.get("tx_depth", 4)),
                rx_dim=int(cfg.get("rx_dim", 384)),
                rx_depth=int(cfg.get("rx_depth", 8)),
                refiner_channels=int(cfg.get("refiner_channels", 48)),
                tx_wide_dim=int(cfg.get("tx_wide_dim", 384)),
                tx_wide_depth=int(cfg.get("tx_wide_depth", 6)),
                rx_wide_dim=int(cfg.get("rx_wide_dim", 512)),
                rx_wide_depth=int(cfg.get("rx_wide_depth", 8)),
                state_ch=int(cfg.get("state_ch", 64)),
                rx_feat_ch=int(cfg.get("rx_feat_ch", 64)),
                enh_ch0=int(cfg.get("enh_ch0", 64)),
                enh_ch1=int(cfg.get("enh_ch1", 128)),
                enh_ch2=int(cfg.get("enh_ch2", 192)),
                vit_feat_ch=int(cfg.get("vit_feat_ch", 48)),
                rope_ref=tuple(cfg.get("rope_ref", (9, 16, 16))),
                vae_dir=vae_path,
                height=VIDEO_HEIGHT,
                width=VIDEO_WIDTH,
                aux_channels=int(cfg.get("aux_channels", 9)),
                global_values=int(cfg.get("global_values", VIDEO_GLOBAL_VALUES)),
                spatial_power_alloc=bool(cfg.get("spatial_power_alloc", False)),
                full_encoder=bool(cfg.get("full_encoder", False)),
                load_base_weights=True,
            )
        else:
            self.codec = AETVH3Codec(
                enc_lora_rank=int(cfg.get("enc_lora_rank", 32)),
                dec_lora_rank=int(cfg.get("dec_lora_rank", 16)),
                tx_dim=int(cfg.get("tx_dim", 256)),
                tx_depth=int(cfg.get("tx_depth", 4)),
                rx_dim=int(cfg.get("rx_dim", 384)),
                rx_depth=int(cfg.get("rx_depth", 8)),
                refiner_channels=int(cfg.get("refiner_channels", 48)),
                rope_ref=tuple(cfg.get("rope_ref", (9, 16, 16))),
                vae_dir=vae_path,
                height=VIDEO_HEIGHT,
                width=VIDEO_WIDTH,
                aux_channels=9,
                global_values=VIDEO_GLOBAL_VALUES,
                spatial_power_alloc=bool(cfg.get("spatial_power_alloc", False)),
                load_base_weights=True,
            )
        self.codec.load_adapter_state_dict(state)
        self.codec.h3.encoder.gradient_checkpointing = False
        self.codec.h3.decoder.gradient_checkpointing = False
        self.codec.eval()

        if self.device.type == "cuda":
            self.codec.to_device_preserving_bf16_base(self.device)
            self.provider = "PyTorch CUDA (bf16)"
        else:
            self.codec.float().to(self.device)
            self.provider = "PyTorch CPU"

        self._tx_state = None
        self._rx_state = None

    def reset(self) -> None:
        self._tx_state = None
        self._rx_state = None

    def encode_gop(self, frames: np.ndarray) -> np.ndarray:
        """Encode 4 RGB frames `(4, 108, 192, 3)` uint8 -> `(2816,)` float32 latents."""
        torch = self._torch
        arr = np.asarray(frames)
        if arr.shape != (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3):
            raise ValueError(
                f"Expected ({VIDEO_GOP_FRAMES}, {VIDEO_HEIGHT}, {VIDEO_WIDTH}, 3) RGB frames, got {arr.shape}"
            )
        tensor = (
            torch.from_numpy(np.ascontiguousarray(arr))
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
            / 255.0
        )
        with torch.inference_mode():
            y_tx, self._tx_state = self.codec.encode_gop(tensor, tx_state=self._tx_state)
        return y_tx[0].detach().float().cpu().numpy().astype(np.float32)

    def decode_gop(
        self, y_rx: np.ndarray, w_rx: np.ndarray | None = None
    ) -> np.ndarray:
        """Decode `(2816,)` latents + weights -> `(4, 108, 192, 3)` uint8 RGB frames."""
        torch = self._torch
        y_vec = np.asarray(y_rx, dtype=np.float32).reshape(1, VIDEO_LATENTS)
        if w_rx is None:
            w_vec = np.ones_like(y_vec)
        else:
            w_vec = np.asarray(w_rx, dtype=np.float32).reshape(1, VIDEO_LATENTS)

        y_t = torch.from_numpy(np.ascontiguousarray(y_vec)).to(device=self.device, dtype=torch.float32)
        w_t = torch.from_numpy(np.ascontiguousarray(w_vec)).to(device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            rgb, self._rx_state, _, _ = self.codec.decode_gop(y_t, w_t, rx_state=self._rx_state)
        out = rgb[0].detach().float().clamp(0.0, 1.0).mul(255.0).round().byte()
        return out.permute(1, 2, 3, 0).cpu().numpy()


def load_video_codec(
    checkpoint: str | Path | None = None,
    vae_dir: str | Path | None = None,
    device: str = "auto",
    *,
    encode: bool | None = None,
):
    """Load the ONNX/DirectML bundle, full H3-VisualVAE codec, or standalone mobile checkpoint."""
    from .bbfm_video_onnx import OnnxH3VideoCodec, is_video_onnx_bundle

    if checkpoint is None and not os.environ.get("AETV_BBFM_VIDEO_CHECKPOINT", "").strip():
        for candidate in DEFAULT_VIDEO_ONNX_CANDIDATES:
            if is_video_onnx_bundle(candidate):
                return OnnxH3VideoCodec(candidate, device=device, encode=encode)

    ckpt_path = resolve_video_checkpoint(checkpoint)
    if is_video_onnx_bundle(ckpt_path):
        return OnnxH3VideoCodec(ckpt_path, device=device, encode=encode)

    import torch
    from .bbfm_video_mobile import MOBILE_H3_ARCHITECTURE, MobileH3BBFMCodec

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and payload.get("architecture") == MOBILE_H3_ARCHITECTURE:
        return MobileH3BBFMCodec(checkpoint=ckpt_path, device=device)
    return H3BBFMCodec(checkpoint=ckpt_path, vae_dir=vae_dir, device=device)


def iter_video_file_gops(
    path: str | Path,
    *,
    max_seconds: float | None = None,
    stopped=lambda: False,
) -> Iterator[np.ndarray]:
    """Decode any media file to 192x108 @ 4 fps 4-frame RGB GOPs via FFmpeg."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    cmd = [
        ffmpeg_executable(),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(src.resolve()),
    ]
    if max_seconds is not None and max_seconds > 0:
        cmd.extend(["-t", f"{float(max_seconds):.3f}"])
    vf = (
        f"fps={VIDEO_FPS:g},"
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT}"
    )
    cmd.extend(["-an", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"])

    frame_bytes = VIDEO_HEIGHT * VIDEO_WIDTH * 3
    gop_bytes = VIDEO_GOP_FRAMES * frame_bytes
    pending = bytearray()
    last_frame: np.ndarray | None = None
    yielded = 0

    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        try:
            assert proc.stdout is not None
            while not stopped():
                chunk = proc.stdout.read(gop_bytes - len(pending))
                if not chunk:
                    break
                pending.extend(chunk)
                if len(pending) == gop_bytes:
                    gop = np.frombuffer(pending, dtype=np.uint8).reshape(
                        VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3
                    ).copy()
                    last_frame = gop[-1]
                    pending.clear()
                    yielded += 1
                    yield gop
            if not stopped() and len(pending) >= frame_bytes:
                complete = len(pending) // frame_bytes
                frames = np.frombuffer(pending[: complete * frame_bytes], dtype=np.uint8).reshape(
                    complete, VIDEO_HEIGHT, VIDEO_WIDTH, 3
                )
                last_frame = frames[-1]
                pad = np.repeat(last_frame[None], VIDEO_GOP_FRAMES - complete, axis=0)
                yielded += 1
                yield np.concatenate([frames, pad], axis=0)
        finally:
            if proc.poll() is None:
                proc.kill()
            _, stderr = proc.communicate()
        if not stopped() and proc.returncode:
            detail = (stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg could not read video from {src.name}: {detail}")
        if not stopped() and yielded == 0:
            raise ValueError(f"No video frames decoded from {src.name}")


def write_video_file(
    path: str | Path,
    gops: Iterator[np.ndarray] | list[np.ndarray],
    *,
    fps: float = VIDEO_FPS,
) -> int:
    """Write 4-frame RGB GOPs (or individual RGB frames) to an MP4 file via FFmpeg."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    frames_list: list[np.ndarray] = []
    for item in gops:
        arr = np.asarray(item, dtype=np.uint8)
        if arr.ndim == 4:
            frames_list.append(arr)
        elif arr.ndim == 3:
            frames_list.append(arr[None])
        else:
            raise ValueError(f"Unexpected frame array shape: {arr.shape}")
    if not frames_list:
        raise ValueError("No decoded video frames to write.")
    stacked = np.concatenate(frames_list, axis=0)
    total_frames, h, w, c = stacked.shape
    if c != 3:
        raise ValueError(f"Expected 3-channel RGB frames, got {c}")

    ffmpeg = ffmpeg_executable()
    last_error = ""
    for vcodec in ("libx264", "mpeg4"):
        cmd = [
            ffmpeg,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{float(fps):g}",
            "-i",
            "pipe:0",
            "-c:v",
            vcodec,
            "-pix_fmt",
            "yuv420p",
        ]
        if vcodec == "libx264":
            cmd.extend(["-crf", "18", "-preset", "veryfast"])
        else:
            cmd.extend(["-q:v", "3"])
        cmd.append(str(dest))
        proc = subprocess.run(
            cmd,
            input=np.ascontiguousarray(stacked).tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0:
            return total_frames
        last_error = proc.stderr.decode("utf-8", errors="replace").strip()
    raise RuntimeError(f"FFmpeg could not encode {dest}: {last_error}")


def iter_camera_gops(
    camera_index: int = 0,
    *,
    max_seconds: float | None = None,
    stopped=lambda: False,
    on_frame=None,
) -> Iterator[np.ndarray]:
    """Capture 192x108 @ 4 fps RGB GOPs from a webcam via OpenCV."""
    import cv2

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        raise OSError(f"Could not open camera index {camera_index}")
    period = 1.0 / VIDEO_FPS
    start = time.monotonic()
    next_tick = start
    buf: list[np.ndarray] = []
    try:
        while not stopped():
            now = time.monotonic()
            if max_seconds is not None and (now - start) >= max_seconds:
                break
            wait = next_tick - now
            if wait > 0:
                time.sleep(min(wait, 0.05))
                continue
            ok, bgr = cap.read()
            next_tick = max(next_tick + period, time.monotonic())
            if not ok or bgr is None:
                continue
            h, w = bgr.shape[:2]
            target_aspect = VIDEO_WIDTH / VIDEO_HEIGHT
            if w / max(h, 1) > target_aspect:
                crop_w = int(round(h * target_aspect))
                x0 = max(0, (w - crop_w) // 2)
                bgr = bgr[:, x0 : x0 + crop_w]
            else:
                crop_h = int(round(w / target_aspect))
                y0 = max(0, (h - crop_h) // 2)
                bgr = bgr[y0 : y0 + crop_h, :]
            resized = cv2.resize(bgr, (VIDEO_WIDTH, VIDEO_HEIGHT), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            if on_frame is not None:
                on_frame(rgb)
            buf.append(rgb)
            if len(buf) == VIDEO_GOP_FRAMES:
                gop = np.stack(buf, axis=0)
                buf.clear()
                yield gop
    finally:
        cap.release()


def encode_video_stream(
    codec,
    gops: Iterator[np.ndarray],
    *,
    drive: float = 0.90,
) -> Iterator[bytes]:
    """Encode 4-frame GOPs into BBFM 8 kHz signed-byte PCM chunks."""
    codec.reset()
    tx = VideoTransmitter(drive=drive)
    yield bytes(800)
    for gop in gops:
        y_lat = codec.encode_gop(gop)
        yield tx.gop(y_lat)
    yield tx.finish() + bytes(800)


def decode_video_stream(
    codec,
    chunks: Iterator[bytes | None],
    receiver: VideoReceiver,
    *,
    on_burst_end=None,
) -> Iterator[np.ndarray]:
    """Decode BBFM 8 kHz signed-byte PCM chunks into `(4, 108, 192, 3)` uint8 GOPs."""
    codec.reset()
    for chunk in chunks:
        gops, ended = receiver.push_chunk(chunk)
        for y_rx, w_rx, _ in gops:
            yield codec.decode_gop(y_rx, w_rx)
        if ended:
            codec.reset()
            if on_burst_end is not None:
                on_burst_end()
    for y_rx, w_rx, _ in receiver.finish():
        yield codec.decode_gop(y_rx, w_rx)
