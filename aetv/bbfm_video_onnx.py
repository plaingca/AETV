"""ONNX Runtime (DirectML / CUDA / CPU) inference for 192x108 @ 4 fps H3 BBFM video."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

from .bbfm_inference import PROVIDERS, _DML_LOCK, _digest, select_provider, session_for

VIDEO_ONNX_FORMAT = "aetv-h3-video-onnx-v1"
VIDEO_HEIGHT = 108
VIDEO_WIDTH = 192
VIDEO_GOP_FRAMES = 4
VIDEO_LATENTS = 2816
REQUIRED_VIDEO_MODELS = ("mobile_tx", "mobile_anchor", "rx_denoiser", "vit_decoder")


def is_video_onnx_bundle(path: str | Path | None) -> bool:
    """Return True when *path* points to an extracted H3 Video ONNX bundle directory."""
    if not path:
        return False
    folder = Path(path).expanduser()
    if not folder.is_dir():
        return False
    manifest_path = folder / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format") == VIDEO_ONNX_FORMAT:
                return True
        except (OSError, ValueError, TypeError):
            pass
    return all((folder / f"{name}.onnx").is_file() for name in REQUIRED_VIDEO_MODELS)


def check_video_bundle(folder: str | Path, *, verify: bool = False) -> Path:
    """Validate an extracted H3 Video ONNX model folder and optional file checksums."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"H3 Video ONNX model folder not found: {root}")

    for name in REQUIRED_VIDEO_MODELS:
        model_file = root / f"{name}.onnx"
        if not model_file.is_file():
            raise FileNotFoundError(f"Missing {model_file.name} in H3 Video ONNX folder: {root}")

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable H3 Video ONNX manifest: {manifest_path}") from exc
        if manifest.get("format") != VIDEO_ONNX_FORMAT:
            raise ValueError(
                f"Unsupported H3 Video ONNX format {manifest.get('format')!r}; expected {VIDEO_ONNX_FORMAT!r}."
            )
        files = manifest.get("files", {})
        for rel, expected_sha in files.items():
            file = root / rel
            if not file.is_file():
                raise FileNotFoundError(f"Missing {rel} referenced by manifest.json in {root}")
            if verify and expected_sha and _digest(file) != expected_sha:
                raise ValueError(f"Incorrect checksum for {rel}")
    return root


class OnnxH3VideoCodec:
    """Stateful ONNX Runtime (DirectML / CUDA / CPU) codec matching H3BBFMCodec."""

    def __init__(
        self,
        folder: str | Path,
        device: str = "auto",
        *,
        encode: bool | None = None,
    ):
        import onnxruntime as ort

        self.folder = check_video_bundle(folder)
        self.provider = select_provider(ort, device)
        self.encode_mode = encode

        self.tx_session = (
            session_for(ort, self.folder / "mobile_tx.onnx", self.provider)
            if encode in (None, True)
            else None
        )
        self.denoiser_session = (
            session_for(ort, self.folder / "rx_denoiser.onnx", self.provider)
            if encode in (None, False)
            else None
        )
        self.anchor_session = (
            session_for(ort, self.folder / "mobile_anchor.onnx", self.provider)
            if encode in (None, False)
            else None
        )
        self.decoder_session = (
            session_for(ort, self.folder / "vit_decoder.onnx", self.provider)
            if encode in (None, False)
            else None
        )
        px_refiner_path = self.folder / "px_refiner.onnx"
        self.refiner_session = (
            session_for(ort, px_refiner_path, self.provider)
            if encode in (None, False) and px_refiner_path.is_file()
            else None
        )

        self._tx_last_frame: np.ndarray | None = None
        self._rx_prev_z0 = np.zeros((1, 24, 7, 12), dtype=np.float32)
        self._rx_prev_z1 = np.zeros((1, 24, 7, 12), dtype=np.float32)
        self._rx_prev_conf = np.zeros((1, 1), dtype=np.float32)
        self._rx_has_state = np.zeros((1, 1), dtype=np.float32)
        self._rx_prev_rgb_last = np.zeros((1, 3, VIDEO_HEIGHT, VIDEO_WIDTH), dtype=np.float32)

        # Warm up active sessions so DirectML/CUDA shaders compile before live OTA traffic.
        if self.tx_session is not None:
            self.encode_gop(np.zeros((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8))
        if self.decoder_session is not None:
            self.decode_gop(
                np.zeros(VIDEO_LATENTS, dtype=np.float32),
                np.ones(VIDEO_LATENTS, dtype=np.float32),
            )
        self.reset()

    def reset(self) -> None:
        self._tx_last_frame = None
        self._rx_prev_z0.fill(0.0)
        self._rx_prev_z1.fill(0.0)
        self._rx_prev_conf.fill(0.0)
        self._rx_has_state.fill(0.0)
        self._rx_prev_rgb_last.fill(0.0)

    def _run_session(self, session, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        feed = {}
        for inp in session.get_inputs():
            val = inputs[inp.name]
            dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
            feed[inp.name] = np.ascontiguousarray(val, dtype=dtype)
        with _DML_LOCK if self.provider == PROVIDERS["directml"] else nullcontext():
            outputs = session.run(None, feed)
        cast = [np.asarray(out, dtype=np.float32) for out in outputs]
        if any(not np.isfinite(out).all() for out in cast):
            raise RuntimeError("H3 Video ONNX inference returned non-finite values.")
        return cast

    def encode_gop(self, frames: np.ndarray) -> np.ndarray:
        """Encode `(4, 108, 192, 3)` uint8 RGB frames -> `(2816,)` float32 latents."""
        if self.tx_session is None:
            raise RuntimeError("This OnnxH3VideoCodec instance was loaded for RX only.")
        arr = np.asarray(frames)
        if arr.shape != (VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3):
            raise ValueError(
                f"Expected ({VIDEO_GOP_FRAMES}, {VIDEO_HEIGHT}, {VIDEO_WIDTH}, 3) RGB frames, got {arr.shape}"
            )

        # `(4, 108, 192, 3)` uint8 -> `(1, 3, 4, 108, 192)` float32 in [0, 1]
        cur = np.transpose(arr.astype(np.float32) / 255.0, (3, 0, 1, 2))[None]
        if self._tx_last_frame is None:
            hs = np.zeros((1, 1), dtype=np.float32)
            anchor = cur[:, :, 0:1]
        else:
            seam_mad = float(np.mean(np.abs(cur[:, :, 0:1] - self._tx_last_frame)))
            if seam_mad <= 0.18:
                hs = np.ones((1, 1), dtype=np.float32)
                anchor = self._tx_last_frame
            else:
                hs = np.zeros((1, 1), dtype=np.float32)
                anchor = cur[:, :, 0:1]

        win5 = np.concatenate([anchor, cur], axis=2)
        y_tx = self._run_session(self.tx_session, {"win5": win5, "hs": hs})[0]
        self._tx_last_frame = cur[:, :, -1:].copy()
        return y_tx[0].astype(np.float32, copy=False).reshape(VIDEO_LATENTS)

    def decode_gop(
        self, y_rx: np.ndarray, w_rx: np.ndarray | None = None
    ) -> np.ndarray:
        """Decode `(2816,)` latents + weights -> `(4, 108, 192, 3)` uint8 RGB frames."""
        if self.denoiser_session is None or self.decoder_session is None or self.anchor_session is None:
            raise RuntimeError("This OnnxH3VideoCodec instance was loaded for TX only.")
        y_vec = np.asarray(y_rx, dtype=np.float32).reshape(1, VIDEO_LATENTS)
        if w_rx is None:
            w_vec = np.ones_like(y_vec)
        else:
            w_vec = np.asarray(w_rx, dtype=np.float32).reshape(1, VIDEO_LATENTS)

        finite = np.isfinite(y_vec) & np.isfinite(w_vec)
        y_vec = np.where(finite, np.clip(y_vec, -20.0, 20.0), 0.0)
        w_vec = np.where(finite, np.clip(w_vec, 0.0, 1.0), 0.0)
        curr_conf = np.array([[float(np.mean(w_vec))]], dtype=np.float32)

        den_outs = self._run_session(
            self.denoiser_session,
            {
                "y_rx": y_vec,
                "w_rx": w_vec,
                "prev_z0": self._rx_prev_z0,
                "prev_z1": self._rx_prev_z1,
                "prev_conf": self._rx_prev_conf,
                "has_state": self._rx_has_state,
            },
        )
        z_pair = next((o for o in den_outs if o.shape == (1, 24, 2, 7, 12)), None)
        z1_clean = next((o for o in den_outs if o.shape == (1, 24, 7, 12)), None)
        if z_pair is None or z1_clean is None:
            raise RuntimeError(f"Unexpected rx_denoiser output shapes: {[o.shape for o in den_outs]}")

        rgb_base = self._run_session(self.decoder_session, {"z_pair": z_pair})[0]
        rgb_base = np.clip(rgb_base, 0.0, 1.0)
        if self.refiner_session is not None:
            rgb4 = self._run_session(
                self.refiner_session,
                {
                    "rgb_base": rgb_base,
                    "prev_rgb_last": self._rx_prev_rgb_last,
                    "prev_conf": self._rx_prev_conf,
                    "curr_conf": curr_conf,
                    "has_state": self._rx_has_state,
                },
            )[0]
            rgb4 = np.clip(rgb4, 0.0, 1.0)
        else:
            rgb4 = rgb_base
        last_frame = rgb4[:, :, -1:, :, :]
        next_z0 = self._run_session(self.anchor_session, {"frame": last_frame})[0]

        self._rx_prev_z0 = next_z0.copy()
        self._rx_prev_z1 = z1_clean.copy()
        self._rx_prev_conf = curr_conf
        self._rx_has_state.fill(1.0)
        self._rx_prev_rgb_last = rgb4[:, :, -1, :, :].copy()

        uint8_frames = np.round(rgb4[0] * 255.0).clip(0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(np.transpose(uint8_frames, (1, 2, 3, 0)))
