"""ONNX Runtime (DirectML / CUDA / CPU) inference for 192x108 / 384x216 @ 4 fps H3 BBFM video."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

from .bbfm_inference import PROVIDERS, _DML_LOCK, _digest, select_provider, session_for

VIDEO_ONNX_FORMAT = "aetv-h3-video-onnx-v1"
VIDEO_ONNX_V2_FORMAT = "aetv-h3-video-onnx-v2"
SUPPORTED_VIDEO_ONNX_FORMATS = (VIDEO_ONNX_FORMAT, VIDEO_ONNX_V2_FORMAT)
VIDEO_HEIGHT = 108
VIDEO_WIDTH = 192
VIDEO_GOP_FRAMES = 4
VIDEO_LATENTS = 2816
REQUIRED_VIDEO_MODELS = ("mobile_tx", "mobile_anchor", "rx_denoiser", "vit_decoder")
REQUIRED_VIDEO_V2_MODELS = ("tx_v2", "rx_denoiser", "vit_decoder", "px_enhancer")
TFLOW_RX_MODELS = ("tflow_vae_enc", "tflow_ctx", "tflow_unet", "tflow_vae_dec")


def _resolve_bundle(path: str | Path) -> tuple[Path, Path, dict | None, dict[str, str]]:
    """Resolve a bundle directory or manifest file and return (root, manifest_path, manifest, component_map)."""
    p = Path(path).expanduser()
    if p.is_file():
        root = p.parent
        manifest_path = p
    else:
        root = p
        manifest_path = root / "manifest.json"
    manifest = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable H3 Video ONNX manifest: {manifest_path}") from exc
    components = dict(manifest.get("components", {})) if isinstance(manifest, dict) else {}
    all_names = REQUIRED_VIDEO_MODELS + REQUIRED_VIDEO_V2_MODELS + TFLOW_RX_MODELS + ("px_refiner",)
    comp_map = {name: components.get(name, f"{name}.onnx") for name in all_names}
    return root, manifest_path, manifest, comp_map


def is_video_onnx_bundle(path: str | Path | None) -> bool:
    """Return True when *path* points to an extracted H3 Video ONNX bundle directory or manifest."""
    if not path:
        return False
    p = Path(path).expanduser()
    if not p.exists():
        return False
    try:
        root, manifest_path, manifest, comp_map = _resolve_bundle(p)
    except ValueError:
        return False
    if manifest is not None and manifest_path.is_file():
        if manifest.get("format") in SUPPORTED_VIDEO_ONNX_FORMATS:
            return True
    return all((root / comp_map[name]).is_file() for name in REQUIRED_VIDEO_MODELS) or all(
        (root / comp_map[name]).is_file() for name in REQUIRED_VIDEO_V2_MODELS
    )


def _bundle_version_for(folder: Path, manifest: dict | None, comp_map: dict[str, str] | None = None) -> int:
    if manifest is not None:
        fmt = manifest.get("format")
        if fmt == VIDEO_ONNX_V2_FORMAT:
            return 2
        if fmt == VIDEO_ONNX_FORMAT:
            return 1
        raise ValueError(
            f"Unsupported H3 Video ONNX format {fmt!r}; expected one of {SUPPORTED_VIDEO_ONNX_FORMATS!r}."
        )
    cmap = comp_map or {name: f"{name}.onnx" for name in REQUIRED_VIDEO_V2_MODELS}
    if all((folder / cmap[name]).is_file() for name in REQUIRED_VIDEO_V2_MODELS):
        return 2
    return 1


def check_video_bundle(folder: str | Path, *, verify: bool = False) -> Path:
    """Validate an extracted H3 Video ONNX model folder or manifest and optional checksums."""
    p = Path(folder).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"H3 Video ONNX model path not found: {p}")

    root, manifest_path, manifest, comp_map = _resolve_bundle(p)
    if not root.is_dir():
        raise FileNotFoundError(f"H3 Video ONNX model folder not found: {root}")

    version = _bundle_version_for(root, manifest, comp_map)
    required = REQUIRED_VIDEO_V2_MODELS if version == 2 else REQUIRED_VIDEO_MODELS
    for name in required:
        model_file = root / comp_map[name]
        if not model_file.is_file():
            raise FileNotFoundError(f"Missing {model_file.name} in H3 Video ONNX folder: {root}")

    if manifest is not None:
        files = manifest.get("files", {})
        for rel, expected_sha in files.items():
            file = root / rel
            if not file.is_file():
                raise FileNotFoundError(f"Missing {rel} referenced by {manifest_path.name} in {root}")
            if verify and expected_sha and _digest(file) != expected_sha:
                raise ValueError(f"Incorrect checksum for {rel}")
    return manifest_path if p.is_file() else root


class OnnxH3VideoCodec:
    """Stateful ONNX Runtime (DirectML / CUDA / CPU) codec matching H3BBFMCodec (+ TFlow-RX V3-HR)."""

    def __init__(
        self,
        folder: str | Path,
        device: str = "auto",
        *,
        encode: bool | None = None,
    ):
        import onnxruntime as ort

        checked = check_video_bundle(folder)
        root, _manifest_path, manifest, comp_map = _resolve_bundle(checked)
        self.folder = root
        self.bundle_version = _bundle_version_for(self.folder, manifest, comp_map)
        self.provider = select_provider(ort, device)
        self.encode_mode = encode

        self.tx_session = None
        self.denoiser_session = None
        self.anchor_session = None
        self.decoder_session = None
        self.refiner_session = None
        self.px_enhancer_session = None
        self.tflow_vae_enc_session = None
        self.tflow_ctx_session = None
        self.tflow_unet_session = None
        self.tflow_vae_dec_session = None

        if self.bundle_version == 2:
            # TX and RX both use tx_v2 (RX reuses it as causal single-frame anchor).
            self.tx_session = session_for(ort, self.folder / comp_map["tx_v2"], self.provider)
            if encode in (None, False):
                self.denoiser_session = session_for(ort, self.folder / comp_map["rx_denoiser"], self.provider)
                self.decoder_session = session_for(ort, self.folder / comp_map["vit_decoder"], self.provider)
                self.px_enhancer_session = session_for(ort, self.folder / comp_map["px_enhancer"], self.provider)
                if all((self.folder / comp_map[name]).is_file() for name in TFLOW_RX_MODELS):
                    self.tflow_vae_enc_session = session_for(ort, self.folder / comp_map["tflow_vae_enc"], self.provider)
                    self.tflow_ctx_session = session_for(ort, self.folder / comp_map["tflow_ctx"], self.provider)
                    self.tflow_unet_session = session_for(ort, self.folder / comp_map["tflow_unet"], self.provider)
                    self.tflow_vae_dec_session = session_for(ort, self.folder / comp_map["tflow_vae_dec"], self.provider)
        else:
            self.tx_session = (
                session_for(ort, self.folder / comp_map["mobile_tx"], self.provider)
                if encode in (None, True)
                else None
            )
            self.denoiser_session = (
                session_for(ort, self.folder / comp_map["rx_denoiser"], self.provider)
                if encode in (None, False)
                else None
            )
            self.anchor_session = (
                session_for(ort, self.folder / comp_map["mobile_anchor"], self.provider)
                if encode in (None, False)
                else None
            )
            self.decoder_session = (
                session_for(ort, self.folder / comp_map["vit_decoder"], self.provider)
                if encode in (None, False)
                else None
            )
            px_refiner_path = self.folder / comp_map["px_refiner"]
            self.refiner_session = (
                session_for(ort, px_refiner_path, self.provider)
                if encode in (None, False) and px_refiner_path.is_file()
                else None
            )

        self._tx_last_frame: np.ndarray | None = None
        self._tx_prev_z1 = np.zeros((1, 24, 7, 12), dtype=np.float32)
        self._rx_prev_z0 = np.zeros((1, 24, 7, 12), dtype=np.float32)
        self._rx_prev_z1 = np.zeros((1, 24, 7, 12), dtype=np.float32)
        self._rx_prev_h = np.zeros((1, 64, 7, 12), dtype=np.float32)
        self._rx_prev_conf = np.zeros((1, 1), dtype=np.float32)
        self._rx_has_state = np.zeros((1, 1), dtype=np.float32)
        self._rx_prev_rgb_last = np.zeros((1, 3, VIDEO_HEIGHT, VIDEO_WIDTH), dtype=np.float32)
        self._rx_prev_z_tflow: np.ndarray | None = None

        # Warm up active sessions so DirectML/CUDA shaders compile before live OTA traffic.
        if encode in (None, True) and self.tx_session is not None:
            self.encode_gop(np.zeros((VIDEO_GOP_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8))
        if encode in (None, False) and self.decoder_session is not None:
            self.decode_gop(
                np.zeros(VIDEO_LATENTS, dtype=np.float32),
                np.ones(VIDEO_LATENTS, dtype=np.float32),
            )
        self.reset()

    def reset_tx_state(self) -> None:
        self._tx_last_frame = None
        self._tx_prev_z1.fill(0.0)

    def reset_rx_state(self) -> None:
        self._rx_prev_z0.fill(0.0)
        self._rx_prev_z1.fill(0.0)
        self._rx_prev_h.fill(0.0)
        self._rx_prev_conf.fill(0.0)
        self._rx_has_state.fill(0.0)
        self._rx_prev_rgb_last.fill(0.0)
        self._rx_prev_z_tflow = None

    def reset(self) -> None:
        self.reset_tx_state()
        self.reset_rx_state()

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

    def _run_session_dict(self, session, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        outs = self._run_session(session, inputs)
        return {meta.name: val for meta, val in zip(session.get_outputs(), outs)}

    def encode_gop(self, frames: np.ndarray) -> np.ndarray:
        """Encode `(4, 108, 192, 3)` uint8 RGB frames -> `(2816,)` float32 latents."""
        if self.encode_mode is False or self.tx_session is None:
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
            pz1 = np.zeros_like(self._tx_prev_z1)
            hpz1 = np.zeros((1, 1), dtype=np.float32)
        else:
            seam_mad = float(np.mean(np.abs(cur[:, :, 0:1] - self._tx_last_frame)))
            if seam_mad <= 0.18:
                hs = np.ones((1, 1), dtype=np.float32)
                anchor = self._tx_last_frame
                pz1 = self._tx_prev_z1
                hpz1 = np.ones((1, 1), dtype=np.float32)
            else:
                hs = np.zeros((1, 1), dtype=np.float32)
                anchor = cur[:, :, 0:1]
                pz1 = np.zeros_like(self._tx_prev_z1)
                hpz1 = np.zeros((1, 1), dtype=np.float32)

        win5 = np.concatenate([anchor, cur], axis=2)
        if self.bundle_version == 2:
            tx_outs = self._run_session_dict(
                self.tx_session,
                {"win5": win5, "hs": hs, "prev_z1": pz1, "has_prev_z1": hpz1},
            )
            y_tx = tx_outs["y_tx"]
            self._tx_prev_z1 = tx_outs["z1_norm"].copy()
        else:
            y_tx = self._run_session(self.tx_session, {"win5": win5, "hs": hs})[0]
        self._tx_last_frame = cur[:, :, -1:].copy()
        return y_tx[0].astype(np.float32, copy=False).reshape(VIDEO_LATENTS)

    def _decode_gop_v2(self, y_vec: np.ndarray, w_vec: np.ndarray, curr_conf: np.ndarray) -> np.ndarray:
        assert self.denoiser_session is not None
        assert self.decoder_session is not None
        assert self.px_enhancer_session is not None
        assert self.tx_session is not None

        den = self._run_session_dict(
            self.denoiser_session,
            {
                "y_rx": y_vec,
                "w_rx": w_vec,
                "prev_z0": self._rx_prev_z0,
                "prev_z1": self._rx_prev_z1,
                "prev_h": self._rx_prev_h,
                "prev_conf": self._rx_prev_conf,
                "has_state": self._rx_has_state,
            },
        )
        z_pair = den["z_pair"]
        z1_clean = den["z1_clean"]
        next_h = den["next_h"]
        rx_lat_feat = den["rx_lat_feat"]
        vit_delta = den["vit_delta"]

        dec = self._run_session_dict(
            self.decoder_session,
            {"z_pair": z_pair, "vit_delta": vit_delta},
        )
        rgb_base = np.clip(dec["rgb_base"], 0.0, 1.0)
        vit_z1_tokens = dec["vit_z1_tokens"]

        w_main = w_vec[:, :2016].reshape(1, 24, 7, 12)
        px = self._run_session_dict(
            self.px_enhancer_session,
            {
                "rgb_base": rgb_base,
                "w_main": w_main,
                "rx_lat_feat": rx_lat_feat,
                "vit_z1_tokens": vit_z1_tokens,
                "prev_rgb_last": self._rx_prev_rgb_last,
                "prev_conf": self._rx_prev_conf,
                "curr_conf": curr_conf,
                "has_state": self._rx_has_state,
            },
        )
        rgb_v2 = np.clip(px["rgb_v2"], 0.0, 1.0)

        # Causal H3 encoder frame-0 single-frame anchor reuse
        anchor_win5 = np.repeat(rgb_v2[:, :, -1:, :, :], 5, axis=2)
        zeros_11 = np.zeros((1, 1), dtype=np.float32)
        zeros_z = np.zeros((1, 24, 7, 12), dtype=np.float32)
        next_z0 = self._run_session_dict(
            self.tx_session,
            {"win5": anchor_win5, "hs": zeros_11, "prev_z1": zeros_z, "has_prev_z1": zeros_11},
        )["z0_norm"]

        if self.tflow_unet_session is not None:
            assert self.tflow_vae_enc_session is not None
            assert self.tflow_ctx_session is not None
            assert self.tflow_vae_dec_session is not None
            z_cond = self._run_session_dict(self.tflow_vae_enc_session, {"rgb_v2": rgb_v2})["z_cond"]
            ctx_outs = self._run_session_dict(
                self.tflow_ctx_session,
                {"w_main": w_main, "rx_lat_feat": rx_lat_feat, "vit_z1_tokens": vit_z1_tokens},
            )
            ctx_5f = ctx_outs["ctx_5f"]
            w_up5 = ctx_outs["w_up5"]

            if self._rx_prev_z_tflow is None:
                hp_val = 0.0
                z_anchor = z_cond[:, :, 0:1]
            else:
                hp_val = 1.0
                z_anchor = self._rx_prev_z_tflow

            z_cond_5f = np.concatenate([z_anchor, z_cond], axis=2)
            hp_map = np.full((1, 1, 5, 28, 48), hp_val, dtype=np.float32)

            d1 = self._run_session_dict(
                self.tflow_unet_session,
                {
                    "z_5f": z_cond_5f,
                    "z_cond_5f": z_cond_5f,
                    "w_up5": w_up5,
                    "hp_map": hp_map,
                    "ctx_5f": ctx_5f,
                    "ts_val": np.array([500.0], dtype=np.float32),
                    "step_id_val": np.array([0.0], dtype=np.float32),
                },
            )["delta_5f"]
            z_mid_4f = z_cond + 0.5 * d1[:, :, 1:]
            z_mid_5f = np.concatenate([z_anchor, z_mid_4f], axis=2)

            d2 = self._run_session_dict(
                self.tflow_unet_session,
                {
                    "z_5f": z_mid_5f,
                    "z_cond_5f": z_cond_5f,
                    "w_up5": w_up5,
                    "hp_map": hp_map,
                    "ctx_5f": ctx_5f,
                    "ts_val": np.array([250.0], dtype=np.float32),
                    "step_id_val": np.array([1.0], dtype=np.float32),
                },
            )["delta_5f"]
            z_out_4f = z_mid_4f + 0.5 * d2[:, :, 1:]
            self._rx_prev_z_tflow = z_out_4f[:, :, -1:].copy()
            rgb_out = np.clip(
                self._run_session_dict(self.tflow_vae_dec_session, {"z_out_4f": z_out_4f})["rgb_2x"],
                0.0,
                1.0,
            )
        else:
            rgb_out = rgb_v2

        self._rx_prev_z0 = next_z0.copy()
        self._rx_prev_z1 = z1_clean.copy()
        self._rx_prev_h = next_h.copy()
        self._rx_prev_conf = curr_conf
        self._rx_has_state.fill(1.0)
        self._rx_prev_rgb_last = rgb_v2[:, :, -1, :, :].copy()

        uint8_frames = np.round(rgb_out[0] * 255.0).clip(0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(np.transpose(uint8_frames, (1, 2, 3, 0)))

    def decode_gop(
        self, y_rx: np.ndarray, w_rx: np.ndarray | None = None
    ) -> np.ndarray:
        """Decode `(2816,)` latents + weights -> `(4, H, W, 3)` uint8 RGB frames (`384x216` for V2 TFlow)."""
        if self.denoiser_session is None or self.decoder_session is None:
            raise RuntimeError("This OnnxH3VideoCodec instance was loaded for TX only.")
        if self.bundle_version == 1 and self.anchor_session is None:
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

        if self.bundle_version == 2:
            return self._decode_gop_v2(y_vec, w_vec, curr_conf)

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
