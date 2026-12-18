"""Fixed-context KVAE inference using the station ONNX bundle."""

import hashlib
from contextlib import nullcontext
from itertools import chain
import json
from pathlib import Path
from threading import Lock

import numpy as np

from .bbfm import LATENT_DIM, LATENT_FRAMES, LatentBlock
from .bbfm_stream import GROUP

PROVIDERS = {"directml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider",
             "cpu": "CPUExecutionProvider"}
_DML_LOCK = Lock()


def normalize_decoder_padding(model):
    """Express right-hand output padding as a smaller right crop of the same convolution."""
    changed = False
    for node in model.graph.node:
        if node.domain or node.op_type != "ConvTranspose":
            continue
        attrs = {a.name: a for a in node.attribute}
        if ("output_padding" not in attrs or "pads" not in attrs
                or "output_shape" in attrs or "auto_pad" in attrs):
            continue
        extra = attrs["output_padding"].ints
        pads = attrs["pads"].ints
        rank = len(extra)
        if len(pads) != 2 * rank or any(p < e for p, e in zip(pads[rank:], extra)):
            continue
        pads[rank:] = [p - e for p, e in zip(pads[rank:], extra)]
        node.attribute.remove(attrs["output_padding"])
        changed = True
    return changed


def select_provider(ort, device):
    available = ort.get_available_providers()
    if device == "auto":
        return next(PROVIDERS[k] for k in ("directml", "cuda", "cpu") if PROVIDERS[k] in available)
    provider = PROVIDERS[device]
    if provider not in available:
        raise RuntimeError(f"{provider} is unavailable. Check the installed ONNX Runtime package and GPU driver.")
    return provider


def session_for(ort, path, provider):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = [provider]
    model = str(path)
    if provider == PROVIDERS["directml"]:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if path.name == "decoder.onnx":
            import onnx
            # DirectML 1.23 also rejects the full fused partition after the
            # ConvTranspose fix. Individual DML kernels give matching PCM.
            options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
            graph = onnx.load(path)
            if normalize_decoder_padding(graph):
                model = graph.SerializeToString()
            del graph
    elif provider == PROVIDERS["cuda"]:
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        providers[0] = (provider, {"cudnn_conv_algo_search": "HEURISTIC"})
    if provider != PROVIDERS["cpu"]:
        providers.append(PROVIDERS["cpu"])
    with _DML_LOCK if provider == PROVIDERS["directml"] else nullcontext():
        session = ort.InferenceSession(model, sess_options=options, providers=providers)
    if session.get_providers()[0] != provider:
        raise RuntimeError(f"ONNX Runtime could not initialize {provider}")
    session.disable_fallback()
    return session


def _digest(path):
    with path.open("rb") as file:
        sha = hashlib.sha256()
        for block in iter(lambda: file.read(1024 ** 2), b""):
            sha.update(block)
        return sha.hexdigest()


def check_bundle(folder, *, verify=False):
    path = Path(folder) / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError("Select the extracted KVAE BBFM model directory in Models.") from exc
    transform = Path(__file__).with_name("bbfm_latents.npz")
    if (manifest.get("format") != "aetv-bbfm-onnx-v1" or manifest.get("profile") != "spectral-tight"
            or manifest.get("transform_sha256") != _digest(transform)):
        raise ValueError("This model bundle does not match the station's spectral-tight PCA transform.")
    for name in ("encoder", "decoder", "refiner"):
        file = path.with_name(f"{name}.onnx")
        expected = manifest.get("files", {}).get(file.name)
        if not expected or not file.is_file():
            raise FileNotFoundError(f"Missing {file.name} in the KVAE BBFM model bundle")
        if verify and _digest(file) != expected:
            raise ValueError(f"Incorrect checksum for {file.name}")
    return transform


class OnnxKVAE:
    def __init__(self, folder, device="auto", *, encode):
        import onnxruntime as ort

        folder = Path(folder)
        path = check_bundle(folder)
        self.provider = select_provider(ort, device)
        self.encoder = session_for(ort, folder / "encoder.onnx", self.provider) if encode else None
        self.decoder = session_for(ort, folder / "decoder.onnx", self.provider) if not encode else None
        self.refiner = session_for(ort, folder / "refiner.onnx", self.provider) if not encode else None
        with np.load(path, allow_pickle=False) as data:
            self.mean = data["mean"].reshape(LATENT_DIM)
            self.scale = data["scale"].reshape(LATENT_DIM)
            self.basis = data["basis"]
        self.zero_pcm = np.zeros(GROUP, np.float32)
        self.zero_latent = np.zeros((LATENT_FRAMES, LATENT_DIM), np.float32)
        self._absent = LatentBlock(self.zero_latent, np.full_like(self.zero_latent, .5))
        self._left = self._absent
        self._pending = None
        if encode:
            self._encode(self.zero_pcm, self.zero_pcm, self.zero_pcm)
        else:
            self._render(self._absent, self._absent)

    def _run(self, session, **inputs):
        feed = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in inputs.items()}
        with _DML_LOCK if self.provider == PROVIDERS["directml"] else nullcontext():
            result = session.run(None, feed)[0][0]
        if not np.isfinite(result).all():
            raise RuntimeError("Inference returned invalid audio or latents.")
        return result

    def _encode(self, left, middle, right):
        latents = self._run(self.encoder, speech=np.concatenate((left, middle, right))[None])
        return ((latents - self.mean) @ self.basis) / self.scale

    def encode(self, blocks):
        left = self.zero_pcm
        blocks = iter(blocks)
        middle = next(blocks, None)
        if middle is None:
            return
        for right in chain(blocks, (self.zero_pcm,)):
            yield self._encode(left, middle, right)
            left, middle = middle, right

    def _render(self, middle, right):
        window = (self._left, middle, right)
        coords = np.concatenate([b.coordinates for b in window])
        if middle.noise.max() > .0015:
            coords[LATENT_FRAMES:2 * LATENT_FRAMES] = self._run(
                self.refiner, latents=coords[None], noise=np.concatenate([b.noise for b in window])[None])
        latents = (coords * self.scale) @ self.basis.T + self.mean
        if self._left is self._absent:
            latents[:LATENT_FRAMES] = 0
        if right is self._absent:
            latents[-LATENT_FRAMES:] = 0
        return self._run(self.decoder, latents=latents[None])

    def push(self, coordinates, noise):
        incoming = LatentBlock(coordinates, noise)
        speech = None
        if self._pending is not None:
            speech = self._render(self._pending, incoming)
            self._left = self._pending
        self._pending = incoming
        return speech

    def finish(self):
        speech = self._render(self._pending, self._absent) if self._pending is not None else None
        self.reset()
        return speech

    def reset(self):
        self._left = self._absent
        self._pending = None
