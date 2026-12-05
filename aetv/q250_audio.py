"""ONNX inference and fixed-duration stereo words for live Q250 A/V."""

from contextlib import nullcontext
from itertools import islice
import json
from pathlib import Path

import numpy as np

from .quadrf_waveform import Q250_AUDIO_VALUES

AUDIO_RATE = 48_000
AUDIO_GOPS = 4
AUDIO_SAMPLES_PER_GOP = AUDIO_RATE // AUDIO_GOPS
AUDIO_VALUES = AUDIO_GOPS * Q250_AUDIO_VALUES
PCM_CONTEXT = 9_600
LATENT_CONTEXT = 10
LATENT_CHANNELS = 128
LATENT_FRAMES = 50


def audio_manifest(configured: str):
    from .codec import (
        Q250_AUDIO_MANIFEST, Q250_AUDIO_MODE, Q250_AUDIO_RUNTIME_FILES, Q250_AUDIO_SUBDIR,
        _model_roots, installed_runtime_file_matches,
    )

    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Q250 audio model manifest not found: {path}")
        return path.resolve()
    for root in _model_roots():
        for folder in (root / Q250_AUDIO_SUBDIR, root):
            path = folder / Q250_AUDIO_MANIFEST
            if path.is_file():
                manifest = path.resolve()
                if all(installed_runtime_file_matches(Q250_AUDIO_MODE, manifest.with_name(name), info, verify_hash=False)
                       for name, info in Q250_AUDIO_RUNTIME_FILES.items()):
                    return manifest
    raise FileNotFoundError("Install Q250 stereo audio in File > Model Manager before using Q250 A/V")


class Q250AudioCodec:
    """A direction-specific model pair with the same provider as Q250 video."""

    def __init__(self, manifest: Path, device: str, *, encode: bool, inference_lock=None):
        import onnxruntime as ort

        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if payload.get("format") != "aetv-q250-split50-v1":
            raise ValueError(f"Unsupported Q250 audio model manifest: {manifest}")
        provider = {
            "cuda": "CUDAExecutionProvider", "dml": "DmlExecutionProvider",
        }.get(device, "CPUExecutionProvider")
        options = ort.SessionOptions()
        self._inference_lock = inference_lock if inference_lock is not None else nullcontext()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if provider == "DmlExecutionProvider":
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [provider]
        if provider != "CPUExecutionProvider":
            providers.append("CPUExecutionProvider")
        if provider == "CUDAExecutionProvider":
            providers[0] = (provider, {"cudnn_conv_algo_search": "HEURISTIC"})

        def load(name):
            path = manifest.with_name(payload["models"][name])
            graph = str(path)
            if provider == "DmlExecutionProvider" and name == "vae-decode":
                from .q250_directml import audio_decoder_for_directml

                graph = audio_decoder_for_directml(path)
                options.add_session_config_entry(
                    "session.model_external_initializers_file_folder_path", str(path.parent)
                )
            with self._inference_lock:
                session = ort.InferenceSession(graph, sess_options=options, providers=providers)
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"Q250 audio could not initialize {provider}")
            return session

        self.step = payload.get("decoder_step")
        self.vae = load("vae-encode" if encode else "vae-decode")
        self.jscc = load("jscc-encode" if encode else "jscc-decode")
        if encode:
            self.encode(np.zeros((AUDIO_RATE + 2 * PCM_CONTEXT, 2), np.float32))
        else:
            symbols = np.zeros(AUDIO_VALUES, np.float32)
            self.decode_symbols(symbols, symbols)
            self.synthesize(np.zeros((LATENT_CHANNELS, LATENT_FRAMES + 2 * LATENT_CONTEXT), np.float32))

    def _run(self, model, **inputs):
        values = {key: np.ascontiguousarray(value, dtype=np.float32) for key, value in inputs.items()}
        with self._inference_lock:
            result = model.run(None, values)[0][0]
        if not np.isfinite(result).all():
            raise RuntimeError("Q250 audio inference returned non-finite values")
        return result

    def encode(self, window):
        z = self._run(self.vae, pcm=window.T[None])
        core = z[:, LATENT_CONTEXT:LATENT_CONTEXT + LATENT_FRAMES]
        return self._run(self.jscc, latents=core[None])

    def decode_symbols(self, symbols, weights):
        return self._run(self.jscc, symbols=symbols[None], weights=weights[None])

    def synthesize(self, window):
        pcm = self._run(self.vae, latents=window[None])
        return np.ascontiguousarray(pcm[:, PCM_CONTEXT:PCM_CONTEXT + AUDIO_RATE].T)


def pair_q250_gops(pictures, read_audio, codec, cancelled):
    """Emit four picture/audio quarters for each complete one-second word."""
    pictures = iter(pictures)
    before = np.zeros((PCM_CONTEXT, 2), np.float32)
    after = np.empty((0, 2), np.float32)
    while not cancelled():
        group = list(islice(pictures, AUDIO_GOPS))
        if not group:
            return
        audio = np.concatenate((after, read_audio(AUDIO_RATE - len(after))))
        after = read_audio(PCM_CONTEXT) if len(group) == AUDIO_GOPS else np.zeros_like(before)
        if cancelled():
            return
        word = codec.encode(np.concatenate((before, audio, after)))
        before = audio[-PCM_CONTEXT:]
        group.extend([group[-1]] * (AUDIO_GOPS - len(group)))
        yield from zip(group, word.reshape(AUDIO_GOPS, Q250_AUDIO_VALUES), strict=True)


class Q250AudioReceiver:
    """Collect verified counters into words and give the VAE one word of lookahead."""

    def __init__(self, codec):
        self.codec = codec
        self.pending = []
        self.previous = None
        self.context = np.zeros((LATENT_CHANNELS, LATENT_CONTEXT), np.float32)
        self.last = None
        self.hold = None
        self.erased = np.zeros(Q250_AUDIO_VALUES, np.float32)
        self.missing = 0
        self.dropped = 0

    def push(self, gop, frames, values, confidence):
        from .beacon import MAX_FRAME_COUNTER

        ready = []
        gap = (gop.counter - self.last.counter - 1) & MAX_FRAME_COUNTER if self.last else 0
        if self.last is None or self.last.callsign != gop.callsign or gap >= AUDIO_GOPS:
            ready.extend(self.flush())
            self.context.fill(0)
        else:
            for _ in range(gap):
                ready.extend(self._append(self.last, self.hold, self.erased, self.erased))
            self.missing += gap
        if not self.pending and (phase := gop.counter % AUDIO_GOPS):
            # Acquisition can start partway through the first word. The
            # trained decoder receives zero confidence for missing quarters.
            hold = np.repeat(frames[:1], len(frames), axis=0)
            self.pending.extend([(gop, hold, self.erased, self.erased)] * phase)
            self.missing += phase
        self.last = gop
        self.hold = np.repeat(frames[-1:], len(frames), axis=0)
        ready.extend(self._append(gop, frames, values, confidence))
        return ready

    def _append(self, gop, frames, values, confidence):
        self.pending.append((gop, frames, values, confidence))
        if len(self.pending) < AUDIO_GOPS:
            return []
        results, pictures, symbols, weights = zip(*self.pending, strict=True)
        next_word = (results[-1], np.concatenate(pictures),
                     self.codec.decode_symbols(np.concatenate(symbols), np.concatenate(weights)))
        self.pending.clear()
        ready = [] if self.previous is None else [self._finish(next_word[2][:, :LATENT_CONTEXT])]
        self.previous = next_word
        return ready

    def _finish(self, after):
        result, pictures, z = self.previous
        pcm = self.codec.synthesize(np.concatenate((self.context, z, after), axis=1))
        self.context = z[:, -LATENT_CONTEXT:].copy()
        self.previous = None
        return result, pictures, pcm

    def flush(self):
        self.dropped += len(self.pending)
        self.pending.clear()
        self.last = None
        return [] if self.previous is None else [self._finish(np.zeros_like(self.context))]
