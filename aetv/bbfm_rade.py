"""Native FreeDV RADE LMR60 model and published single-carrier BBFM modem."""

from contextlib import contextmanager
import ctypes
from importlib import import_module
from itertools import chain
from pathlib import Path
import sys

import numpy as np
from numpy.ctypeslib import ndpointer

from .audio_io import StreamResampler
from .bbfm_inference import _digest
from .bbfm_rade_sync import PcmFrameTracker

LMR60_SHA256 = "5cd7c7bbfc656a35ae0ab9a49c0b36fd898ec69628c95d46fba1087eb6043cb1"
RADE_SOURCE = "a8f934f6e1e5dfd35f15da59eed381a4dd987b97"
FEATURES = 20
SAMPLES = 160
FRAMES = 4
LATENTS = 80
_CABLE_GAP = object()


def _native_library(folder):
    if sys.platform == "win32":
        name = "station_rade.dll"
    elif sys.platform == "darwin":
        name = "libstation_rade.dylib"
    else:
        name = "libstation_rade.so"
    lib = ctypes.CDLL(str(folder / name))
    ptr = ctypes.c_void_p
    pcm = ndpointer(np.int16, ndim=1, shape=(SAMPLES,), flags="C_CONTIGUOUS")
    features = ndpointer(np.float32, ndim=1, shape=(36,), flags="C_CONTIGUOUS")
    in_features = ndpointer(np.float32, ndim=1, shape=(FEATURES,), flags="C_CONTIGUOUS")
    history = ndpointer(np.float32, ndim=1, shape=(5 * FEATURES,), flags="C_CONTIGUOUS")
    synth = ndpointer(np.float32, ndim=1, shape=(SAMPLES,), flags="C_CONTIGUOUS")
    for name, args, result in (
        ("station_analyzer", [], ptr), ("station_free_analyzer", [ptr], None),
        ("station_analyze", [ptr, pcm, features], None),
        ("station_synthesizer", [history], ptr), ("station_free_synthesizer", [ptr], None),
        ("station_synthesize", [ptr, in_features, synth], None),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def _analysis_blocks(chunks):
    pending = np.empty(0, np.float32)
    down = StreamResampler(1, 3)
    width = SAMPLES * FRAMES
    for chunk in chain(chunks, (np.zeros(down.pad, np.float32),)):
        pending = np.concatenate((pending, down(chunk)))
        while len(pending) >= width:
            block = pending[:width]
            pending = pending[width:]
            yield np.rint(np.clip(block, -1, 1) * 32767).astype(np.int16).reshape(FRAMES, SAMPLES)
    if pending.size:
        yield np.rint(np.clip(np.pad(pending, (0, width - len(pending))), -1, 1) *
                      32767).astype(np.int16).reshape(FRAMES, SAMPLES)


class RadeMode:
    provider = "RADE LMR60 CPU"

    def __init__(self, folder, *, encode):
        folder = Path(folder).resolve()
        checkpoint = folder / "lmr60.pth"
        if not checkpoint.is_file() or not (folder / "radae" / "__init__.py").is_file():
            raise FileNotFoundError("Select the extracted RADE BBFM bundle in Setup.")
        if _digest(checkpoint) != LMR60_SHA256:
            raise ValueError("The RADE LMR60 checkpoint failed its checksum.")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install the RADE dependencies (torch and matplotlib).") from exc
        self.torch = torch
        torch.set_num_threads(2)
        # Load the upstream Python reference from its selected bundle.
        sys.path.insert(0, str(folder))
        try:
            radae = import_module("radae")
            if Path(radae.__file__).resolve().parent != folder / "radae":
                raise RuntimeError("Restart the station after changing the RADE model directory.")
        finally:
            sys.path.remove(str(folder))
        self.modem_type = radae.single_carrier
        model = radae.BBFM(FEATURES, LATENTS, -100., stateful_decoder=True)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state_dict"], strict=False)
        if encode:
            model.core_encoder_statefull_load_state_dict()
            self.network = model.core_encoder_statefull.module.cpu().eval()
        else:
            model.core_decoder_statefull_load_state_dict()
            self.network = model.core_decoder_statefull.module.cpu().eval()
        self.lib = _native_library(folder)

    def _reset_network(self):
        for layer in self.network.children():
            reset = getattr(layer, "reset", None)
            if reset is not None:
                reset()

    @contextmanager
    def _analyzer(self):
        state = self.lib.station_analyzer()
        if not state:
            raise OSError("Opus could not initialize LPCNet analysis.")
        try:
            yield state
        finally:
            self.lib.station_free_analyzer(state)

    def transmit(self, chunks):
        tx = self.modem_type(Rs=2400, Fs=9600, fcentreHz=0)
        resample = StreamResampler(5, 6)
        features = np.empty((FRAMES, 36), np.float32)
        with self._analyzer() as analyzer, self.torch.inference_mode():
            self._reset_network()
            for _ in range(4):
                pulse = resample(tx.tx(np.zeros(LATENTS, np.float32)).real)
                yield np.rint(np.clip(.5 * pulse, -1, 1) * 127).astype(np.int8).tobytes()
            for pcm in _analysis_blocks(chunks):
                for i, frame in enumerate(pcm):
                    self.lib.station_analyze(analyzer, frame, features[i])
                values = np.ascontiguousarray(features[None, :, :FEATURES])
                z = self.network(self.torch.from_numpy(values)).numpy().reshape(LATENTS)
                pulse = resample(tx.tx(z).real)
                yield np.rint(np.clip(.5 * pulse, -1, 1) * 127).astype(np.int8).tobytes()
            tail = resample(np.zeros(2 * tx.nin))
            yield np.rint(np.clip(.5 * tail, -1, 1) * 127).astype(np.int8).tobytes()

    def _iter_stock_frames(self, chunks):
        rx = self.modem_type(Rs=2400, Fs=9600, fcentreHz=0)
        resample = StreamResampler(6, 5)
        pending = np.empty(0, np.complex64)
        good = 0
        acquired = False
        for chunk in chunks:
            if chunk is None:
                if acquired:
                    yield _CABLE_GAP
                rx = self.modem_type(Rs=2400, Fs=9600, fcentreHz=0)
                resample = StreamResampler(6, 5)
                pending = np.empty(0, np.complex64)
                good = 0
                acquired = False
                continue
            pcm = np.frombuffer(chunk, np.int8) / 127.
            pending = np.concatenate((pending, resample(pcm).astype(np.complex64)))
            while len(pending) >= rx.nin:
                count = rx.nin
                latents = rx.rx(pending[:count])
                pending = pending[count:]
                if rx.state != "sync":
                    if acquired:
                        yield None
                    good = 0
                    acquired = False
                    continue
                if not acquired:
                    good = good + 1 if rx.bad_fs == 0 else 0
                    if good < 3:
                        continue
                    acquired = True
                yield rx.g * latents.real

    def _iter_pcm_frames(self, chunks):
        modem = self.modem_type(Rs=2400, Fs=9600, fcentreHz=0)
        tracker = PcmFrameTracker(modem)
        active = False
        for chunk in chunks:
            if chunk is None:
                if active:
                    yield _CABLE_GAP
                tracker = PcmFrameTracker(modem)
                active = False
                continue
            for frame in tracker.push(chunk):
                active = frame is not None
                yield frame

    def receive(self, chunks, report, *, on_burst_end=None, pcm_tracking=False):
        frames = self._iter_pcm_frames(chunks) if pcm_tracking else self._iter_stock_frames(chunks)
        audio_up = StreamResampler(3, 1)
        initial = []
        fargan = None
        count = 0
        try:
            with self.torch.inference_mode():
                self._reset_network()
                for latents in frames:
                    if latents is None or latents is _CABLE_GAP:
                        if on_burst_end is not None:
                            on_burst_end()
                        self._reset_network()
                        if fargan:
                            self.lib.station_free_synthesizer(fargan)
                            fargan = None
                        audio_up = StreamResampler(3, 1)
                        initial.clear()
                        if latents is None:
                            report(f"Searching · {count} RADE frames")
                        continue
                    x = np.ascontiguousarray(latents, dtype=np.float32).reshape(1, 1, LATENTS)
                    features = self.network(self.torch.from_numpy(x)).numpy()[0]
                    output = []
                    for feature in features:
                        feature = np.ascontiguousarray(feature)
                        if fargan is None:
                            initial.append(feature)
                            if len(initial) == 5:
                                fargan = self.lib.station_synthesizer(np.concatenate(initial))
                                if not fargan:
                                    raise OSError("Opus could not initialize FARGAN synthesis.")
                                initial.clear()
                            continue
                        pcm16 = np.empty(SAMPLES, np.float32)
                        self.lib.station_synthesize(fargan, feature, pcm16)
                        output.append(pcm16)
                    if output:
                        pcm48 = audio_up(np.concatenate(output))
                        yield np.clip(pcm48, -1., 1.).astype(np.float32)
                    count += 1
                    if count == 1 or count % 12 == 0:
                        report(f"Locked · {count} RADE frames")
        finally:
            if fargan:
                self.lib.station_free_synthesizer(fargan)
