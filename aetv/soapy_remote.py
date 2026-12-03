"""SoapySDR C-ABI client for the QuadRF remote server."""

from contextlib import ExitStack, contextmanager
import ctypes as c
from functools import lru_cache
import os
from pathlib import Path
import re
import socket
import sys
import time

import numpy as np

TX, RX = 0, 1
TIMEOUT, OVERFLOW = -1, -4
_P, _I, _S, _D, _C = c.c_void_p, c.c_int, c.c_size_t, c.c_double, c.c_char_p


class _Kwargs(c.Structure):
    _fields_ = [("size", _S), ("keys", c.POINTER(_C)), ("vals", c.POINTER(_C))]


def validate_endpoint(endpoint):
    if not re.fullmatch(r"(?:[A-Za-z0-9][A-Za-z0-9.-]*|\[[0-9a-fA-F:]+\])(?::[0-9]{1,5})?", endpoint):
        raise ValueError("Enter a QuadRF hostname or IP address, optionally followed by a port")
    tail = endpoint.rsplit("]", 1)[-1]
    if ":" in tail and not 1 <= int(tail.rsplit(":", 1)[-1]) <= 65535:
        raise ValueError("QuadRF port must be between 1 and 65535")


def same_endpoint(left, right):
    def parts(value):
        host, port = value.rsplit(":", 1) if ":" in value.rsplit("]", 1)[-1] else (value, "55132")
        return host.strip("[]").rstrip(".").lower(), int(port)

    a, b = parts(left), parts(right)
    if a == b:
        return True
    try:
        return bool({record[4][0] for record in socket.getaddrinfo(*a)}
                    & {record[4][0] for record in socket.getaddrinfo(*b)})
    except OSError:
        return False


@lru_cache(maxsize=1)
def _runtime():
    root = Path(sys.executable).parent / "_internal" / "aetv" / "soapy"
    library = os.environ.get("AETV_SOAPY_LIBRARY")
    module = os.environ.get("AETV_SOAPY_REMOTE_MODULE")
    search_handle = None
    if os.name == "nt":
        pothos = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PothosSDR"
        directory = root if (root / "SoapySDR.dll").is_file() else pothos / "bin"
        if library and Path(library).is_absolute():
            directory = Path(library).parent
        if directory.is_dir():
            search_handle = os.add_dll_directory(str(directory))
        library = library or str(directory / "SoapySDR.dll")
        packaged_module = root / "remoteSupport.dll"
    else:
        packaged = root / "libSoapySDR.so.0.8"
        library = library or (str(packaged) if packaged.is_file() else "libSoapySDR.so.0.8")
        packaged_module = root / "libremoteSupport.so"
    if packaged_module.is_file():
        module = module or str(packaged_module)
    try:
        lib = c.CDLL(library)
    except OSError as error:
        raise RuntimeError("QuadRF needs SoapySDR 0.8 and its SoapyRemote module") from error
    lib._dll_search_handle = search_handle
    signatures = {
        "SoapySDR_loadModule": (_P, _C),
        "SoapySDR_free": (None, _P),
        "SoapySDRDevice_lastError": (_C,),
        "SoapySDRDevice_lastStatus": (_I,),
        "SoapySDRDevice_makeStrArgs": (_P, _C),
        "SoapySDRDevice_unmake": (_I, _P),
        "SoapySDRDevice_setupStream": (_P, _P, _I, _C, c.POINTER(_S), _S, c.POINTER(_Kwargs)),
        "SoapySDRDevice_getStreamMTU": (_S, _P, _P),
        "SoapySDRDevice_activateStream": (_I, _P, _P, _I, c.c_longlong, _S),
        "SoapySDRDevice_deactivateStream": (_I, _P, _P, _I, c.c_longlong),
        "SoapySDRDevice_closeStream": (_I, _P, _P),
        "SoapySDRDevice_readStream": (_I, _P, _P, c.POINTER(_P), _S, c.POINTER(_I), c.POINTER(c.c_longlong), c.c_long),
        "SoapySDRDevice_writeStream": (_I, _P, _P, c.POINTER(_P), _S, c.POINTER(_I), c.c_longlong, c.c_long),
        "SoapySDRDevice_readChannelSetting": (_P, _P, _I, _S, _C),
        "SoapySDRDevice_writeChannelSetting": (_I, _P, _I, _S, _C, _C),
        "SoapySDRDevice_getGainMode": (c.c_bool, _P, _I, _S),
        "SoapySDRDevice_setGainMode": (_I, _P, _I, _S, c.c_bool),
        "SoapySDRDevice_setFrequency": (_I, _P, _I, _S, _D, _P),
        "SoapySDR_errToStr": (_C, _I),
    }
    for prop in ("Frequency", "SampleRate", "Bandwidth", "Gain"):
        signatures[f"SoapySDRDevice_get{prop}"] = (_D, _P, _I, _S)
        if prop != "Frequency":
            signatures[f"SoapySDRDevice_set{prop}"] = (_I, _P, _I, _S, _D)
    for name, (result, *args) in signatures.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = args
    if module:
        failure = lib.SoapySDR_loadModule(os.fsencode(module))
        if failure:
            message = c.string_at(failure).decode(errors="replace")
            lib.SoapySDR_free(failure)
            if message:
                raise RuntimeError(f"Could not load the SoapyRemote module: {message}")
    return lib


class QuadRF:
    def __init__(self, endpoint):
        validate_endpoint(endpoint)
        self.lib = _runtime()
        self.endpoint = endpoint
        args = f"driver=remote,remote={endpoint},remote:driver=mipi,remote:timeout=3000000"
        self.device = self.lib.SoapySDRDevice_makeStrArgs(args.encode())
        if not self.device:
            raise RuntimeError(f"Could not open QuadRF at {endpoint}: {self.error()}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.check(self.lib.SoapySDRDevice_unmake(self.device), "close QuadRF")

    def error(self):
        return (self.lib.SoapySDRDevice_lastError() or b"driver error").decode(errors="replace")

    def check(self, result, action):
        if result < 0:
            message = self.error() if self.lib.SoapySDRDevice_lastStatus() else (
                self.lib.SoapySDR_errToStr(result) or b"driver error"
            ).decode(errors="replace")
            raise RuntimeError(f"{self.endpoint}: {action}: {message}")

    def get(self, prop, direction):
        value = getattr(self.lib, f"SoapySDRDevice_get{prop}")(self.device, direction, 0)
        self.check(self.lib.SoapySDRDevice_lastStatus(), f"read {prop}")
        return value

    def set(self, prop, direction, value):
        function = getattr(self.lib, f"SoapySDRDevice_set{prop}")
        extra = (None,) if prop == "Frequency" else ()
        self.check(function(self.device, direction, 0, value, *extra), f"set {prop}")

    def setting(self, direction, key):
        value = self.lib.SoapySDRDevice_readChannelSetting(self.device, direction, 0, key.encode())
        if not value:
            raise RuntimeError(f"Could not read QuadRF {key}: {self.error()}")
        try:
            return c.string_at(value).decode(errors="replace")
        finally:
            self.lib.SoapySDR_free(value)

    def set_setting(self, direction, key, value):
        self.check(
            self.lib.SoapySDRDevice_writeChannelSetting(self.device, direction, 0, key.encode(), value.encode()),
            f"set {key}",
        )

    @contextmanager
    def configured(self, direction, frequency, rate, gain):
        with ExitStack() as restore:
            if direction == TX:
                restore.callback(self.set_setting, direction, "follow_rx", self.setting(direction, "follow_rx"))
                self.set_setting(direction, "follow_rx", "false")
            for prop, value in (("Frequency", frequency), ("SampleRate", rate), ("Bandwidth", 5_000_000)):
                restore.callback(self.set, prop, direction, self.get(prop, direction))
                self.set(prop, direction, value)
            if direction == RX:
                restore.callback(self.set, "GainMode", direction, self.get("GainMode", direction))
                self.set("GainMode", direction, False)
                restore.callback(self.set_setting, direction, "autosteer", self.setting(direction, "autosteer"))
                self.set_setting(direction, "autosteer", "false")
            restore.callback(self.set, "Gain", direction, self.get("Gain", direction))
            self.set("Gain", direction, gain)
            yield self.get("SampleRate", direction)

    @contextmanager
    def stream(self, direction, channels):
        channel_array = (_S * len(channels))(*channels)
        args = {b"remote:prot": b"tcp", b"remote:format": b"CS8"}
        if direction == RX:
            # Four CS8 channels share each TCP record. Larger records amortize
            # the per-read cost without changing the radio's sample timeline.
            args[b"remote:mtu"] = b"32768"
        keys = (_C * len(args))(*args.keys())
        values = (_C * len(args))(*args.values())
        kwargs = _Kwargs(len(keys), keys, values)
        handle = self.lib.SoapySDRDevice_setupStream(
            self.device, direction, b"CS8", channel_array, len(channels), c.byref(kwargs),
        )
        if not handle:
            raise RuntimeError(f"Could not open QuadRF stream: {self.error()}")
        with ExitStack() as close:
            close.callback(self._close_stream, handle)
            self.check(self.lib.SoapySDRDevice_activateStream(self.device, handle, 0, 0, 0), "start stream")
            close.callback(self._stop_stream, handle)
            yield handle, max(1, min(65536, self.lib.SoapySDRDevice_getStreamMTU(self.device, handle)))

    def _stop_stream(self, handle):
        self.check(self.lib.SoapySDRDevice_deactivateStream(self.device, handle, 0, 0), "stop stream")

    def _close_stream(self, handle):
        self.check(self.lib.SoapySDRDevice_closeStream(self.device, handle), "close stream")

    def receive(self, handle, mtu, cancel):
        buffers = np.empty((4, mtu, 2), dtype=np.int8)
        pointers = (_P * 4)(*[lane.ctypes.data for lane in buffers])
        flags, timestamp = _I(), c.c_longlong()
        last = time.monotonic()
        while not cancel.is_set():
            flags.value = 0
            got = self.lib.SoapySDRDevice_readStream(
                self.device, handle, pointers, mtu, c.byref(flags), c.byref(timestamp), 200_000,
            )
            if got in (TIMEOUT, 0, OVERFLOW) and time.monotonic() - last > 3:
                raise TimeoutError("QuadRF sent no IQ samples for 3 seconds")
            if got in (TIMEOUT, 0):
                continue
            if got == OVERFLOW:
                yield None
                continue
            self.check(got, "read IQ")
            last = time.monotonic()
            block = buffers[:, :got].astype(np.float32).view(np.complex64)[..., 0]
            block *= np.float32(1 / 128)
            yield block

    def write(self, handle, mtu, iq, cancel):
        flags = _I()
        offset = 0
        last = time.monotonic()
        while offset < len(iq) and not cancel.is_set():
            view = iq[offset:offset + mtu]
            flags.value = 0
            sent = self.lib.SoapySDRDevice_writeStream(
                self.device, handle, (_P * 1)(view.ctypes.data), len(view), c.byref(flags), 0, 200_000,
            )
            if sent in (TIMEOUT, 0):
                if time.monotonic() - last > 2:
                    raise TimeoutError("QuadRF TX stopped accepting IQ samples")
                continue
            self.check(sent, "write IQ")
            offset += sent
            last = time.monotonic()
        return offset
