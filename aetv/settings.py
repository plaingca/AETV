"""Persisted ham-station settings. JSON in the user config directory.

Device pickers store stable endpoint IDs on Windows and names elsewhere,
never transient audio indices: moving a USB interface must not silently
select the wrong card.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .config import RELEASE_MODES
from .hfchannel import CHANNEL_PROFILES
from .kiwi import normalize_kiwi_host

CALLSIGN_RE = re.compile(r"^[A-Z0-9/]{1,8}$")
Q250_TX_BACKENDS = frozenset({"pluto", "quadrf"})
Q250_RX_SOURCES = frozenset({"pluto", "quadrf", "rtlsdr"})


def config_dir() -> Path:
    if os.name == "nt":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = root / "AETV"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_receive_dir() -> Path:
    path = Path.home() / "AETV" / "received"
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_callsign(text: str) -> str:
    token = text.strip().split()[0] if text.strip() else ""
    return re.sub(r"[^A-Z0-9/]", "", token.upper())[:8]


@dataclass
class StationSettings:
    callsign: str = "N0CALL"
    mode: str = "V8"
    checkpoint: str = ""
    torch_device: str = ""
    q250_audio_model: str = ""

    audio_input: str = ""
    audio_output: str = ""
    microphone_input: str = ""
    audio_playback_output: str = ""
    waveform_mode: str = "video"  # video | analog_av | q250_av
    av_video_power: float = 0.5
    av_microphone_mix: float = 0.5
    rx_audio_mode: str = "mono"  # mono | iq
    rx_iq_mapping: str = "iq_lr"  # iq_lr | iq_rl
    tx_audio_mode: str = "mono"  # mono | iq
    tx_iq_mapping: str = "iq_lr"  # iq_lr | iq_rl
    tx_level: float = 0.7
    rx_source: str = "soundcard"  # soundcard | flex | kiwi | pluto | rtlsdr | hackrf | quadrf
    tx_backend: str = "audio"  # audio | pluto | hackrf | quadrf
    sdr_frequency_mhz: float = 439.0
    pluto_uri: str = "ip:192.168.2.1"
    quadrf_rx_host: str = "quadrf.local"
    quadrf_tx_host: str = "quadrf.local"
    quadrf_rx_gain: float = 45.0
    quadrf_tx_gain: float = 0.0
    rtl_serial: str = "1001"
    hackrf_serial: str = ""  # empty selects the first available HackRF
    hackrf_tx_gain: int = 0
    hackrf_rx_lna_gain: int = 16
    hackrf_rx_vga_gain: int = 16
    pluto_tx_gain: float = -30.0
    pluto_rx_gain: float = 30.0
    rtl_rx_gain: float = 37.2
    sdr_rx_correction_hz: float = 0.0
    sdr_auto_correct: bool = True
    buffer_seconds: float = 90.0
    decode_every_s: float = 0.1

    kiwi_host: str = ""
    kiwi_password: str = ""
    kiwi_user: str = ""
    kiwi_dial_mhz: float = 7.088
    kiwi_lat: float = 49.26
    kiwi_lon: float = -123.11
    kiwi_max_km: float = 2500.0
    kiwi_auto_select: bool = False
    prop_candidate_frequencies_mhz: str = "3.588, 7.088, 14.088, 18.098, 21.088, 24.928, 28.088"
    ft8_probe_frequencies_mhz: str = "3.573, 7.074, 10.136, 14.074, 18.100, 21.074, 24.915, 28.074"
    prop_antenna_pattern: str = "unknown"  # unknown | dipole | directional
    prop_antenna_azimuth_deg: float = 0.0  # broadside for dipole, boresight otherwise
    prop_antenna_gain_dbi: float = 0.0

    cat_backend: str = "none"  # none | hamlib | flex | rts | dtr
    hamlib_model: int = 0
    hamlib_device: str = ""
    hamlib_baud: int = 0
    rigctld_host: str = "127.0.0.1"
    rigctld_port: int = 4532
    flex_host: str = ""
    flex_power: int = 5
    flex_native_audio: bool = True
    freq_mhz: float | None = None
    require_mode: str = "DIGU"
    serial_port: str = ""
    ptt_lead_s: float = 0.3
    ptt_tail_s: float = 0.3
    audio_only: bool = False

    camera_index: int = 0
    clip_paths: list[str] | None = None
    clip_bank: list[dict] | None = None
    gops: int = 10
    receive_dir: str = ""
    autosave: bool = True
    debug_capture: bool = True
    window_layout: str = "split"
    tx_channel_profile: str = "radio"  # radio | a CHANNEL_PROFILES key

    @property
    def rx_correction_limit_hz(self) -> int:
        return 125_000 if self.mode == "Q250" else 25_000

    def validate(self, *, radio_tx: bool = True, receive: bool = True) -> list[str]:
        """Validate shared settings and the hardware paths used by an action.

        Local channel loopbacks use neither the radio transmit path nor the
        configured receiver, so callers can skip those hardware-only checks.
        """
        problems: list[str] = []
        self.callsign = normalize_callsign(self.callsign) or "N0CALL"
        if not CALLSIGN_RE.match(self.callsign):
            problems.append("callsign must be 1-8 characters from A-Z, 0-9, /")
        if self.mode not in RELEASE_MODES:
            problems.append(f"mode {self.mode!r} is not a validated release mode")
        if not 0.05 <= self.tx_level <= 1.0:
            problems.append("TX level must be between 0.05 and 1.0")
        if self.waveform_mode not in {"video", "analog_av", "q250_av"}:
            problems.append(f"unknown waveform mode {self.waveform_mode!r}")
        if self.waveform_mode == "analog_av" and self.mode not in {"V8", "AC16"}:
            problems.append("A/V transport requires video mode V8 or AC16")
        if self.waveform_mode == "q250_av" and self.mode != "Q250":
            problems.append("Split-edge stereo audio requires Q250")
        if not 0.0 <= self.av_video_power <= 1.0:
            problems.append("A/V video power must be between 0 and 1")
        if not 0.0 <= self.av_microphone_mix <= 1.0:
            problems.append("microphone mix must be between 0 and 1")
        if self.tx_audio_mode not in {"mono", "iq"}:
            problems.append(f"unknown TX audio mode {self.tx_audio_mode!r}")
        if self.tx_iq_mapping not in {"iq_lr", "iq_rl"}:
            problems.append(f"unknown TX I/Q mapping {self.tx_iq_mapping!r}")
        if self.rx_audio_mode not in {"mono", "iq"}:
            problems.append(f"unknown RX audio mode {self.rx_audio_mode!r}")
        if self.rx_iq_mapping not in {"iq_lr", "iq_rl"}:
            problems.append(f"unknown RX I/Q mapping {self.rx_iq_mapping!r}")
        if self.gops < 1:
            problems.append("GOP count must be >= 1")
        if self.tx_channel_profile != "radio" and self.tx_channel_profile not in CHANNEL_PROFILES:
            problems.append(f"unknown TX channel profile {self.tx_channel_profile!r}")
        if self.cat_backend not in {"none", "hamlib", "rigctld", "flex", "rts", "dtr"}:
            problems.append(f"unknown CAT backend {self.cat_backend!r}")
        if self.rx_source not in {"soundcard", "flex", "kiwi", "pluto", "rtlsdr", "hackrf", "quadrf"}:
            problems.append(f"unknown receive source {self.rx_source!r}")
        if receive and self.rx_source == "kiwi":
            if not self.kiwi_host:
                problems.append("KiwiSDR host is empty")
            else:
                try:
                    self.kiwi_host = normalize_kiwi_host(self.kiwi_host)
                except ValueError as error:
                    problems.append(str(error))
        if self.mode == "AC16" and self.waveform_mode == "analog_av":
            if receive and self.rx_source in {"kiwi", "flex"}:
                problems.append("AC16 A/V requires a 20 kHz receive path: use SDR or a 48 kHz soundcard")
            if radio_tx and self.tx_backend == "audio" and self.cat_backend == "flex" and self.flex_native_audio:
                problems.append("AC16 A/V exceeds native Flex audio bandwidth; use SDR or a 48 kHz soundcard")
        if self.mode == "Q250":
            if radio_tx and self.tx_backend not in Q250_TX_BACKENDS:
                problems.append("Q250 transmit requires PlutoSDR or QuadRF")
            if receive and self.rx_source not in Q250_RX_SOURCES:
                problems.append("Q250 receive requires PlutoSDR, RTL-SDR or QuadRF")
        for active, host, gain, label in (
            (radio_tx and self.tx_backend == "quadrf", self.quadrf_tx_host, self.quadrf_tx_gain, "transmit"),
            (receive and self.rx_source == "quadrf", self.quadrf_rx_host, self.quadrf_rx_gain, "receive"),
        ):
            if not active:
                continue
            from .soapy_remote import validate_endpoint

            if self.mode != "Q250":
                problems.append("Select Q250 to use QuadRF")
            if not 4900.35 <= self.sdr_frequency_mhz <= 6000:
                problems.append("QuadRF frequency must be 4900.35–6000 MHz")
            try:
                validate_endpoint(host)
            except ValueError as error:
                problems.append(f"QuadRF {label}: {error}")
            if not 0 <= gain <= 63:
                problems.append(f"QuadRF {label} gain must be 0–63 dB")
        if self.prop_antenna_pattern not in {"unknown", "dipole", "directional"}:
            problems.append(f"unknown propagation antenna pattern {self.prop_antenna_pattern!r}")
        if radio_tx and self.tx_backend == "audio" and self.cat_backend == "flex" and not self.flex_host:
            problems.append("Flex host is empty")
        if radio_tx and self.tx_backend == "audio" and self.cat_backend == "hamlib" and self.hamlib_model <= 0:
            problems.append("Hamlib radio model is not selected")
        if receive and self.rx_source == "flex" and not self.flex_host:
            problems.append("Flex host is empty")
        if radio_tx and self.tx_backend == "audio" and self.cat_backend in {"rts", "dtr"} and not self.serial_port:
            problems.append("serial PTT port is empty")
        if self.tx_backend not in {"audio", "pluto", "hackrf", "quadrf"}:
            problems.append("unknown transmit backend")
        using_sdr = (radio_tx and self.tx_backend in {"pluto", "hackrf", "quadrf"}) or (receive and self.rx_source in {"pluto", "rtlsdr", "hackrf", "quadrf"})
        using_pluto = (radio_tx and self.tx_backend == "pluto") or (receive and self.rx_source == "pluto")
        if using_sdr:
            if using_pluto and not 70 <= self.sdr_frequency_mhz <= 6000:
                problems.append("Pluto frequency must be 70–6000 MHz")
            if using_pluto and not self.pluto_uri.strip():
                problems.append("Pluto URI is empty")
            if radio_tx and self.tx_backend == "pluto" and not -89.75 <= self.pluto_tx_gain <= 0:
                problems.append("Pluto TX gain must be −89.75 to 0 dB")
            if receive and ((self.rx_source == "pluto" and not 0 <= self.pluto_rx_gain <= 70)
                            or (self.rx_source == "rtlsdr" and not 0 <= self.rtl_rx_gain <= 49.6)):
                problems.append("SDR receive gain is outside hardware bounds")
            limit = self.rx_correction_limit_hz
            if not -limit <= self.sdr_rx_correction_hz <= limit:
                problems.append(f"RX frequency correction must be within ±{limit // 1000} kHz")
        if receive and self.rx_source == "rtlsdr":
            if not 24 <= self.sdr_frequency_mhz <= 1765:
                problems.append("RTL-SDR frequency must be 24–1765 MHz")
            if not self.rtl_serial.strip():
                problems.append("Select an RTL-SDR serial")
        if (radio_tx and self.tx_backend == "hackrf") or (receive and self.rx_source == "hackrf"):
            if not 1.1 <= self.sdr_frequency_mhz <= 5999.9:
                problems.append("HackRF frequency must be 1.1–5999.9 MHz (including LO offset)")
            if self.hackrf_serial.strip() and not re.fullmatch(r"[0-9a-fA-F]{1,32}", self.hackrf_serial.strip()):
                problems.append("HackRF serial must be up to 32 hexadecimal digits, or empty for the first device")
            if radio_tx and self.tx_backend == "hackrf" and self.hackrf_tx_gain not in range(48):
                problems.append("HackRF TX gain must be 0–47 dB in 1 dB steps")
            if receive and self.rx_source == "hackrf":
                if self.hackrf_rx_lna_gain not in range(0, 41, 8):
                    problems.append("HackRF RX LNA gain must be 0–40 dB in 8 dB steps")
                if self.hackrf_rx_vga_gain not in range(0, 63, 2):
                    problems.append("HackRF RX VGA gain must be 0–62 dB in 2 dB steps")
        return problems

    def receive_path(self) -> Path:
        return Path(self.receive_dir) if self.receive_dir else default_receive_dir()


def settings_path() -> Path:
    override = os.environ.get("AETV_SETTINGS_PATH")
    return Path(override) if override else config_dir() / "settings.json"


def effective_rx_source(
    rx_source: str, cat_backend: str, flex_native_audio: bool
) -> str:
    """Migrate only the historical soundcard default to native Flex audio."""
    if cat_backend == "flex" and flex_native_audio and rx_source == "soundcard":
        return "flex"
    return rx_source


def load_settings(path: Path | None = None) -> StationSettings:
    target = path or settings_path()
    if not target.is_file():
        settings = StationSettings()
        settings.receive_dir = str(default_receive_dir())
        return settings
    raw = json.loads(target.read_text(encoding="utf-8"))
    allowed = {item.name for item in fields(StationSettings)}
    clean = {key: value for key, value in raw.items() if key in allowed}
    settings = StationSettings(**clean)
    if settings.mode not in RELEASE_MODES:
        settings.mode = StationSettings.mode
    if settings.kiwi_host:
        try:
            settings.kiwi_host = normalize_kiwi_host(settings.kiwi_host)
        except ValueError:
            pass
    settings.rx_source = effective_rx_source(
        settings.rx_source, settings.cat_backend, settings.flex_native_audio
    )
    if not settings.receive_dir:
        settings.receive_dir = str(default_receive_dir())
    return settings


def save_settings(settings: StationSettings, path: Path | None = None) -> Path:
    target = path or settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(asdict(settings), indent=2) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(contents)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
