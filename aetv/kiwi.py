"""KiwiSDR public-list lookup and live USB audio / IQ capture.

AETV's HF SSB waveforms (`HF-SC22`, `V8`, `V9`, `V0`–`V5`) sit inside a
5.4 kHz USB passband, so KiwiSDR's standard USB audio stream (`SET mod=usb`)
delivers the passband directly at ~12 kHz real audio — half the bandwidth of
IQ mode and compatible with receivers that restrict IQ. Wideband modes
(`V6`, `V7`, `AC16`) exceed USB audio bandwidth and use complex IQ (`SET mod=iq`,
~12 kHz complex centred at dial + fcenter), resampling to the modem rate
before heterodyning back to audio.

Public receivers whose operators explicitly set `ext_api=0` in `/status` or
the directory disallow non-browser external clients; AETV respects that server
setting and reports it clearly. Receivers on legacy firmware (< v1.837) omit
`ext_api` entirely and remain usable.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import socket
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .audio_io import StreamResampler, resample_ratio

LIST_URL = "http://rx.linkfanel.net/kiwisdr_com.js"
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AETV/0.1"
SND_HEADER = 7
IQ_GPS_HEADER = 10

SND_FLAG_LPF = 0x01
SND_FLAG_ADC_OVFL = 0x02
SND_FLAG_NEW_FREQ = 0x04
SND_FLAG_STEREO = 0x08
SND_FLAG_COMPRESSED = 0x10
SND_FLAG_RESTART = 0x20
SND_FLAG_SQUELCH_UI = 0x40
SND_FLAG_LITTLE_ENDIAN = 0x80

USB_MAX_PASSBAND_HZ = 5400.0
_HANDSHAKE_TIMEOUT_S = 10.0
_STREAM_STALL_TIMEOUT_S = 12.0
_REDIRECT_TTL_S = 300.0
_PROXY_PROBE_SPACING_S = 0.35

_REDIRECT_LOCK = threading.Lock()
_REDIRECT_CACHE: dict[str, tuple[float, str]] = {}

_IMA_STEP_SIZE_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34,
    37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143,
    157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494,
    544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552,
    1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026,
    4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
    11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623,
    27086, 29794, 32767,
)
_IMA_INDEX_ADJUST_TABLE = (
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8,
)


def _is_kiwi_proxy_host(hostname: str) -> bool:
    host = str(hostname or "").strip().lower().rstrip(".")
    return (
        host == "proxy.kiwisdr.com"
        or host.endswith(".proxy.kiwisdr.com")
        or host == "proxy2.kiwisdr.com"
        or host.endswith(".proxy2.kiwisdr.com")
    )


def is_kiwi_proxy_host(host_or_url: str) -> bool:
    """Return True when ``host_or_url`` routes through KiwiSDR's shared proxy."""
    text = str(host_or_url or "").strip()
    if not text:
        return False
    candidate = text if "://" in text else f"//{text}"
    parsed = urllib.parse.urlsplit(candidate)
    return _is_kiwi_proxy_host(parsed.hostname or "")


def _format_host_port(hostname: str, port: int) -> str:
    display_host = f"[{hostname}]" if ":" in hostname else hostname
    return f"{display_host}:{port}"


def parse_kiwi_endpoint(value: str) -> tuple[str, str]:
    """Parse a KiwiSDR URL or host into ``(http_scheme, host:port)``."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("KiwiSDR address is empty")
    has_scheme = "://" in text
    candidate = text if has_scheme else f"//{text}"
    parsed = urllib.parse.urlsplit(candidate)
    raw_scheme = parsed.scheme.lower()
    if raw_scheme and raw_scheme not in {"http", "https", "ws", "wss"}:
        raise ValueError("KiwiSDR address must be an http, https, ws, or wss URL")
    host = parsed.hostname
    if not host:
        raise ValueError("KiwiSDR address must contain a hostname or IP address")
    try:
        explicit_port = parsed.port
    except ValueError as error:
        raise ValueError("KiwiSDR URL has an invalid port") from error
    if explicit_port is not None:
        if not 1 <= explicit_port <= 65535:
            raise ValueError("KiwiSDR port must be between 1 and 65535")
        port = explicit_port
        http_scheme = "https" if (raw_scheme in {"https", "wss"} or port == 443) else "http"
    elif raw_scheme in {"https", "wss"}:
        port = 443
        http_scheme = "https"
    elif raw_scheme in {"http", "ws"}:
        port = 8073 if _is_kiwi_proxy_host(host) else 80
        http_scheme = "http"
    else:
        port = 8073
        http_scheme = "http"
    return http_scheme, _format_host_port(host, port)


def normalize_kiwi_host(value: str) -> str:
    """Turn a pasted Kiwi URL or host into canonical ``host:port`` or ``https://...`` form."""
    text = str(value or "").strip()
    if not text:
        return ""
    http_scheme, host_port = parse_kiwi_endpoint(text)
    if http_scheme == "https":
        parsed = urllib.parse.urlsplit(f"//{host_port}")
        hostname = parsed.hostname or host_port
        display_host = f"[{hostname}]" if ":" in hostname else hostname
        if parsed.port == 443:
            return f"https://{display_host}"
        return f"https://{host_port}"
    return host_port


def _cache_redirect(source_key: str, resolved_url: str) -> None:
    if not source_key or not resolved_url:
        return
    with _REDIRECT_LOCK:
        _REDIRECT_CACHE[source_key] = (time.monotonic() + _REDIRECT_TTL_S, resolved_url)


def _lookup_redirect(source_key: str) -> str | None:
    now = time.monotonic()
    with _REDIRECT_LOCK:
        entry = _REDIRECT_CACHE.get(source_key)
        if entry is None:
            return None
        expires_at, target = entry
        if expires_at <= now:
            _REDIRECT_CACHE.pop(source_key, None)
            return None
        return target


def _clear_redirect_cache(source_key: str) -> None:
    with _REDIRECT_LOCK:
        _REDIRECT_CACHE.pop(source_key, None)


@dataclass
class KiwiReceiver:
    host: str
    name: str = ""
    loc: str = ""
    lat: float = 0.0
    lon: float = 0.0
    ext_api: int | None = None
    users: int = 0
    users_max: int = 0
    free: int = 0
    km: float | None = None
    mode: str = ""
    offline: str = "?"
    scheme: str = "http"
    antenna: str = ""
    bands: str = ""
    predicted_snr_db: float | None = None
    predicted_uncertainty_db: float | None = None
    success_probability: float | None = None
    prediction_engine: str = ""

    @property
    def is_proxy(self) -> bool:
        return is_kiwi_proxy_host(self.host)

    @property
    def usable(self) -> bool:
        return (self.ext_api is None or self.ext_api > 0) and self.free > 0 and self.offline == "no"

    def label(self) -> str:
        place = self.loc or self.name or self.host
        km = "" if self.km is None else f"  {self.km:.0f} km"
        return f"{self.host}  {place}{km}"


def great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(a)))


def fetch_public_list() -> str:
    """Fetch the canonical KiwiSDR directory.

    rx.linkfanel.net currently advertises IPv6 even where its IPv6 HTTP path
    may not answer. Prefer a resolved IPv4 address while retaining the
    canonical hostname in the Host header, then fall back to the ordinary URL.
    """
    parsed = urllib.parse.urlsplit(LIST_URL)
    headers = {"User-Agent": BROWSER_UA, "Connection": "close"}
    try:
        addresses = socket.getaddrinfo(
            parsed.hostname, parsed.port or 80, socket.AF_INET, socket.SOCK_STREAM
        )
        ipv4 = addresses[0][4][0]
        direct_url = urllib.parse.urlunsplit(
            (parsed.scheme, f"{ipv4}:{parsed.port}" if parsed.port else ipv4, parsed.path, parsed.query, "")
        )
        request = urllib.request.Request(direct_url, headers={**headers, "Host": parsed.netloc})
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.read().decode("utf-8", "replace")
    except Exception:
        request = urllib.request.Request(LIST_URL, headers=headers)
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.read().decode("utf-8", "replace")


def parse_hosts(blob: str) -> list[str]:
    hosts: set[str] = set()
    for match in re.finditer(r"(?:url|host)[=:]\s*\"?(?:http://)?([A-Za-z0-9_.\-]+:\d+)", blob):
        hosts.add(match.group(1))
    for match in re.finditer(r"http://([A-Za-z0-9_.\-]+:\d+)", blob):
        hosts.add(match.group(1))
    return sorted(hosts)


def _parse_optional_ext_api(raw_value: object) -> int | None:
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    return int(text)


def parse_directory(blob: str) -> list[KiwiReceiver]:
    """Parse the canonical Kiwi directory without contacting each SDR."""
    match = re.search(r"var\s+kiwisdr_com\s*=\s*(\[.*?\])\s*;", blob, re.DOTALL)
    if match:
        # The feed is JavaScript and currently includes a trailing array comma.
        payload = re.sub(r",(\s*)\]$", r"\1]", match.group(1))
        entries = json.loads(payload)
        found: dict[str, KiwiReceiver] = {}
        for entry in entries:
            gps = re.match(
                r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
                str(entry.get("gps", "")),
            )
            if not gps:
                continue
            lat, lon = float(gps.group(1)), float(gps.group(2))
            # Kiwi directory coordinates are operator-supplied. Impossible
            # values must not wrap through great-circle trig and masquerade as
            # plausible propagation paths.
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            try:
                raw_url = str(entry.get("url", ""))
                scheme, _ = parse_kiwi_endpoint(raw_url)
                host = normalize_kiwi_host(raw_url)
                users = int(entry.get("users", 99))
                users_max = int(entry.get("users_max", 0))
                ext_api = _parse_optional_ext_api(entry.get("ext_api"))
            except (TypeError, ValueError):
                continue
            found[host] = KiwiReceiver(
                host=host,
                name=str(entry.get("name", ""))[:60],
                loc=str(entry.get("loc", ""))[:40],
                lat=lat,
                lon=lon,
                ext_api=ext_api,
                users=users,
                users_max=users_max,
                free=max(0, users_max - users),
                mode=str(entry.get("mode", "")),
                offline=str(entry.get("offline", "?")),
                scheme=scheme,
                antenna=str(entry.get("antenna", ""))[:80],
                bands=str(entry.get("bands", ""))[:40],
            )
        return list(found.values())

    # Retain compatibility with saved responses from the former directory.
    match = re.search(r"var\s+receivers\s*=\s*(\[.*?\]);", blob, re.DOTALL)
    if not match:
        raise RuntimeError("Kiwi directory returned an unrecognized response")
    groups = json.loads(match.group(1))
    found: dict[str, KiwiReceiver] = {}
    for group in groups:
        coordinates = group.get("location", {}).get("coordinates", [])
        if len(coordinates) < 2:
            continue
        lon, lat = float(coordinates[0]), float(coordinates[1])
        for entry in group.get("receivers", []):
            if str(entry.get("type", "")).lower() != "kiwisdr":
                continue
            raw_url = str(entry.get("url", ""))
            try:
                scheme, _ = parse_kiwi_endpoint(raw_url)
                host = normalize_kiwi_host(raw_url)
            except ValueError:
                continue
            found[host] = KiwiReceiver(
                host=host,
                name=str(entry.get("label", ""))[:60],
                loc=str(group.get("label", ""))[:40],
                lat=lat,
                lon=lon,
                scheme=scheme,
            )
    return list(found.values())


def _fetch_status_url(url: str, timeout: float) -> tuple[str, str]:
    request = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        resolved_url = getattr(response, "geturl", lambda: url)()
        text = response.read().decode("utf-8", "replace")
    return resolved_url, text


def probe_receiver(host: str, timeout: float = 8.0) -> KiwiReceiver | None:
    """Query ``/status`` on a receiver, resolving proxy/HTTPS redirects."""
    canonical = normalize_kiwi_host(host)
    scheme, host_port = parse_kiwi_endpoint(canonical)
    cached_url = _lookup_redirect(canonical)
    urls_to_try: list[str] = []
    if cached_url:
        c_scheme, c_host_port = parse_kiwi_endpoint(cached_url)
        urls_to_try.append(f"{c_scheme}://{c_host_port}/status")
    primary_url = f"{scheme}://{host_port}/status"
    if primary_url not in urls_to_try:
        urls_to_try.append(primary_url)

    resolved_url = primary_url
    text = ""
    fetched = False
    for attempt_url in urls_to_try:
        try:
            resolved_url, text = _fetch_status_url(attempt_url, timeout)
            fetched = True
            break
        except urllib.error.HTTPError:
            if attempt_url == cached_url:
                _clear_redirect_cache(canonical)
                continue
            return None
        except Exception:
            if attempt_url == cached_url:
                _clear_redirect_cache(canonical)
                continue
            # A bare http://hostname in the directory defaults to port 80,
            # though some KiwiSDR hosts only expose port 8073 directly.
            parsed_attempt = urllib.parse.urlsplit(attempt_url)
            hostname = parsed_attempt.hostname or ""
            if (
                scheme == "http"
                and host_port.endswith(":80")
                and not _is_kiwi_proxy_host(hostname)
            ):
                try:
                    fallback_host = _format_host_port(hostname, 8073)
                    resolved_url, text = _fetch_status_url(
                        f"http://{fallback_host}/status", timeout
                    )
                    fetched = True
                    break
                except Exception:
                    return None
            return None
    if not fetched:
        return None

    fields: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            fields[key.strip()] = value.strip()

    gps_raw = fields.get("gps", "").strip()
    if gps_raw:
        gps = re.match(
            r"\(?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
            gps_raw,
        )
        if not gps:
            return None
        lat, lon = float(gps.group(1)), float(gps.group(2))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None
    else:
        lat, lon = 0.0, 0.0

    try:
        users = int(fields.get("users", "99"))
        users_max = int(fields.get("users_max", "0"))
        ext_api = _parse_optional_ext_api(fields.get("ext_api"))
        resolved_scheme, _ = parse_kiwi_endpoint(resolved_url)
        resolved_host = normalize_kiwi_host(resolved_url)
    except ValueError:
        return None

    if resolved_host != canonical:
        _cache_redirect(canonical, resolved_url)

    return KiwiReceiver(
        # Public proxy front doors redirect /status to the generation-specific
        # host that actually supports WebSocket upgrades, or to https:// reverse
        # proxies. Retain the resolved scheme and host for WebSocket connects.
        host=resolved_host,
        name=fields.get("name", "")[:60],
        loc=fields.get("loc", "")[:40],
        lat=lat,
        lon=lon,
        ext_api=ext_api,
        users=users,
        users_max=users_max,
        free=max(0, users_max - users),
        mode=fields.get("mode", ""),
        offline=fields.get("offline", "?"),
        scheme=resolved_scheme,
        antenna=fields.get("antenna", "")[:80],
        bands=fields.get("bands", "")[:40],
    )


def load_all_receivers(lat: float, lon: float) -> list[KiwiReceiver]:
    """Fetch and parse all directory receivers with great-circle distances."""
    blob = fetch_public_list()
    receivers = parse_directory(blob)
    for item in receivers:
        item.km = great_circle_km(lat, lon, item.lat, item.lon)
    receivers.sort(
        key=lambda item: (
            not item.usable,
            item.is_proxy,
            item.km if item.km is not None else 1e9,
        )
    )
    return receivers


async def _test_receiver_async(
    host: str,
    password: str,
    timeout: float,
) -> tuple[bool, str]:
    import websockets

    receiver = await asyncio.to_thread(probe_receiver, host, timeout)
    if receiver is not None and receiver.ext_api == 0 and not password:
        return False, "Browser-only receiver (ext_api=0)"
    if receiver is not None and receiver.offline != "no":
        return False, "Receiver reports offline"

    target_host = receiver.host if receiver is not None else normalize_kiwi_host(host)
    scheme, connection_host = parse_kiwi_endpoint(target_host)
    ws_scheme = "wss" if scheme == "https" else "ws"
    origin = f"{scheme}://{connection_host}"
    token = int(time.time() + os.getpid()) & 0xFFFFFFFF
    uri = f"{ws_scheme}://{connection_host}/kiwi/{token}/SND"
    auth_type = "prot" if password else "kiwi"
    auth_pw = urllib.parse.quote(password, safe="") if password else "#"

    try:
        async with websockets.connect(
            uri,
            origin=origin,
            user_agent_header=BROWSER_UA,
            open_timeout=timeout,
            close_timeout=1.5,
            max_size=2**20,
            ping_interval=None,
        ) as ws:
            await ws.send(f"SET auth t={auth_type} p={auth_pw}")
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, "Timed out waiting for sample_rate"
                frame = await asyncio.wait_for(ws.recv(), timeout=remaining)
                raw = frame.encode("utf-8", "replace") if isinstance(frame, str) else bytes(frame)
                if len(raw) < 3 or raw[:3] != b"MSG":
                    continue
                text = raw[4:].decode("utf-8", "replace") if len(raw) > 3 else ""
                too_busy = re.search(r"(?:^|\s)too_busy=(\d+)", text)
                if too_busy or "too busy" in text.lower():
                    limit = too_busy.group(1) if too_busy else "all"
                    return False, f"Slots full ({limit} in use)"
                down = re.search(r"(?:^|\s)down=(\S+)", text)
                if down and down.group(1) not in {"0", "no", "false"}:
                    return False, "Receiver down for maintenance"
                badp = re.search(r"(?:^|\s)badp=(\d+)", text)
                if badp and badp.group(1) != "0":
                    code = badp.group(1)
                    if code == "1":
                        return False, "Password required / channels busy"
                    if code == "5":
                        return False, "Only one connection per IP allowed"
                    return False, f"Rejected connection (badp={code})"
                redirect = re.search(r"(?:^|\s)redirect=(\S+)", text)
                if redirect:
                    target = urllib.parse.unquote(redirect.group(1))
                    return True, f"Redirects to {normalize_kiwi_host(target)}"
                sr = re.search(r"(?:^|\s)sample_rate=([0-9.]+)", text)
                if sr:
                    rate = float(sr.group(1))
                    slots = (
                        f" · {receiver.free}/{receiver.users_max} free"
                        if receiver is not None and receiver.users_max > 0
                        else ""
                    )
                    return True, f"Ready ({rate / 1000.0:.2f} kHz{slots})"
    except ConnectionRefusedError:
        if is_kiwi_proxy_host(target_host):
            return (
                False,
                "proxy.kiwisdr.com refused connection (proxy may be rate-limiting your IP); "
                "try a direct receiver",
            )
        return False, f"Connection refused by {connection_host}"
    except Exception as error:
        if isinstance(error, TimeoutError) or isinstance(error, asyncio.TimeoutError):
            return False, f"Connection timed out ({connection_host})"
        return False, str(error) or type(error).__name__


def check_receiver_connection(
    host: str,
    password: str = "",
    timeout: float = 5.0,
) -> tuple[bool, str]:
    """Run a single non-retrying WebSocket readiness test for ``host``."""
    canonical = normalize_kiwi_host(host)
    if not canonical:
        return False, "Receiver address is empty"
    return asyncio.run(_test_receiver_async(canonical, password or "", float(timeout)))


def find_receivers(
    lat: float,
    lon: float,
    max_km: float = 2500.0,
    timeout: float = 3.0,
    workers: int = 32,
    on_progress=None,
    max_probes: int = 0,
) -> list[KiwiReceiver]:
    """Return nearby entries from the canonical, live KiwiSDR directory.

    ``max_probes`` can request live status refreshes, but defaults to zero so
    discovery does not wait on dozens of unreachable receivers. Proxy targets
    are paced sequentially to avoid triggering proxy rate-limiting.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    blob = fetch_public_list()
    candidates = parse_directory(blob)
    for item in candidates:
        item.km = great_circle_km(lat, lon, item.lat, item.lon)
    nearby = sorted(
        (item for item in candidates if item.km <= max_km),
        key=lambda item: item.km,
    )
    probe_targets = nearby[:max_probes] if max_probes > 0 else []
    found = {item.host: item for item in nearby}

    direct_targets: list[KiwiReceiver] = []
    proxy_targets: list[KiwiReceiver] = []
    for item in probe_targets:
        parsed_hostname = urllib.parse.urlsplit(f"//{item.host}" if "://" not in item.host else item.host).hostname or ""
        if _is_kiwi_proxy_host(parsed_hostname):
            proxy_targets.append(item)
        else:
            direct_targets.append(item)

    done = 0
    total = len(probe_targets)

    def _record_probe(info: KiwiReceiver | None) -> None:
        nonlocal done
        done += 1
        if on_progress is not None:
            on_progress(done, total, info)
        if info is not None:
            info.km = great_circle_km(lat, lon, info.lat, info.lon)
            if info.km <= max_km:
                found[info.host] = info

    if direct_targets:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(probe_receiver, item.host, timeout): item for item in direct_targets}
            for future in as_completed(futures):
                _record_probe(future.result())

    for idx, item in enumerate(proxy_targets):
        if idx > 0:
            time.sleep(_PROXY_PROBE_SPACING_S)
        _record_probe(probe_receiver(item.host, timeout))

    result = list(found.values())
    result.sort(key=lambda item: (not item.usable, item.km if item.km is not None else 1e9))
    return result


def kiwi_center_khz(dial_mhz: float, fcenter_hz: float) -> float:
    """IQ centre that places `fcenter_hz` USB audio at DC."""
    return dial_mhz * 1000.0 + fcenter_hz / 1000.0


def iq_to_passband(
    iq: np.ndarray,
    src_rate: int,
    dst_rate: int,
    offset_hz: float,
    phase: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Resample complex IQ, mix by `-offset_hz`, return (real audio, next phase).

    `offset_hz` is `(dial_hz - center_hz)`. For a Kiwi centred on the
    AETV band middle that is `-fcenter`.
    """
    iq = np.asarray(iq)
    if iq.size == 0:
        return np.zeros(0, dtype=np.float32), phase
    if src_rate != dst_rate:
        from scipy.signal import resample_poly

        up, down = resample_ratio(src_rate, dst_rate)
        iq = resample_poly(iq.real, up, down) + 1j * resample_poly(iq.imag, up, down)
    n = np.arange(len(iq), dtype=np.float64)
    increment = 2.0 * math.pi * offset_hz / dst_rate
    phases = phase + increment * n
    audio = np.real(iq * np.exp(-1j * phases)).astype(np.float32)
    next_phase = float((phase + increment * len(iq)) % (2.0 * math.pi))
    return audio, next_phase


class _FractionalResampler:
    """Small streaming rate correction using continuous linear interpolation.

    The preceding polyphase stage does the anti-alias filtering and nearly all
    of the rate conversion. This stage only corrects the Kiwi's fractional
    crystal-rate error (normally tens of ppm). Linear interpolation avoids
    multi-second FIR buffering; its band-edge loss is tracked by the pilots.
    """

    def __init__(self, src_rate: float, dst_rate: float):
        self.step = float(src_rate) / float(dst_rate)
        self._buf = np.zeros(0, dtype=np.float64)
        self._pos = 0.0

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate(
            [self._buf, np.asarray(chunk, dtype=np.float64).reshape(-1)]
        )
        available = (len(self._buf) - 1) - self._pos
        count = int(math.ceil(available / self.step)) if available > 0 else 0
        if count <= 0:
            return np.zeros(0, dtype=np.float64)
        positions = self._pos + self.step * np.arange(count, dtype=np.float64)
        positions = positions[positions < len(self._buf) - 1]
        if positions.size == 0:
            return np.zeros(0, dtype=np.float64)
        indices = np.arange(len(self._buf), dtype=np.float64)
        output = np.interp(positions, indices, self._buf)
        next_pos = float(positions[-1] + self.step)
        consumed = min(int(math.floor(next_pos)), len(self._buf) - 1)
        self._buf = self._buf[consumed:]
        self._pos = next_pos - consumed
        return output


class _StreamingChannelResampler:
    """Coarse polyphase + fine fractional resampler for one real sample stream."""

    def __init__(self, src_rate: float, dst_rate: int):
        self.src_rate = float(src_rate)
        self.dst_rate = int(dst_rate)
        if not math.isclose(self.src_rate, self.dst_rate):
            # Keep the expensive filtered ratio deliberately small. A second,
            # fractional stage removes the remaining clock error using the
            # exact rate advertised by this particular KiwiSDR.
            coarse = Fraction(self.dst_rate / self.src_rate).limit_denominator(64)
            up, down = coarse.numerator, coarse.denominator
            self._coarse: StreamResampler | None = StreamResampler(up, down)
            coarse_rate = self.src_rate * up / down
            self._fine: _FractionalResampler | None = (
                _FractionalResampler(coarse_rate, self.dst_rate)
                if not math.isclose(coarse_rate, self.dst_rate, rel_tol=1e-10)
                else None
            )
        else:
            self._coarse = None
            self._fine = None

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        out = np.asarray(samples, dtype=np.float64)
        if self._coarse is not None:
            out = self._coarse(out)
            if self._fine is not None:
                out = self._fine(out)
        return out


class AudioToPassband:
    """Streaming real audio resampler matching KiwiSDR's exact crystal clock."""

    def __init__(self, src_rate: float, dst_rate: int):
        self.src_rate = float(src_rate)
        self.dst_rate = int(dst_rate)
        self._resampler = _StreamingChannelResampler(self.src_rate, self.dst_rate)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        mono = np.asarray(audio)
        if mono.size == 0:
            return np.zeros(0, dtype=np.float32)
        return self._resampler(mono).astype(np.float32)


class IqToPassband:
    """Streaming version of `iq_to_passband` with continuous phase and FIR state."""

    def __init__(self, src_rate: float, dst_rate: int, offset_hz: float):
        self.src_rate = float(src_rate)
        self.dst_rate = int(dst_rate)
        self.offset_hz = float(offset_hz)
        self.phase = 0.0
        self._i = _StreamingChannelResampler(self.src_rate, self.dst_rate)
        self._q = _StreamingChannelResampler(self.src_rate, self.dst_rate)

    def __call__(self, iq: np.ndarray) -> np.ndarray:
        iq = np.asarray(iq)
        if iq.size == 0:
            return np.zeros(0, dtype=np.float32)
        i = self._i(iq.real)
        q = self._q(iq.imag)
        if len(i) == 0:
            return np.zeros(0, dtype=np.float32)
        increment = 2.0 * math.pi * self.offset_hz / self.dst_rate
        n = np.arange(len(i), dtype=np.float64)
        phases = self.phase + increment * n
        self.phase = float((self.phase + increment * len(i)) % (2.0 * math.pi))
        return np.real((i + 1j * q) * np.exp(-1j * phases)).astype(np.float32)


class ImaAdpcmDecoder:
    """KiwiSDR / OpenWebRX stateful IMA-ADPCM nibble decoder."""

    def __init__(self) -> None:
        self.index = 0
        self.prev = 0

    def reset(self) -> None:
        self.index = 0
        self.prev = 0

    def _decode_nibble(self, code: int) -> int:
        step = _IMA_STEP_SIZE_TABLE[self.index]
        next_idx = self.index + _IMA_INDEX_ADJUST_TABLE[code]
        self.index = 0 if next_idx < 0 else (88 if next_idx > 88 else next_idx)
        diff = step >> 3
        if code & 1:
            diff += step >> 2
        if code & 2:
            diff += step >> 1
        if code & 4:
            diff += step
        if code & 8:
            diff = -diff
        sample = self.prev + diff
        if sample < -32768:
            sample = -32768
        elif sample > 32767:
            sample = 32767
        self.prev = sample
        return sample

    def decode(self, payload: bytes) -> np.ndarray:
        if not payload:
            return np.zeros(0, dtype=np.float32)
        out = np.empty(len(payload) * 2, dtype=np.float32)
        decode_nibble = self._decode_nibble
        pos = 0
        for byte in payload:
            out[pos] = decode_nibble(byte & 0x0F) / 32768.0
            out[pos + 1] = decode_nibble((byte >> 4) & 0x0F) / 32768.0
            pos += 2
        return out


def _decode_snd_iq(payload: bytes, little_endian: bool = False) -> np.ndarray:
    """Kiwi SND IQ body after the 10-byte GNSS header, as complex64."""
    if len(payload) < 4 or len(payload) % 2 != 0:
        return np.zeros(0, dtype=np.complex64)
    dtype = "<i2" if little_endian else ">i2"
    samples = np.frombuffer(payload, dtype=dtype).astype(np.float32) / 32768.0
    if samples.size >= 2 and samples.size % 2 == 0:
        return samples[0::2] + 1j * samples[1::2]
    return np.zeros(0, dtype=np.complex64)


def _decode_snd_audio(
    payload: bytes,
    *,
    compressed: bool = False,
    little_endian: bool = False,
    adpcm: ImaAdpcmDecoder | None = None,
) -> np.ndarray:
    """Decode Kiwi mono SND audio payload into float32 in [-1, 1)."""
    if not payload:
        return np.zeros(0, dtype=np.float32)
    if compressed:
        decoder = adpcm if adpcm is not None else ImaAdpcmDecoder()
        return decoder.decode(payload)
    if len(payload) < 2 or len(payload) % 2 != 0:
        return np.zeros(0, dtype=np.float32)
    dtype = "<i2" if little_endian else ">i2"
    return np.frombuffer(payload, dtype=dtype).astype(np.float32) / 32768.0


@dataclass
class KiwiStatus:
    connected: bool = False
    host: str = ""
    sample_rate: float = 12000.0
    rssi_db: float = float("nan")
    message: str = ""
    mode: str = ""
    compressed: bool = False
    manual_gain_db: int = 50


class KiwiExternalApiDisabled(RuntimeError):
    """The receiver permits browser listening but no external API clients."""


class KiwiPermanentError(RuntimeError):
    """Receiver refused connection for a non-transient policy or auth reason."""


class _KiwiRedirect(RuntimeError):
    """Internal control signal carrying the server's redirect target URL."""

    def __init__(self, target_url: str):
        super().__init__(target_url)
        self.target_url = target_url


class KiwiCapture:
    """Background USB-audio or IQ capture into a passband ring buffer."""

    def __init__(
        self,
        host: str,
        dial_mhz: float,
        fcenter_hz: float,
        dst_rate: int,
        ring,
        user: str = "aetv",
        password: str = "",
        on_status=None,
        on_error=None,
        on_discontinuity=None,
        on_iq=None,
        passband_hz: tuple[float, float] | None = None,
        capture_mode: str = "auto",
    ):
        self.host = normalize_kiwi_host(host)
        self.dial_mhz = float(dial_mhz)
        self.fcenter_hz = float(fcenter_hz)
        self.dst_rate = int(dst_rate)
        self.ring = ring
        self.user = user or "aetv"
        self.password = password or ""
        self.passband_hz = (
            (float(passband_hz[0]), float(passband_hz[1]))
            if passband_hz is not None
            else None
        )
        mode_choice = str(capture_mode or "auto").strip().lower()
        if mode_choice not in {"auto", "usb", "iq"}:
            raise ValueError(f"Unsupported Kiwi capture mode: {capture_mode}")
        self.capture_mode = mode_choice
        self._on_status = on_status or (lambda status: None)
        self._on_error = on_error or (lambda msg: None)
        self._on_discontinuity = on_discontinuity or (lambda: None)
        self._on_iq = on_iq or (lambda _iq, _rate, _sequence: None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._retry_delay = 2.0
        self._man_gain = 50
        self.status = KiwiStatus(host=self.host, manual_gain_db=self._man_gain)

    @property
    def center_khz(self) -> float:
        return kiwi_center_khz(self.dial_mhz, self.fcenter_hz)

    @property
    def use_usb(self) -> bool:
        if self.capture_mode == "usb":
            return True
        if self.capture_mode == "iq":
            return False
        return (
            self.passband_hz is not None
            and self.passband_hz[1] <= USB_MAX_PASSBAND_HZ
        )

    @property
    def usb_cutoffs(self) -> tuple[int, int]:
        if self.passband_hz is None:
            return (100, 3000)
        low_cut = max(50, int(math.floor(self.passband_hz[0] - 200.0)))
        high_cut = min(5600, int(math.ceil(self.passband_hz[1] + 250.0)))
        return (low_cut, max(low_cut + 300, high_cut))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="kiwi-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=4.0)
        self._thread = None
        self.status.connected = False

    def _next_backoff(self, floor: float = 2.0) -> float:
        return min(30.0, max(floor, self._retry_delay * 2.0))

    def _run(self) -> None:
        while not self._stop.is_set():
            self._session_had_samples = False
            session_start = time.monotonic()
            try:
                asyncio.run(self._session())
            except Exception as error:
                self.status.connected = False
                self.status.message = str(error)
                if isinstance(error, (KiwiExternalApiDisabled, KiwiPermanentError)):
                    self._retry_delay = 30.0
                elif (time.monotonic() - session_start) >= 10.0 and self._session_had_samples:
                    self._retry_delay = 2.0
                else:
                    self._retry_delay = self._next_backoff(floor=2.0)
                self._on_error(f"Kiwi {self.host}: {error}")
                self._on_status(self.status)
            finally:
                if self._session_had_samples and not self._stop.is_set():
                    self._on_discontinuity()
            if self._stop.wait(self._retry_delay):
                break

    async def _session(self) -> None:
        try:
            import websockets
            import websockets.exceptions as ws_exc
        except ImportError as error:
            raise RuntimeError("websockets is required for KiwiSDR receive") from error

        # Emit immediate connection progress so UI never appears stuck during probe.
        self.status.message = f"Connecting to {self.host}…"
        self._on_status(self.status)

        # Check explicit operator access policy via /status without triggering
        # unnecessary reconnect loops when an operator explicitly set ext_api=0.
        # Legacy firmware (< v1.837) omits ext_api and yields ext_api=None (usable).
        receiver = await asyncio.to_thread(probe_receiver, self.host, 5.0)
        if receiver is not None and receiver.ext_api == 0 and not self.password:
            raise KiwiExternalApiDisabled(
                "external API is disabled by receiver operator (ext_api=0); "
                "choose an API-enabled Kiwi or enter an operator password"
            )
        target_host = receiver.host if receiver is not None else self.host

        for redirect_hop in range(2):
            scheme, connection_host = parse_kiwi_endpoint(target_host)
            self.status.host = target_host
            ws_scheme = "wss" if scheme == "https" else "ws"

            token = int(time.time() + os.getpid()) & 0xFFFFFFFF
            paths = [
                f"{ws_scheme}://{connection_host}/kiwi/{token}/SND",
                f"{ws_scheme}://{connection_host}/{token}/SND",
                f"{ws_scheme}://{connection_host}/ws/kiwi/{int(time.time() * 1000)}/SND",
            ]
            first_error = None
            try:
                for uri in paths:
                    self.status.connected = False
                    try:
                        await self._session_uri(websockets, uri)
                        return
                    except _KiwiRedirect:
                        raise
                    except (KiwiExternalApiDisabled, KiwiPermanentError):
                        raise
                    except ConnectionRefusedError as error:
                        if _is_kiwi_proxy_host(urllib.parse.urlsplit(f"//{connection_host}").hostname or ""):
                            raise ConnectionRefusedError(
                                "proxy.kiwisdr.com refused connection (proxy may be "
                                "rate-limiting your IP or offline); pick a direct "
                                "non-proxy receiver on the map"
                            ) from error
                        raise
                    except Exception as error:
                        if self.status.connected:
                            raise
                        # Only fall back to alternate WebSocket URL paths when
                        # the endpoint rejected the HTTP/WS upgrade path itself.
                        is_path_rejection = isinstance(
                            error, (ws_exc.InvalidHandshake, ws_exc.ConnectionClosed)
                        )
                        if isinstance(error, (TimeoutError, OSError)):
                            is_path_rejection = False
                        first_error = first_error or error
                        if not is_path_rejection:
                            raise first_error
                if first_error is not None:
                    _clear_redirect_cache(self.host)
                    raise first_error
            except _KiwiRedirect as redirect:
                if redirect_hop >= 1:
                    raise RuntimeError(f"receiver redirected too many times ({redirect.target_url})")
                resolved = normalize_kiwi_host(redirect.target_url)
                _cache_redirect(self.host, redirect.target_url)
                target_host = resolved

    async def _session_uri(self, websockets, uri: str) -> None:
        import websockets.exceptions as ws_exc

        parsed_uri = urllib.parse.urlsplit(uri)
        origin_scheme = "https" if parsed_uri.scheme == "wss" else "http"
        origin = f"{origin_scheme}://{parsed_uri.netloc}"

        converter = None
        kiwi_rate = 12000.0
        last_sequence = None
        adpcm = ImaAdpcmDecoder()
        handshake_deadline = time.monotonic() + _HANDSHAKE_TIMEOUT_S
        last_snd_at = time.monotonic()
        self._man_gain = 50
        self.status.manual_gain_db = self._man_gain
        self.status.compressed = False
        compression_resent = False
        level_peak = 0.0
        level_window_start = time.monotonic()
        last_gain_adjust = 0.0
        gain_adjustments = 0

        async with websockets.connect(
            uri,
            origin=origin,
            user_agent_header=BROWSER_UA,
            open_timeout=10,
            close_timeout=2,
            max_size=2**22,
            ping_interval=None,
        ) as ws:
            auth_type = "prot" if self.password else "kiwi"
            auth_pw = urllib.parse.quote(self.password, safe="") if self.password else "#"
            await ws.send(f"SET auth t={auth_type} p={auth_pw}")
            keepalive = asyncio.create_task(self._keepalive(ws))
            try:
                while not self._stop.is_set():
                    now = time.monotonic()
                    if converter is None and now >= handshake_deadline:
                        raise TimeoutError("Kiwi handshake timed out waiting for sample_rate")
                    if converter is not None and (now - last_snd_at) >= _STREAM_STALL_TIMEOUT_S:
                        raise TimeoutError("Kiwi audio stream stalled")
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    except asyncio.TimeoutError:
                        continue
                    except ws_exc.ConnectionClosed:
                        if converter is None:
                            raise
                        return

                    if isinstance(message, str):
                        raw = message.encode("utf-8", "replace")
                    else:
                        raw = bytes(message)
                    if len(raw) < 3:
                        continue
                    tag, body = raw[:3], raw[3:]
                    if tag == b"MSG":
                        text = body[1:].decode("utf-8", "replace") if body else ""
                        action = self._handle_msg(text)
                        if action == "too_busy":
                            return
                        audio_rate = re.search(r"(?:^|\s)audio_rate=([0-9.]+)", text)
                        if audio_rate:
                            await ws.send(
                                f"SET AR OK in={int(round(float(audio_rate.group(1))))} out=44100"
                            )
                        match = re.search(r"(?:^|\s)sample_rate=([0-9.]+)", text)
                        if match and converter is None:
                            kiwi_rate = float(match.group(1))
                            await self._tune(ws, kiwi_rate)
                            converter = self._make_converter(kiwi_rate, usb=self.use_usb)
                            self.status.connected = True
                            self.status.mode = "usb" if self.use_usb else "iq"
                            self._retry_delay = 2.0
                            self.status.sample_rate = float(kiwi_rate)
                            self.status.message = self._tuned_message(compressed=False)
                            last_snd_at = time.monotonic()
                            level_window_start = last_snd_at
                            self._on_status(self.status)
                        continue

                    if tag != b"SND" or converter is None or len(body) <= SND_HEADER:
                        continue
                    last_snd_at = time.monotonic()
                    flags = body[0]
                    sequence = struct.unpack_from("<I", body, 1)[0]
                    is_stereo = bool(flags & SND_FLAG_STEREO)
                    is_compressed = bool(flags & SND_FLAG_COMPRESSED)
                    prev_compressed = self.status.compressed
                    self.status.compressed = is_compressed
                    if not is_stereo and is_compressed:
                        if not compression_resent:
                            await ws.send("SET compression=0")
                            compression_resent = True
                        if not prev_compressed:
                            self.status.message = self._tuned_message(compressed=True)
                            self._on_status(self.status)
                    elif prev_compressed and not is_compressed:
                        self.status.message = self._tuned_message(compressed=False)
                        self._on_status(self.status)
                    if last_sequence is not None and sequence != ((last_sequence + 1) & 0xFFFFFFFF):
                        # TCP preserves packets, so a sequence jump means the Kiwi
                        # dropped samples. Reset decoder state and notify modem.
                        self._on_discontinuity()
                        adpcm.reset()
                        converter = self._make_converter(kiwi_rate, usb=not is_stereo)
                    if flags & (SND_FLAG_NEW_FREQ | SND_FLAG_RESTART):
                        adpcm.reset()
                    last_sequence = sequence
                    smeter = struct.unpack_from(">H", body, 5)[0]
                    self.status.rssi_db = smeter / 10.0 - 127.0
                    payload = body[SND_HEADER:]

                    audio = np.zeros(0, dtype=np.float32)
                    if is_stereo:
                        if len(payload) <= IQ_GPS_HEADER:
                            continue
                        iq = _decode_snd_iq(
                            payload[IQ_GPS_HEADER:],
                            little_endian=bool(flags & SND_FLAG_LITTLE_ENDIAN),
                        )
                        if iq.size:
                            self._on_iq(iq, kiwi_rate, sequence)
                            if not isinstance(converter, IqToPassband):
                                converter = self._make_converter(kiwi_rate, usb=False)
                            audio = converter(iq)
                            if audio.size:
                                self.ring.write(audio)
                                self._session_had_samples = True
                    else:
                        mono = _decode_snd_audio(
                            payload,
                            compressed=is_compressed,
                            little_endian=bool(flags & SND_FLAG_LITTLE_ENDIAN),
                            adpcm=adpcm,
                        )
                        if mono.size:
                            if not isinstance(converter, AudioToPassband):
                                converter = self._make_converter(kiwi_rate, usb=True)
                            audio = converter(mono)
                            if audio.size:
                                self.ring.write(audio)
                                self._session_had_samples = True

                    if audio.size:
                        chunk_peak = float(np.max(np.abs(audio)))
                        if chunk_peak > level_peak:
                            level_peak = chunk_peak
                    adc_ovfl = bool(flags & SND_FLAG_ADC_OVFL)
                    now_gain = last_snd_at
                    if (
                        gain_adjustments < 3
                        and (now_gain - level_window_start) >= 2.0
                        and (now_gain - last_gain_adjust) >= 4.0
                    ):
                        new_gain = self._man_gain
                        if (level_peak > 0.90 or adc_ovfl) and self._man_gain > 20:
                            new_gain = max(20, self._man_gain - 15)
                        elif 0.0 < level_peak < 0.004 and self._man_gain < 80:
                            new_gain = min(80, self._man_gain + 15)
                        level_peak = 0.0
                        level_window_start = now_gain
                        if new_gain != self._man_gain:
                            self._man_gain = new_gain
                            gain_adjustments += 1
                            last_gain_adjust = now_gain
                            self.status.manual_gain_db = self._man_gain
                            await ws.send(
                                f"SET agc=0 hang=0 thresh=-100 slope=6 decay=1000 manGain={self._man_gain}"
                            )
                            self.status.message = self._tuned_message(compressed=self.status.compressed)
                            self._on_status(self.status)
            finally:
                keepalive.cancel()
                await asyncio.gather(keepalive, return_exceptions=True)

    def _tuned_message(self, *, compressed: bool) -> str:
        codec_tag = "ADPCM" if compressed else "PCM"
        if self.use_usb:
            low_cut, high_cut = self.usb_cutoffs
            return (
                f"Kiwi tuned USB ({codec_tag}): dial {self.dial_mhz:.6f} MHz · "
                f"{low_cut}–{high_cut} Hz"
            )
        return (
            f"Kiwi tuned IQ ({codec_tag}): TX dial {self.dial_mhz:.6f} MHz · "
            f"IQ center {self.center_khz:.3f} kHz"
        )

    def _make_converter(self, kiwi_rate: float, *, usb: bool):
        if usb:
            return AudioToPassband(kiwi_rate, self.dst_rate)
        return IqToPassband(
            kiwi_rate,
            self.dst_rate,
            offset_hz=self.dial_mhz * 1e6 - self.center_khz * 1e3,
        )

    async def _keepalive(self, ws) -> None:
        """Keep a Kiwi allocation alive independently of SND packet flow."""
        while not self._stop.is_set():
            await asyncio.sleep(1.0)
            await ws.send("SET keepalive")

    async def _tune(self, ws, kiwi_rate: float) -> None:
        await ws.send(f"SET AR OK in={int(round(kiwi_rate))} out=44100")
        await ws.send("SET squelch=0 max=0")
        await ws.send("SET genattn=0")
        await ws.send("SET gen=0 mix=-1")
        await ws.send("SET de_emp=0")
        # Request uncompressed 16-bit PCM before and after mode selection so
        # even the very first SND packet arrives uncompressed.
        await ws.send("SET compression=0")
        if self.use_usb:
            low_cut, high_cut = self.usb_cutoffs
            await ws.send(
                f"SET mod=usb low_cut={low_cut} high_cut={high_cut} "
                f"freq={self.dial_mhz * 1000.0:.3f}"
            )
        else:
            center = self.center_khz
            await ws.send(
                f"SET mod=iq low_cut=-5500 high_cut=5500 freq={center:.3f}"
            )
        # Retain linear modem amplitude envelope by disabling AGC and ADPCM.
        await ws.send(
            f"SET agc=0 hang=0 thresh=-100 slope=6 decay=1000 manGain={self._man_gain}"
        )
        await ws.send("SET compression=0")
        await ws.send(f"SET ident_user={urllib.parse.quote(self.user, safe='')}")
        await ws.send("SET keepalive")

    def _handle_msg(self, message: str) -> str | None:
        redirect = re.search(r"(?:^|\s)redirect=(\S+)", message)
        if redirect:
            raise _KiwiRedirect(urllib.parse.unquote(redirect.group(1)))

        down = re.search(r"(?:^|\s)down=(\S+)", message)
        if down and down.group(1) not in {"0", "no", "false"}:
            raise KiwiPermanentError("receiver is currently down for maintenance")

        if "too_busy" in message or "too busy" in message.lower():
            self.status.connected = False
            limit = re.search(r"(?:^|\s)too_busy=(\d+)", message)
            limit_text = limit.group(1) if limit else "configured"
            self._retry_delay = self._next_backoff(floor=8.0)
            self.status.message = (
                f"receiver slots full (limit {limit_text}); "
                f"retrying in {self._retry_delay:.0f} s or choose another Kiwi"
            )
            self._on_status(self.status)
            return "too_busy"

        badp = re.search(r"(?:^|\s)badp=(\d+)", message)
        if badp:
            code = badp.group(1)
            if code == "0":
                return None
            if code == "1":
                raise KiwiPermanentError(
                    "password required or invalid password (or all public channels busy)"
                )
            if code == "2":
                raise RuntimeError("receiver still initializing network address; retrying")
            if code in {"3", "4", "7"}:
                raise KiwiPermanentError(f"receiver rejected authentication (badp={code})")
            if code == "5":
                self._retry_delay = max(10.0, self._retry_delay)
                raise RuntimeError(
                    "receiver allows only one connection per IP; close any open Kiwi browser tab"
                )
            if code == "6":
                self._retry_delay = 30.0
                raise RuntimeError("receiver database update in progress; retrying later")
            raise RuntimeError(f"receiver rejected connection (badp={code})")

        if "password" in message.lower():
            self.status.message = message.strip()[:160]
            self._on_status(self.status)
        return None


def receivers_to_json(receivers: list[KiwiReceiver]) -> str:
    return json.dumps([item.__dict__ for item in receivers], indent=2) + "\n"
