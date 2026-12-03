#!/usr/bin/env python3
"""End-to-end 5.800 GHz Over-The-Air (OTA) Video Transmission: PlutoSDR -> ScaleRF QuadRF.

Transmits 30 seconds (480 frames = 120 GOPs @ 512x288, 16 fps) of `H3-QuadRF-250k`
DFT-s-OFDM baseband IQ (BAND_Q250, 256 kSps, 192.7 kHz OBW99) from a local ADALM-Pluto
Rev.C (5.8 GHz AD9364 unlocked) to a live ScaleRF QuadRF phased-array receiver (`driver=mipi`,
4 coherent RX chains), performs clock-drift recovery + 4-channel spatial-whitened MRC beamforming,
demodulates and decodes both 4-ch beamformed and best 1-ch streams, and saves JSON/MP4/PNG reports.
Use --tracking-pilot to add a continuous upper-guard reference for within-GOP carrier tracking.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import fft, ndimage, signal
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aetv.quadrf_h3_jscc import QUADRF_H3_FPS, QUADRF_H3_GOP_FRAMES, QuadRFH3Codec
from aetv.quadrf_phy import (
    QUADRF_ACTIVE_BINS,
    QUADRF_FS,
    QUADRF_GOP_SAMPLES,
    QUADRF_NFFT,
    QUADRF_NCP,
    QUADRF_NSYM,
    QUADRF_PREAMBLE_SYMS,
    QUADRF_TOTAL_SYMS,
    _LAYOUT,
    _get_tensors,
    demodulate_quadrf_gop,
    modulate_quadrf_gop,
)
from aetv.beacon import MAX_FRAME_COUNTER
from aetv.quadrf_sync import (
    QUADRF_ACQUISITION_WORD,
    QuadRFBeaconError,
    QuadRFLockError,
    acquire_quadrf_bookends,
    acquire_quadrf_timing,
    add_quadrf_beacons,
    decode_quadrf_beacons,
    estimate_quadrf_inband_snr,
)
from aetv.sdr import open_pluto, stop_pluto_tx
try:
    from scripts.eval_quadrf_h3 import decode_ffmpeg_segment, load_quadrf_h3_from_ckpt
    from scripts.prepare_v9_eval import compute_multigop_metrics
    from scripts.rife_compare_v8_vs_v9 import DEFAULT_SOURCE_VID, psnr_np, put_banner
except ImportError:  # Optional research eval helpers when running standalone OTA tools
    decode_ffmpeg_segment = load_quadrf_h3_from_ckpt = compute_multigop_metrics = None  # type: ignore[assignment]
    DEFAULT_SOURCE_VID = psnr_np = put_banner = None  # type: ignore[assignment]

DEFAULT_CKPT = Path("/pool0/aetv_quadrf/runs/h3_quadrf_250k_v2/best.pt")
DEFAULT_OUT = Path("/pool0/aetv_quadrf/ota_rick_30s")
DEFAULT_PLUTO_URI = "ip:192.168.2.1"
DEFAULT_QUADRF_HOST = "10.0.10.226"
DEFAULT_QUADRF_USER = "dietpi"
DEFAULT_QUADRF_PASS = "QuadRF"

PLUTO_FS = 2_048_000          # Exact 8x multiple of BAND_Q250 (256,000 Hz)
PLUTO_UPSAMPLE = 8
DIGITAL_IF_HZ = 350_000.0     # Avoids Pluto TX LO leakage and QuadRF RX DC/1f noise
TRACKING_PILOT_HZ = 110_000.0  # Upper guard, beyond the last data subcarrier at +96 kHz
TRACKING_PILOT_DBC = -16.0
BEACON_TRACKING_PILOT_DBC = -11.0
QUADRF_DECIM = 48             # 37.375186 MSps / 48 = 778.650 kSps (>3x oversampled vs 256 kSps)

SYNC_PAD_BEFORE_SAMPLES = 128_000   # 0.50 s leading silence
SYNC_MARKER_SAMPLES = 64_000        # 0.25 s Barker-4 LFM chirp marker
SYNC_GAP_SAMPLES = 64_000           # 0.25 s guard between marker and payload
SYNC_PAD_AFTER_SAMPLES = 128_000    # 0.50 s trailing silence
CHIRP_LEN = 16_000
BARKER4 = np.array([1.0, 1.0, -1.0, 1.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# SSH / SCP Helpers for QuadRF Control
# ---------------------------------------------------------------------------

def _with_askpass(password: str, fn) -> Any:
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(f"#!/bin/sh\nprintf '%s\\n' '{password}'\n")
        askpass = f.name
    os.chmod(askpass, 0o700)
    try:
        env = os.environ.copy()
        env["SSH_ASKPASS"] = askpass
        env["SSH_ASKPASS_REQUIRE"] = "force"
        env["DISPLAY"] = ":0"
        return fn(env)
    finally:
        os.unlink(askpass)


def ssh_run(host: str, user: str, password: str, cmd: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
    def _do(env):
        return subprocess.run(
            [
                "ssh", "-F", "/dev/null",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "PubkeyAuthentication=no",
                "-o", "ConnectTimeout=8",
                f"{user}@{host}",
                cmd,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    return _with_askpass(password, _do)


def scp_to_quadrf(host: str, user: str, password: str, local_path: Path, remote_path: str) -> None:
    def _do(env):
        r = subprocess.run(
            [
                "scp", "-F", "/dev/null",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "PubkeyAuthentication=no",
                str(local_path),
                f"{user}@{host}:{remote_path}",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0:
            raise RuntimeError(f"scp upload failed: {r.stderr}")

    _with_askpass(password, _do)


def scp_from_quadrf(host: str, user: str, password: str, remote_path: str, local_path: Path, timeout: float = 300.0) -> None:
    def _do(env):
        r = subprocess.run(
            [
                "scp", "-F", "/dev/null",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "PubkeyAuthentication=no",
                f"{user}@{host}:{remote_path}",
                str(local_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if r.returncode != 0:
            raise RuntimeError(f"scp download failed: {r.stderr}")

    _with_askpass(password, _do)


def ensure_quadrf_capture_binary(host: str, user: str, password: str) -> None:
    src_cpp = Path(__file__).resolve().parent / "quadrf_rx_cap.cpp"
    scp_to_quadrf(host, user, password, src_cpp, "/tmp/quadrf_rx_cap.cpp")
    r = ssh_run(
        host, user, password,
        "g++ -O3 -ffast-math -mcpu=cortex-a76 -pthread -std=c++17 /tmp/quadrf_rx_cap.cpp -lSoapySDR -o /tmp/quadrf_rx_cap",
        timeout=60,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Remote C++ compile failed:\n{r.stdout}\n{r.stderr}")


def get_running_quadrf_apps(host: str, user: str, password: str) -> list[str]:
    r = ssh_run(host, user, password, "sudo /usr/sbin/quadrf-app status", timeout=15)
    if r.returncode != 0:
        return []
    try:
        data = json.loads(r.stdout.strip().splitlines()[-1])
        return [a["id"] for a in data.get("apps", []) if a.get("running")]
    except Exception:
        return []


def stop_quadrf_apps(host: str, user: str, password: str, app_ids: list[str]) -> None:
    for app_id in app_ids:
        ssh_run(host, user, password, f"sudo /usr/sbin/quadrf-app stop {app_id}", timeout=15)


def start_quadrf_apps(host: str, user: str, password: str, app_ids: list[str]) -> None:
    for app_id in app_ids:
        ssh_run(host, user, password, f"sudo /usr/sbin/quadrf-app start {app_id}", timeout=15)


# ---------------------------------------------------------------------------
# Sync Marker, Frame Assembly, and PlutoSDR Transmitter
# ---------------------------------------------------------------------------

def build_single_chirp(n: int = CHIRP_LEN, f0_hz: float = -85_000.0, f1_hz: float = 85_000.0) -> np.ndarray:
    """16,000-sample LFM chirp @ 256 kSps with smooth Tukey edge taper and unit RMS."""
    t = np.arange(n, dtype=np.float64) / float(QUADRF_FS)
    dur = float(n) / float(QUADRF_FS)
    k = (f1_hz - f0_hz) / dur
    phase = 2.0 * np.pi * (f0_hz * t + 0.5 * k * t * t)
    chirp = np.exp(1j * phase).astype(np.complex64)
    taper = np.ones(n, dtype=np.float32)
    edge = 64
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge, dtype=np.float32) / float(edge)))
    taper[:edge] = w
    taper[-edge:] = w[::-1]
    chirp *= taper
    chirp /= np.sqrt(np.mean(np.abs(chirp) ** 2) + 1e-12)
    return chirp.astype(np.complex64)


def build_sync_marker() -> np.ndarray:
    """0.25 s (64,000 samples @ 256 kHz) Barker-4 modulated LFM chirp sequence."""
    chirp = build_single_chirp()
    parts = [float(s) * chirp for s in BARKER4]
    return np.concatenate(parts).astype(np.complex64)


def assemble_ota_waveform(
    gop_iqs: np.ndarray, *, tracking_pilot: bool = False, beacon_sync: bool = False,
    beacon_pilot_dbc: float | None = None, beacon_diversity: bool = False,
) -> np.ndarray:
    """Wrap `(N_gops, 64000)` IQ with silence + START/END chirp markers."""
    assert gop_iqs.ndim == 2 and gop_iqs.shape[1] == QUADRF_GOP_SAMPLES
    marker = build_sync_marker()
    if beacon_sync:
        gop_iqs = add_quadrf_beacons(gop_iqs, diversity=beacon_diversity)
    payload = np.asarray(gop_iqs, dtype=np.complex64).reshape(-1)
    # Scale payload unit-RMS -> matches marker unit-RMS cleanly
    rms = float(np.sqrt(np.mean(np.abs(payload) ** 2) + 1e-12))
    payload_norm = (payload / rms).astype(np.complex64)
    waveform = np.concatenate([
        np.zeros(SYNC_PAD_BEFORE_SAMPLES, dtype=np.complex64),
        marker,
        np.zeros(SYNC_GAP_SAMPLES, dtype=np.complex64),
        payload_norm,
        np.zeros(SYNC_GAP_SAMPLES, dtype=np.complex64),
        marker,
        np.zeros(SYNC_PAD_AFTER_SAMPLES, dtype=np.complex64),
    ]).astype(np.complex64)
    if beacon_sync and beacon_diversity:
        first = SYNC_PAD_BEFORE_SAMPLES + SYNC_MARKER_SAMPLES + SYNC_GAP_SAMPLES
        end = first + len(payload)
        word = QUADRF_ACQUISITION_WORD
        waveform[first - len(word):first] = word
        waveform[end:end + len(word)] = word
    if tracking_pilot or beacon_sync:
        active = waveform[SYNC_PAD_BEFORE_SAMPLES:-SYNC_PAD_AFTER_SAMPLES]
        samples = np.arange(active.size, dtype=np.float64)
        tone = np.exp(2j * np.pi * TRACKING_PILOT_HZ / QUADRF_FS * samples).astype(np.complex64)
        ramp = np.sin(np.linspace(0, np.pi / 2, 256)) ** 2
        tone[:ramp.size] *= ramp
        tone[-ramp.size:] *= ramp[::-1]
        pilot_dbc = TRACKING_PILOT_DBC
        if beacon_sync:
            pilot_dbc = BEACON_TRACKING_PILOT_DBC if beacon_pilot_dbc is None else beacon_pilot_dbc
        amplitude = 10 ** (pilot_dbc / 20)
        active += amplitude * tone
        if beacon_sync:
            # Keep the same nominal burst RMS when spending more power on the pilot.
            active *= math.sqrt((1 + 10 ** (TRACKING_PILOT_DBC / 10)) / (1 + amplitude**2))
    return waveform


def prepare_pluto_tx_iq(bb_iq: np.ndarray, if_hz: float = DIGITAL_IF_HZ) -> np.ndarray:
    """8x upsample 256 kSps -> 2.048 MSps, shift by +if_hz, scale safely for AD9364 DAC."""
    # Upsample in real/imag float32 via polyphase Kaiser FIR (zero aliasing)
    up_re = signal.resample_poly(bb_iq.real.astype(np.float32), PLUTO_UPSAMPLE, 1).astype(np.float32)
    up_im = signal.resample_poly(bb_iq.imag.astype(np.float32), PLUTO_UPSAMPLE, 1).astype(np.float32)
    up = up_re + 1j * up_im
    n = np.arange(len(up), dtype=np.float64)
    lo = np.exp(2j * np.pi * (if_hz / float(PLUTO_FS)) * n).astype(np.complex64)
    shifted = (up * lo).astype(np.complex64)
    # 0.75 * 16384 = 12,288 peak (well below 32767 full-scale, linear DAC backoff)
    peak = float(np.max(np.abs(shifted)))
    scale = (0.75 * 16384.0) / max(peak, 1e-6)
    return (shifted * scale).astype(np.complex64)


def transmit_pluto_buffer(
    pluto_uri: str,
    tx_iq: np.ndarray,
    *,
    rf_hz: float = 5_800_000_000.0,
    tx_gain_db: float = -35.0,
    rf_bw_hz: int = 1_200_000,
    chunk_samples: int = 262_144,
) -> dict[str, Any]:
    """Transmit precomputed 2.048 MSps complex64 buffer continuously via finite DMA chunks."""
    radio = None
    t0 = time.monotonic()
    sent = 0
    chunks_sent = 0
    try:
        radio = open_pluto(pluto_uri)
        radio._ctx.set_timeout(5000)
        radio._ctrl.find_channel("altvoltage1", True).attrs["powerdown"].value = "1"
        radio.sample_rate = int(PLUTO_FS)
        radio.tx_lo = int(round(rf_hz))
        radio.tx_rf_bandwidth = int(rf_bw_hz)
        radio.tx_cyclic_buffer = False
        radio.disable_dds()
        radio.tx_hardwaregain_chan0 = float(tx_gain_db)
        radio.tx_buffer_size = int(chunk_samples)

        pad = (-len(tx_iq)) % chunk_samples
        buf = np.pad(tx_iq, (0, pad)) if pad else tx_iq

        t_tx_start = time.monotonic()
        for pos in range(0, len(buf), chunk_samples):
            if pos == 0:
                radio._ctrl.find_channel("altvoltage1", True).attrs["powerdown"].value = "0"
            radio.tx(buf[pos : pos + chunk_samples])
            sent += chunk_samples
            chunks_sent += 1
        zero_chunk = np.zeros(chunk_samples, dtype=np.complex64)
        for _ in range(3):
            radio.tx(zero_chunk)
        time.sleep(0.35)
        elapsed = time.monotonic() - t_tx_start
        return {
            "pluto_uri": pluto_uri,
            "rf_hz_actual": int(radio.tx_lo),
            "sample_rate": int(radio.sample_rate),
            "tx_gain_db": float(radio.tx_hardwaregain_chan0),
            "tx_samples": int(len(tx_iq)),
            "chunks_sent": chunks_sent,
            "tx_elapsed_s": float(elapsed),
            "setup_plus_tx_s": float(time.monotonic() - t0),
        }
    finally:
        if radio is not None:
            stop_pluto_tx(radio)


# ---------------------------------------------------------------------------
# Synchronized Over-The-Air Capture Coordinator
# ---------------------------------------------------------------------------

def run_synchronized_ota_capture(
    *,
    tx_iq: np.ndarray,
    pluto_uri: str,
    rf_hz: float,
    pluto_gain_db: float,
    quadrf_host: str,
    quadrf_user: str,
    quadrf_pass: str,
    quadrf_gain_db: int,
    quadrf_pol: str,
    quadrf_bw_hz: float,
    decim: int,
    capture_sec: float,
    local_bin_path: Path,
    lead_in_sec: float = 1.8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run QuadRF capture on Pi 5 while transmitting TX buffer from local PlutoSDR."""
    remote_bin = "/home/dietpi/quadrf_ota_rx.bin"
    ensure_quadrf_capture_binary(quadrf_host, quadrf_user, quadrf_pass)
    previously_running = get_running_quadrf_apps(quadrf_host, quadrf_user, quadrf_pass)
    if previously_running:
        print(f"Stopping active QuadRF exclusive apps: {previously_running}", flush=True)
        stop_quadrf_apps(quadrf_host, quadrf_user, quadrf_pass, previously_running)

    cap_exc: list[BaseException] = []
    cap_stdout: list[str] = []

    def _rx_worker():
        try:
            cmd = (
                f"/tmp/quadrf_rx_cap --out {remote_bin} --sec {capture_sec:.2f} "
                f"--freq-hz {rf_hz:.0f} --if-hz {DIGITAL_IF_HZ:.0f} --gain {quadrf_gain_db} "
                f"--pol {quadrf_pol} --bw-hz {quadrf_bw_hz:.0f} --decim {decim}"
            )
            r = ssh_run(quadrf_host, quadrf_user, quadrf_pass, cmd, timeout=capture_sec + 45.0)
            cap_stdout.append(r.stdout + "\n" + r.stderr)
            if r.returncode != 0:
                raise RuntimeError(f"quadrf_rx_cap failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
        except BaseException as e:
            cap_exc.append(e)

    rx_thread = threading.Thread(target=_rx_worker, daemon=True)
    try:
        print(
            f"Starting QuadRF 4-ch RX ({capture_sec:.1f}s @ {rf_hz/1e9:.3f} GHz, "
            f"pol={quadrf_pol}, gain={quadrf_gain_db} dB, decim={decim})...",
            flush=True,
        )
        rx_thread.start()
        time.sleep(lead_in_sec)

        print(
            f"Transmitting on PlutoSDR ({len(tx_iq)/PLUTO_FS:.2f}s @ gain={pluto_gain_db:+.1f} dB)...",
            flush=True,
        )
        tx_meta = transmit_pluto_buffer(
            pluto_uri,
            tx_iq,
            rf_hz=rf_hz,
            tx_gain_db=pluto_gain_db,
        )
        print(f"Pluto TX complete in {tx_meta['tx_elapsed_s']:.2f}s. Waiting for QuadRF RX...", flush=True)
        rx_thread.join(timeout=capture_sec + 50.0)
        if rx_thread.is_alive():
            raise RuntimeError("QuadRF RX capture thread hung")
        if cap_exc:
            raise cap_exc[0]

        print("Retrieving QuadRF capture & JSON metadata over LAN...", flush=True)
        local_bin_path.parent.mkdir(parents=True, exist_ok=True)
        scp_from_quadrf(quadrf_host, quadrf_user, quadrf_pass, remote_bin + ".json", Path(str(local_bin_path) + ".json"))
        scp_from_quadrf(quadrf_host, quadrf_user, quadrf_pass, remote_bin, local_bin_path, timeout=360.0)
        rx_meta = json.loads(Path(str(local_bin_path) + ".json").read_text())
        rx_meta["worker_log"] = "\n".join(cap_stdout).strip()
        ssh_run(quadrf_host, quadrf_user, quadrf_pass, f"rm -f {remote_bin} {remote_bin}.json", timeout=15)
        return tx_meta, rx_meta
    finally:
        if previously_running:
            print(f"Restoring QuadRF apps: {previously_running}", flush=True)
            try:
                start_quadrf_apps(quadrf_host, quadrf_user, quadrf_pass, previously_running)
            except Exception as e:
                print(f"Warning: failed to restart {previously_running}: {e}", flush=True)


# ---------------------------------------------------------------------------
# OTA Signal Processing: CFO, Chirp Sync, PPM Resampling, 4-Ch Spatial MRC
# ---------------------------------------------------------------------------

def load_quadrf_capture(bin_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Return `(4, N)` `complex64` IQ and JSON metadata from interleaved int16 `.bin`."""
    meta = json.loads(Path(str(bin_path) + ".json").read_text())
    raw = np.fromfile(bin_path, dtype=np.int16).reshape(-1, 4, 2)
    iq = (raw[..., 0].astype(np.float32) + 1j * raw[..., 1].astype(np.float32)) / 32767.0
    return np.ascontiguousarray(iq.T.astype(np.complex64)), meta


def estimate_bulk_cfo_hz(iq_4ch: np.ndarray, fs_in: float) -> float:
    """Estimate gross carrier frequency offset (±200 kHz pull-in) from 192 kHz signal pedestal."""
    pwr = np.sum(np.abs(iq_4ch) ** 2, axis=0)
    # Find active region around top-30% power window
    win = max(4096, int(0.1 * fs_in))
    env = ndimage.uniform_filter1d(pwr, win, mode="constant")
    peak_idx = int(np.argmax(env))
    seg_len = min(iq_4ch.shape[1], int(1.5 * fs_in))
    s0 = max(0, min(iq_4ch.shape[1] - seg_len, peak_idx - seg_len // 2))
    seg = iq_4ch[:, s0 : s0 + seg_len]

    nfft = 4096
    hop = nfft // 2
    hann = np.hanning(nfft).astype(np.float32)
    frames_psd = []
    for off in range(0, seg.shape[1] - nfft + 1, hop):
        blk = seg[:, off : off + nfft] * hann[None, :]
        ft = np.fft.fftshift(np.fft.fft(blk, axis=1), axes=1)
        frames_psd.append(np.sum(np.abs(ft) ** 2, axis=0))
    psd_med = np.median(np.stack(frames_psd, axis=0), axis=0) if frames_psd else np.ones(nfft)
    psd_log = 10.0 * np.log10(psd_med + 1e-18)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs_in))
    df = fs_in / nfft
    bw_bins = max(3, int(round(190_000.0 / df)))
    box = np.ones(bw_bins, dtype=np.float64) / bw_bins
    # Matched boxcar on median-across-time log-PSD rejects narrowband spurs and short Wi-Fi bursts
    smooth_psd = np.convolve(psd_log, box, mode="same") - np.median(psd_log)
    valid = np.abs(freqs) <= min(200_000.0, 0.5 * fs_in - 96_000.0)
    idx_best = int(np.argmax(np.where(valid, smooth_psd, -1e9)))
    return float(freqs[idx_best])


def acquire_tracking_pilot_hz(
    iq: np.ndarray, fs_in: float, pilot_hz: float, cfo_hint_hz: float | None,
    *, provisional: bool = False,
) -> float:
    return tracking_pilot_candidates(iq, fs_in, pilot_hz, cfo_hint_hz, provisional=provisional)[0]


def tracking_pilot_candidates(
    iq: np.ndarray, fs_in: float, pilot_hz: float, cfo_hint_hz: float | None,
    *, provisional: bool = False, resolve_peak: bool = False, narrow_lines: bool = False,
) -> list[float]:
    """Find candidate pilots relative to the leading-silence noise floor."""
    nfft = 16384 if resolve_peak else 4096
    blocks = np.lib.stride_tricks.sliding_window_view(iq, nfft, axis=-1)[:, ::nfft]
    quiet_blocks = int(0.5 * fs_in / nfft)
    if blocks.shape[1] <= quiet_blocks:
        raise RuntimeError("Capture too short to acquire tracking pilot")
    window = np.hanning(nfft).astype(np.float32)

    def mean_psd(first: int, last: int) -> np.ndarray:
        total = np.zeros(nfft, dtype=np.float64)
        for k in range(first, last, 64):
            spectrum = fft.fft(blocks[:, k:min(k + 64, last)] * window, axis=-1)
            total += np.sum(np.abs(spectrum) ** 2, axis=(0, 1), dtype=np.float64)
        return fft.fftshift(total / (last - first))

    df = fs_in / nfft
    freq = fft.fftshift(fft.fftfreq(nfft, 1.0 / fs_in))
    quiet = mean_psd(0, quiet_blocks)
    excess = mean_psd(quiet_blocks, blocks.shape[1]) - quiet
    narrow = ndimage.uniform_filter1d(excess, max(3, round(2000.0 / df)))
    centers = freq - pilot_hz
    valid = (np.abs(centers) <= 200_000.0) & (np.abs(freq) < fs_in / 2 - 8000.0)
    if narrow_lines:
        if cfo_hint_hz is not None:
            valid &= np.abs(centers - cfo_hint_hz) <= 18_000.0
        # At low SNR the wide OFDM edges are less reliable than the
        # persistent carrier line. Bookend matching verifies the candidates.
        surrounding = ndimage.uniform_filter1d(excess, max(3, round(1200.0 / df)))
        score = (excess - surrounding) / np.maximum(quiet, np.median(quiet) * .1 + 1e-20)
        peaks = signal.find_peaks(
            np.where(valid, score, -np.inf), distance=max(1, round(900.0 / df)),
        )[0]
        positive = peaks[score[peaks] > 0]
        ranked = positive[np.argsort(score[positive])[-3:][::-1]]
        return [float(freq[k]) for k in ranked]
    if cfo_hint_hz is None and provisional:
        # Require energy on both sides of the proposed OFDM center, and
        # favor a narrow tone whose center predicts both band edges.
        def power_at(offset_hz: float, width_hz: float) -> np.ndarray:
            smoothed = ndimage.uniform_filter1d(excess, round(width_hz / df), mode="constant")
            return np.interp(centers + offset_hz, freq, smoothed)

        support = np.minimum.reduce([
            power_at(offset, 22_000.0) for offset in (-70_000.0, -36_000.0, 0.0, 36_000.0, 70_000.0)
        ]).clip(min=0)
        left = power_at(-78_000.0, 26_000.0) - power_at(-119_000.0, 26_000.0)
        right = power_at(80_000.0, 20_000.0) - power_at(135_000.0, 23_000.0)
        local = ndimage.uniform_filter1d(excess, round(14_000.0 / df))
        score = (narrow - local).clip(min=0) * support * np.minimum(left, right).clip(min=0)
        peaks = signal.find_peaks(np.where(valid, score, 0), distance=round(5000.0 / df))[0]
        if peaks.size:
            ranked = peaks[np.argsort(score[peaks])[-3:][::-1]]
            return [float(freq[k]) for k in ranked]
        raise QuadRFLockError("No QuadRF carrier pilot candidates above the occupied band")
    if cfo_hint_hz is None:
        # Score a narrow peak above the upper OFDM edge. Reject in-band spurs
        # by requiring the pedestal to fall off on the high side of the peak.
        local = ndimage.uniform_filter1d(excess, round(14_000.0 / df))
        edge = ndimage.uniform_filter1d(excess, round(26_000.0 / df))
        drop = np.interp(freq - 27_000.0, freq, edge) - np.interp(freq + 18_000.0, freq, edge)
        pedestal = ndimage.uniform_filter1d(excess, round(182_000.0 / df), mode="constant")
        broadband = np.interp(centers, freq, pedestal)
        score = (narrow - local).clip(min=0) * broadband.clip(min=0) * drop.clip(min=0)
    else:
        valid &= np.abs(centers - cfo_hint_hz) <= 18_000.0
        score = narrow
    if resolve_peak and cfo_hint_hz is not None:
        # The central carrier and its phase-noise sidebands can exchange
        # rank in the broad spectral average. Try independently spaced peaks.
        peaks = signal.find_peaks(
            np.where(valid, excess, -np.inf), distance=max(1, round(450.0 / df)),
        )[0]
        peaks = peaks[excess[peaks] > 0]
        if peaks.size:
            ranked = peaks[np.argsort(excess[peaks])[-3:][::-1]]
            return [float(freq[k]) for k in ranked]
    if not valid.any() or (not provisional and np.max(score[valid]) <= 0):
        raise RuntimeError("Could not acquire the tracking pilot")
    return [float(freq[np.argmax(np.where(valid, score, -np.inf))])]


def track_carrier_pilot(
    iq: np.ndarray, fs_in: float, pilot_hz: float, cfo_hint_hz: float | None = None,
    *, provisional: bool = False, tracking_bw_hz: float = 3500.0, observed_hz: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Remove common RF phase motion using the four-channel upper-guard pilot."""
    if observed_hz is None:
        observed_hz = acquire_tracking_pilot_hz(iq, fs_in, pilot_hz, cfo_hint_hz, provisional=provisional)
    samples = np.arange(iq.shape[1], dtype=np.float64)
    pilot_lo = np.exp((-2j * np.pi * observed_hz / fs_in) * samples).astype(np.complex64)
    baseband_lo = np.exp((2j * np.pi * pilot_hz / fs_in) * samples).astype(np.complex64)
    down = max(1, int(fs_in / 24_000.0))
    taps = signal.firwin(8 * round(3500.0 / tracking_bw_hz * down) + 1, tracking_bw_hz, fs=fs_in, window=("kaiser", 7)).astype(np.float32)
    pilot_channels = np.stack([
        signal.resample_poly(channel * pilot_lo, 1, down, window=taps)
        for channel in iq
    ])
    # The pilot phase is common to the four RX chains. Estimate their relative phases
    # from the dominant spatial component before combining the pilot.
    q = int(0.5 * fs_in / down)
    basis = pilot_channels
    if provisional:
        quiet = pilot_channels[:, :q]
        cov = quiet @ quiet.conj().T / q
        cov += np.eye(4, dtype=np.complex64) * (0.05 * float(np.trace(cov).real) / 4)
        basis = np.linalg.solve(np.linalg.cholesky(cov), pilot_channels)
    eigenvalues, eigenvectors = np.linalg.eigh(basis @ basis.conj().T)
    pilot = eigenvectors[:, -1].conj() @ basis
    power = np.abs(pilot) ** 2
    quiet_power = float(np.mean(power[:int(0.5 * fs_in / down)]))
    pilot_snr_db = 10 * math.log10(max(float(np.percentile(power, 90)) / max(quiet_power, 1e-20) - 1, 1e-20))
    if not provisional and (pilot_snr_db < 5.0 or eigenvalues[-1] < 1.5 * eigenvalues[-2]):
        raise RuntimeError(f"Tracking pilot lock failed near {observed_hz:+.0f} Hz (pilot SNR {pilot_snr_db:.1f} dB)")

    pilot_samples = np.arange(pilot.size, dtype=np.float64) * down

    def interpolate(values: np.ndarray) -> np.ndarray:
        re = np.interp(samples, pilot_samples, values.real)
        im = np.interp(samples, pilot_samples, values.imag)
        return (re + 1j * im).astype(np.complex64)

    phase = interpolate(pilot)
    correction = baseband_lo * (phase.conj() / np.maximum(np.abs(phase), 1e-12))
    tracked = np.empty_like(iq)
    for c, channel in enumerate(iq):
        # Subtract the received tone on each antenna before rotating back to the OFDM center.
        tracked[c] = (channel * pilot_lo - interpolate(pilot_channels[c])) * correction
    return tracked, {
        "tx_pilot_hz": float(pilot_hz),
        "rx_pilot_hz": observed_hz,
        "acquisition_cfo_hz": observed_hz - pilot_hz,
        "pilot_power_above_noise_db": pilot_snr_db,
        "tracking_bw_hz": tracking_bw_hz,
    }


def refine_quadrf_carrier(
    iq: np.ndarray, sync: dict[str, Any], n_gops: int, device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Track the guard carrier through a noise-adaptive spectral filter."""
    fs = sync["fs_in_nom"]
    fs_emp = sync["fs_in_emp"]
    first = sync["t_gop0_in"]
    margin = round(.04 * fs)
    lo = max(0, math.floor(first) - margin)
    hi = min(iq.shape[-1], math.ceil(first + n_gops * QUADRF_GOP_SAMPLES * fs_emp / QUADRF_FS) + margin)
    segment = iq[:, lo:hi]
    pilot_hz = TRACKING_PILOT_HZ * (fs / fs_emp)
    acquisition = sync.get("tracking_pilot", {}).get("rx_pilot_hz")
    observed = acquisition if acquisition is not None else capture_cfo_hz(sync) + TRACKING_PILOT_HZ

    sample = np.arange(segment.shape[-1], dtype=np.float64)
    mixer = np.exp((-2j * np.pi * observed / fs) * sample).astype(np.complex64)
    down = max(1, int(fs / 20_000.0))
    down_fs = fs / down
    taps = signal.firwin(16 * down + 1, 4200.0, fs=fs, window=("kaiser", 7)).astype(np.float32)
    narrow = signal.resample_poly(segment * mixer, 1, down, axis=-1, window=taps)

    quiet_len = min(lo, round(.3 * fs))
    if quiet_len:
        quiet_sample = np.arange(quiet_len, dtype=np.float64)
        quiet_mix = np.exp((-2j * np.pi * observed / fs) * quiet_sample).astype(np.complex64)
        quiet = signal.resample_poly(iq[:, :quiet_len] * quiet_mix, 1, down, axis=-1, window=taps)
        cov = quiet @ quiet.conj().T / quiet.shape[-1]
        cov += np.eye(len(cov), dtype=cov.dtype) * max(.05 * float(np.trace(cov).real) / len(cov), 1e-12)
        narrow = np.linalg.solve(np.linalg.cholesky(cov), narrow)

    window = 2048
    overlap = 3 * window // 4
    freqs, _, spectrum = signal.stft(
        narrow, fs=down_fs, nperseg=window, noverlap=overlap, return_onesided=False, axis=-1,
    )
    power = np.mean(np.sum(np.abs(spectrum) ** 2, axis=0), axis=-1)
    band = np.abs(freqs) <= 3300.0
    noise_power = float(np.median(power[band]))
    peak = int(np.argmax(np.where(np.abs(freqs) <= 900.0, power, -np.inf)))
    if power[peak] < 8.0 * max(noise_power, 1e-20):
        raise QuadRFLockError("QuadRF guard carrier lacks a coherent spectral peak")
    line = spectrum[:, (peak + np.arange(-1, 2)) % len(freqs)].reshape(iq.shape[0], -1)
    _, vecs = np.linalg.eigh(line @ line.conj().T)
    beam = np.einsum("c,cft->ft", vecs[:, -1].conj(), spectrum)
    mean_power = np.mean(np.abs(beam) ** 2, axis=-1)
    floor = float(np.median(mean_power[band]))
    weights = np.clip(1.0 - 2.2 * floor / np.maximum(mean_power, 1e-20), 0.0, 1.0) * band
    _, phase = signal.istft(
        beam * weights[:, None], fs=down_fs, nperseg=window, noverlap=overlap, input_onesided=False,
    )
    phase = phase[:narrow.shape[-1]]
    payload_end = first + n_gops * QUADRF_GOP_SAMPLES * fs_emp / QUADRF_FS
    payload_phase = phase[round((first - lo) / down):round((payload_end - lo) / down)]
    amplitude = np.abs(payload_phase)
    if amplitude.size < 2 or np.percentile(amplitude, 5) < .25 * np.median(amplitude):
        raise QuadRFLockError("QuadRF guard carrier phase is intermittent")
    lag = np.vdot(payload_phase[:-1], payload_phase[1:])
    residual_hz = float(np.angle(lag) * down_fs / (2 * np.pi))
    sample_down = np.arange(len(phase), dtype=np.float64) * down
    tracked_phase = (np.interp(sample, sample_down, phase.real)
                     + 1j * np.interp(sample, sample_down, phase.imag)).astype(np.complex64)
    correction = mixer * np.exp((2j * np.pi * pilot_hz / fs) * sample).astype(np.complex64)
    correction *= tracked_phase.conj() / np.maximum(np.abs(tracked_phase), 1e-12)

    extract = dict(sync, t_gop0_in=first - lo, f_cfo_init_hz=0.0)
    gops = extract_resynced_4ch_gops(segment * correction[None, :], extract, n_gops, device)
    combined = process_ota_gops_4ch_vs_1ch(
        gops, device, timing_locked=sync.get("sync_method") != "chirp_pair", carrier_locked=True,
    )
    metadata = {
        "method": "spectral_guard",
        "guard_peak_hz": float(observed + freqs[peak]),
        "mean_cfo_hz": float(observed - pilot_hz + residual_hz),
        "guard_peak_above_floor_db": float(10 * np.log10(power[peak] / max(noise_power, 1e-20))),
    }
    return metadata, combined



def _try_quadrf_carrier_refinement(
    iq: np.ndarray, sync: dict[str, Any], n_gops: int, device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        fine, comb = refine_quadrf_carrier(iq, sync, n_gops, device)
        verified = _verify_quadrf_beacons(comb["iq_4ch_comb"], diversity=True)
    except QuadRFLockError:
        return None
    return dict(sync, fine_tracking=fine, verified_beacons=verified), comb

def synchronize_ota_capture(
    iq: np.ndarray,
    fs_in: float,
    marker_gap_s: float,
    device: torch.device,
    pilot_hz: float | None,
    cfo_hint_hz: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if pilot_hz is None:
        return iq, detect_sync_markers_and_clock(iq, fs_in, marker_gap_s, device)
    tracked, pilot_meta = track_carrier_pilot(iq, fs_in, pilot_hz, cfo_hint_hz)
    sync = _detect_sync_once(tracked, fs_in, marker_gap_s, device, 0.0)
    sync["tracking_pilot"] = pilot_meta
    return tracked, sync


def receive_quad_rf_beacon(
    iq: np.ndarray, fs_in: float, n_gops: int, device: torch.device, cfo_hint_hz: float | None,
    *, require_beacon: bool = True, diversity: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Acquire and corroborate a QuadRF burst with independent beacon counters."""
    try:
        return _receive_quadrf_beacon(
            iq, fs_in, n_gops, device, cfo_hint_hz, require_beacon=require_beacon, diversity=diversity,
        )
    except QuadRFLockError:
        if not diversity or not require_beacon:
            raise
    return _receive_quadrf_narrow_guard_chirps(iq, fs_in, n_gops, device, cfo_hint_hz)


def _receive_quadrf_narrow_guard_chirps(
    iq: np.ndarray, fs_in: float, n_gops: int, device: torch.device, cfo_hint_hz: float | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover timing using a narrow guard estimate and jointly verified chirp markers."""
    # The guard on the real radios can spread over many FFT bins. Use its
    # low-frequency phase component to stabilize the long chirps. Estimate
    # the remaining carrier and phase from the OFDM pilots once aligned.
    observed = acquire_tracking_pilot_hz(iq, fs_in, TRACKING_PILOT_HZ, cfo_hint_hz, provisional=True)
    tracked, pilot = track_carrier_pilot(
        iq, fs_in, TRACKING_PILOT_HZ, provisional=True, observed_hz=observed, tracking_bw_hz=600.0,
    )
    marker_gap = (n_gops * QUADRF_GOP_SAMPLES + SYNC_MARKER_SAMPLES + 2 * SYNC_GAP_SAMPLES) / QUADRF_FS
    sync = _detect_sync_once(tracked, fs_in, marker_gap, device, 0.0, clock_limit_ppm=250.0)
    if abs(sync["clock_ppm"]) > 250.0 or min(sync["psr_start"], sync["psr_end"]) < 30.0:
        raise QuadRFLockError("QuadRF narrow-guard chirp pair failed clock or correlation verification")
    sync.update(sync_method="narrow_guard_chirps", tracking_pilot=pilot)
    gops = extract_resynced_4ch_gops(tracked, sync, n_gops, device)
    combined = process_ota_gops_4ch_vs_1ch(gops, device, pilot_tracking=True)
    sync["verified_beacons"] = _verify_quadrf_beacons(combined["iq_4ch_comb"], diversity=True)
    return sync, combined


def _receive_quadrf_beacon(
    iq: np.ndarray, fs_in: float, n_gops: int, device: torch.device, cfo_hint_hz: float | None,
    *, require_beacon: bool = True, diversity: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Acquire from the pilot train, then corroborate lock with V8 beacon CRCs."""
    passes = [(3500.0, 3.5)]
    if require_beacon:
        # A narrower tone filter reduces phase noise at low SNR. Relax the
        # pilot timing gate on this pass because beacon CRCs still gate lock.
        passes.append((1800.0, 2.4))
    if diversity:
        passes = [(1800.0, 3.5), (600.0, 3.5)]
    if diversity and require_beacon:
        # Retain the original chirp pair as an independent timing path when
        # its guard pilot is strong. Still verify the diversity-mode beacon.
        try:
            marker_gap = (n_gops * QUADRF_GOP_SAMPLES + SYNC_MARKER_SAMPLES + 2 * SYNC_GAP_SAMPLES) / QUADRF_FS
            tracked, sync = synchronize_ota_capture(iq, fs_in, marker_gap, device, TRACKING_PILOT_HZ, cfo_hint_hz)
        except RuntimeError:
            pass
        else:
            sync["sync_method"] = "chirp_pair"
            refined = _try_quadrf_carrier_refinement(iq, sync, n_gops, device)
            if refined is not None:
                return refined
            rx_gops = extract_resynced_4ch_gops(tracked, sync, n_gops, device)
            comb = process_ota_gops_4ch_vs_1ch(rx_gops, device, pilot_tracking=True)
            try:
                sync["verified_beacons"] = _verify_quadrf_beacons(comb["iq_4ch_comb"], diversity=True)
            except QuadRFBeaconError:
                pass
            else:
                return sync, comb
    last_error = QuadRFLockError("No QuadRF candidate verified")
    if diversity and require_beacon:
        lines = tracking_pilot_candidates(
            iq, fs_in, TRACKING_PILOT_HZ, cfo_hint_hz, resolve_peak=True, narrow_lines=True,
        )
        for line in lines:
            try:
                return _receive_quadrf_bulk_bookends(iq, fs_in, n_gops, device, line)
            except QuadRFLockError as err:
                if isinstance(err, QuadRFBeaconError) or not isinstance(last_error, QuadRFBeaconError):
                    last_error = err
    try:
        candidates = tracking_pilot_candidates(
            iq, fs_in, TRACKING_PILOT_HZ, cfo_hint_hz, provisional=True, resolve_peak=diversity,
        )
    except QuadRFLockError as err:
        if not isinstance(last_error, QuadRFBeaconError):
            raise
        raise last_error from err
    for tracking_bw_hz, timing_confidence in passes:
        for observed_hz in candidates:
            try:
                return _receive_quadrf_pilot_train(
                    iq, fs_in, n_gops, device, observed_hz, require_beacon,
                    tracking_bw_hz=tracking_bw_hz, timing_confidence=timing_confidence, diversity=diversity,
                )
            except QuadRFLockError as err:
                if isinstance(err, QuadRFBeaconError) or not isinstance(last_error, QuadRFBeaconError):
                    last_error = err
    raise last_error


def _receive_quadrf_bulk_bookends(
    iq: np.ndarray, fs_in: float, n_gops: int, device: torch.device, line_hz: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Match the training words after removal of bulk offset only. Applying a
    # noisy instantaneous tone phase here can erase coherent word correlation.
    cfo = line_hz - TRACKING_PILOT_HZ
    ratio = fs_in / QUADRF_FS
    t = np.arange(iq.shape[-1], dtype=np.float64) / fs_in
    derotation = np.exp(-2j * np.pi * cfo * t).astype(np.complex64)
    nominal = gpu_resample_windowed_sinc(iq * derotation, 0.0, round(iq.shape[-1] / ratio), ratio, fs_in, device)
    first, fs_256_emp, scores, metric = acquire_quadrf_bookends(nominal, n_gops, balanced=True)
    del nominal
    fs_emp = fs_256_emp * ratio
    sync = {
        "f_cfo_bulk_hz": cfo,
        "f_cfo_init_hz": cfo,
        "clock_ppm": 1e6 * (fs_emp / fs_in - 1.0),
        "fs_in_nom": fs_in,
        "fs_in_emp": fs_emp,
        "t_gop0_in": first * ratio,
        "t_start_nom": first,
        "t_end_nom": first + (n_gops - 1) * QUADRF_GOP_SAMPLES * (fs_256_emp / QUADRF_FS),
        "psr_start": scores[0],
        "psr_end": scores[-1],
        "xc_full_m2": metric,
        "sync_method": "bulk_cfo_bookends",
    }
    refined = _try_quadrf_carrier_refinement(iq, sync, n_gops, device)
    if refined is not None:
        return refined
    rx_gops = extract_resynced_4ch_gops(iq, sync, n_gops, device)
    comb = process_ota_gops_4ch_vs_1ch(rx_gops, device, pilot_tracking=True, timing_locked=True)
    sync["verified_beacons"] = _verify_quadrf_beacons(comb["iq_4ch_comb"], diversity=True)
    return sync, comb


def _receive_quadrf_pilot_train(
    iq: np.ndarray, fs_in: float, n_gops: int, device: torch.device, observed_hz: float,
    require_beacon: bool, *, tracking_bw_hz: float, timing_confidence: float, diversity: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tracked, pilot = track_carrier_pilot(
        iq, fs_in, TRACKING_PILOT_HZ, provisional=True, tracking_bw_hz=tracking_bw_hz, observed_hz=observed_hz,
    )
    ratio = fs_in / QUADRF_FS
    nominal = gpu_resample_windowed_sinc(tracked, 0.0, round(iq.shape[1] / ratio), ratio, fs_in, device)
    if diversity:
        first, fs_256_emp, scores, metric = acquire_quadrf_bookends(nominal, n_gops)
    else:
        first, fs_256_emp, scores, metric = acquire_quadrf_timing(
            nominal, n_gops, min_confidence=timing_confidence,
        )
    del nominal
    fs_emp = fs_256_emp * ratio
    sync = {
        "tracking_pilot": pilot,
        "f_cfo_bulk_hz": 0.0,
        "f_cfo_init_hz": 0.0,
        "clock_ppm": 1e6 * (fs_emp / fs_in - 1.0),
        "fs_in_nom": fs_in,
        "fs_in_emp": fs_emp,
        "t_gop0_in": first * ratio,
        "t_start_nom": first,
        "t_end_nom": first + (n_gops - 1) * QUADRF_GOP_SAMPLES * (fs_256_emp / QUADRF_FS),
        "psr_start": scores[0],
        "psr_end": scores[-1],
        "xc_full_m2": metric,
        "sync_method": "coded_bookends" if diversity else "pilot_train",
        "pilot_timing_scores": scores,
    }
    if diversity and require_beacon:
        refined = _try_quadrf_carrier_refinement(iq, sync, n_gops, device)
        if refined is not None:
            return refined
    rx_gops = extract_resynced_4ch_gops(tracked, sync, n_gops, device)
    comb = process_ota_gops_4ch_vs_1ch(rx_gops, device, pilot_tracking=True, timing_locked=diversity)
    if require_beacon:
        sync["verified_beacons"] = _verify_quadrf_beacons(comb["iq_4ch_comb"], diversity=diversity)
    return sync, comb


def _verify_quadrf_beacons(gops: np.ndarray, *, diversity: bool) -> list[dict[str, int | str]]:
    found = decode_quadrf_beacons(gops, diversity=diversity)
    # The capture starts at GOP zero. Require independent observations at
    # the expected counter positions that agree on the transmitter.
    verified = [r for r in found if r["counter"] == (r["gop"] & MAX_FRAME_COUNTER)]
    if len(verified) < 2 or len({r["callsign"] for r in verified}) != 1:
        raise QuadRFBeaconError(f"QuadRF beacon corroboration failed ({len(verified)} matching counters)")
    return verified


def capture_cfo_hz(sync: dict[str, Any]) -> float:
    if sync.get("fine_tracking"):
        return sync["fine_tracking"]["mean_cfo_hz"]
    return sync.get("tracking_pilot", {}).get("acquisition_cfo_hz", 0.0) + sync["f_cfo_init_hz"]


def gpu_resample_windowed_sinc(
    iq_4ch: np.ndarray,
    start_sample: float,
    out_len: int,
    ratio_in_per_out: float,
    fs_in: float,
    device: torch.device,
    *,
    lowpass_hz: float = 112_000.0,
) -> np.ndarray:
    """Anti-alias lowpass (`112 kHz`) + exact 17-tap Kaiser-sinc fractional resampling to 256 kSps."""
    # 1. Exact linear-phase lowpass before decimation by ~2.28x (stops out-of-band thermal noise folding)
    nyq = 0.5 * fs_in
    cutoff = min(0.92, lowpass_hz / nyq)
    taps = signal.firwin(129, cutoff, window=("kaiser", 7.0)).astype(np.float32)
    filtered = np.empty_like(iq_4ch)
    for c in range(4):
        re = signal.oaconvolve(iq_4ch[c].real, taps, mode="same").astype(np.float32)
        im = signal.oaconvolve(iq_4ch[c].imag, taps, mode="same").astype(np.float32)
        filtered[c] = re + 1j * im

    # 2. Vectorized 17-tap Kaiser-sinc interpolation on GPU (handles huge captures smoothly)
    x_re = torch.from_numpy(filtered.real.copy()).to(device=device, dtype=torch.float32)
    x_im = torch.from_numpy(filtered.imag.copy()).to(device=device, dtype=torch.float32)
    n_in = filtered.shape[1]
    half_k = 8
    k_offs = torch.arange(-half_k, half_k + 1, device=device, dtype=torch.float32)  # (17,)
    beta = 6.5
    i0_beta = float(np.i0(beta))

    out = np.empty((4, out_len), dtype=np.complex64)
    chunk = 262_144
    with torch.no_grad():
        for m0 in range(0, out_len, chunk):
            m1 = min(out_len, m0 + chunk)
            m_idx = torch.arange(m0, m1, device=device, dtype=torch.float64)
            u = start_sample + m_idx * float(ratio_in_per_out)
            n0 = torch.floor(u).to(torch.long)  # (C,)
            frac = (u - n0.double()).to(torch.float32)  # (C,)
            d = k_offs.unsqueeze(0) - frac.unsqueeze(1)  # (C, 17)
            # Normalized sinc(d) = sin(pi*d)/(pi*d)
            pix = math.pi * d
            sinc_w = torch.where(d.abs() < 1e-6, torch.ones_like(d), torch.sin(pix) / pix)
            # Kaiser window over radius half_k + 0.5
            r = (d / float(half_k + 0.5)).clamp(-1.0, 1.0)
            arg = beta * torch.sqrt((1.0 - r * r).clamp_min(0.0))
            win = torch.special.i0(arg) / i0_beta
            w = sinc_w * win
            w = w / w.sum(dim=1, keepdim=True)  # (C, 17)

            idx = (n0.unsqueeze(1) + k_offs.long().unsqueeze(0)).clamp(0, n_in - 1)  # (C, 17)
            yr = (x_re[:, idx] * w.unsqueeze(0)).sum(dim=2)
            yi = (x_im[:, idx] * w.unsqueeze(0)).sum(dim=2)
            out[:, m0:m1] = (yr + 1j * yi).cpu().numpy().astype(np.complex64)
    return out


def _parabolic_peak(arr: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    den = 2.0 * (y0 - 2.0 * y1 + y2)
    if abs(den) < 1e-12:
        return float(idx)
    delta = (y0 - y2) / den
    return float(idx) + max(-0.5, min(0.5, delta))


def occupied_band_center_hz(iq_4ch: np.ndarray, fs_in: float, s0: int, s1: int) -> float:
    """Center of the largest contiguous band >6 dB above noise in [s0, s1) (DFT-s-OFDM plateau)."""
    seg = iq_4ch[:, max(0, s0) : min(iq_4ch.shape[1], s1)]
    nfft = 4096
    hann = np.hanning(nfft).astype(np.float32)
    frames = []
    for off in range(0, seg.shape[1] - nfft + 1, nfft // 2):
        ft = np.fft.fftshift(np.fft.fft(seg[:, off : off + nfft] * hann[None, :], axis=1), axes=1)
        frames.append(np.sum(np.abs(ft) ** 2, axis=0))
    psd = np.median(np.stack(frames), axis=0)
    psd_db = 10.0 * np.log10(np.convolve(psd, np.ones(101) / 101, mode="same") + 1e-18)
    psd_db -= np.median(psd_db)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs_in))
    mask = (psd_db > 5.0) & (np.abs(freqs) < 0.5 * fs_in - 20_000.0)
    best_len, best_mid, run_start = 0, None, None
    for i in range(len(mask) + 1):
        on = i < len(mask) and mask[i]
        if on and run_start is None:
            run_start = i
        elif not on and run_start is not None:
            if i - run_start > best_len:
                best_len, best_mid = i - run_start, 0.5 * (freqs[run_start] + freqs[i - 1])
            run_start = None
    if best_mid is None or best_len * fs_in / nfft < 100_000.0:
        raise RuntimeError("Could not find a >=100 kHz occupied payload band")
    return float(best_mid)


def detect_sync_markers_and_clock(
    iq_4ch_in: np.ndarray,
    fs_in: float,
    expected_marker_gap_s: float,
    device: torch.device,
) -> dict[str, Any]:
    """Two-pass sync: rough chirp lock -> occupied-band CFO on payload -> unbiased chirp re-lock."""
    first = _detect_sync_once(iq_4ch_in, fs_in, expected_marker_gap_s, device, None)
    s0 = int(first["t_gop0_in"])
    s1 = s0 + int(min(expected_marker_gap_s - 0.75, 4.0) * fs_in)
    f_occ = occupied_band_center_hz(iq_4ch_in, fs_in, s0 + int(0.05 * fs_in), s1)
    out = _detect_sync_once(iq_4ch_in, fs_in, expected_marker_gap_s, device, f_occ)
    out["f_cfo_pass1_hz"] = first["f_cfo_init_hz"]
    out["f_cfo_occupied_hz"] = f_occ
    return out


def _detect_sync_once(
    iq_4ch_in: np.ndarray,
    fs_in: float,
    expected_marker_gap_s: float,
    device: torch.device,
    f_cfo_override: float | None,
    *, clock_limit_ppm: float | None = None,
) -> dict[str, Any]:
    f_cfo_bulk = estimate_bulk_cfo_hz(iq_4ch_in, fs_in) if f_cfo_override is None else float(f_cfo_override)
    n_tot = iq_4ch_in.shape[1]
    t_in = np.arange(n_tot, dtype=np.float64) / float(fs_in)
    derot_bulk = np.exp(-2j * np.pi * f_cfo_bulk * t_in).astype(np.complex64)
    iq_bulk = iq_4ch_in * derot_bulk[None, :]

    # Quick nominal-rate resample to ~256 kSps for fast GPU FFT matched-filtering
    nom_len = int(round(n_tot * float(QUADRF_FS) / float(fs_in)))
    nom_ratio = float(fs_in) / float(QUADRF_FS)
    iq_nom = gpu_resample_windowed_sinc(iq_bulk, 0.0, nom_len, nom_ratio, fs_in, device)

    # Search single 16k chirp over whole capture -> peak-pairs reveal 4 sub-chirps & fine CFO
    chirp = build_single_chirp()
    marker = build_sync_marker()

    def _fft_xcorr_mag2(sig_4ch: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nfft = 1 << int(math.ceil(math.log2(sig_4ch.shape[1] + len(ref))))
        ref_t = torch.from_numpy(ref[::-1].conj().copy()).to(device=device, dtype=torch.complex64)
        R = torch.fft.fft(ref_t, n=nfft)
        mag2 = torch.zeros(sig_4ch.shape[1], device=device, dtype=torch.float32)
        c_list = []
        for c in range(4):
            s_t = torch.from_numpy(sig_4ch[c].copy()).to(device=device, dtype=torch.complex64)
            xc = torch.fft.ifft(torch.fft.fft(s_t, n=nfft) * R)[len(ref) - 1 : len(ref) - 1 + sig_4ch.shape[1]]
            mag2 += xc.real.pow(2) + xc.imag.pow(2)
            c_list.append(xc)
        return mag2.cpu().numpy(), torch.stack(c_list, dim=0).cpu().numpy()

    # Step 1: Single-chirp envelope + inter-chirp Barker differential CFO refinement
    xc_chirp_m2, xc_chirp_c = _fft_xcorr_mag2(iq_nom, chirp)
    half_idx = nom_len // 2
    # Start lies in first half, End lies in second half (when gap > 1 s) or via two highest separated markers
    gap_nom = int(round(expected_marker_gap_s * QUADRF_FS))

    # Build 4-chirp non-coherent magnitude sum (offset [0, 16k, 32k, 48k]) -> invariant to residual CFO!
    n_valid = nom_len - SYNC_MARKER_SAMPLES
    if n_valid <= 0:
        raise RuntimeError(f"Capture too short ({nom_len} nom samples) for sync marker")
    m4 = (
        xc_chirp_m2[:n_valid]
        + xc_chirp_m2[CHIRP_LEN : CHIRP_LEN + n_valid]
        + xc_chirp_m2[2 * CHIRP_LEN : 2 * CHIRP_LEN + n_valid]
        + xc_chirp_m2[3 * CHIRP_LEN : 3 * CHIRP_LEN + n_valid]
    )

    # Pair-search for (START, END) separated by expected gap_nom (±3% clock search window):
    # Cannot confuse END for START even if one marker has higher gain/fading!
    clock_fraction = .03 if clock_limit_ppm is None else clock_limit_ppm * 1e-6
    win_half = max(64, math.ceil(clock_fraction * gap_nom))
    m4_end_max = ndimage.maximum_filter1d(m4, size=2 * win_half + 1)
    max_p = n_valid - gap_nom - 1
    if max_p > 1:
        left, right = m4[:max_p], m4_end_max[gap_nom:gap_nom + max_p]
        if clock_limit_ppm is None:
            pair_score = left + right
        else:
            # One strong peak cannot outweigh a missing partner.
            pair_score = np.minimum(left, right)
        p_start_rough = int(np.argmax(pair_score))
        e_lo = max(0, p_start_rough + gap_nom - win_half)
        e_hi = min(n_valid, p_start_rough + gap_nom + win_half + 1)
        p_end_rough = e_lo + int(np.argmax(m4[e_lo:e_hi]))
    else:
        if clock_limit_ppm is not None:
            raise QuadRFLockError("Capture too short for the expected QuadRF chirp spacing")
        p_start_rough = int(np.argmax(m4[: n_valid // 2]))
        p_end_rough = (n_valid // 2) + int(np.argmax(m4[n_valid // 2 :]))

    # Measure residual CFO independently at START and END (robust to XO thermal drift over 30s)
    dt_chirp = float(CHIRP_LEN) / float(QUADRF_FS)

    def _local_cfo_and_refine(p_rough: int) -> tuple[float, float, float]:
        z_sub = np.stack([xc_chirp_c[:, p_rough + k * CHIRP_LEN] * BARKER4[k] for k in range(4)], axis=1)
        prod = np.sum(z_sub[:, :-1].conj() * z_sub[:, 1:])
        f_res = float(np.angle(prod) / (2.0 * np.pi * dt_chirp))

        pad = 2048
        s0 = max(0, p_rough - pad)
        s1 = min(nom_len, p_rough + SYNC_MARKER_SAMPLES + pad)
        seg_t = iq_nom[:, s0:s1]
        t_loc = np.arange(seg_t.shape[1], dtype=np.float64) / float(QUADRF_FS)
        seg_fine = seg_t * np.exp(-2j * np.pi * f_res * t_loc).astype(np.complex64)[None, :]
        xc_loc, _ = _fft_xcorr_mag2(seg_fine, marker)
        valid_len = min(len(xc_loc), max(1, s1 - s0 - SYNC_MARKER_SAMPLES + 1))
        rel_idx = int(np.argmax(xc_loc[:valid_len]))
        t_ref = float(s0) + _parabolic_peak(xc_loc[:valid_len], rel_idx)
        psr_loc = float(xc_loc[rel_idx] / (float(np.median(m4)) / 4.0 + 1e-12))
        return f_res, t_ref, psr_loc

    f_res_start, t_start_nom, psr_start = _local_cfo_and_refine(p_start_rough)
    f_res_end, t_end_nom, psr_end = _local_cfo_and_refine(p_end_rough)
    f_cfo_total = f_cfo_bulk + f_res_start
    xc_full_m2 = m4

    # Convert marker distance back to exact empirical input sample rate!
    span_nom = t_end_nom - t_start_nom
    span_in = span_nom * nom_ratio
    fs_in_emp = float(span_in / expected_marker_gap_s)
    ppm_error = 1e6 * (fs_in_emp - fs_in) / fs_in

    # Exact input sample index corresponding to start of GOP 0 (after marker + gap = 128,000 TX samples)
    t_start_in = t_start_nom * nom_ratio
    t_gop0_in = t_start_in + float(SYNC_MARKER_SAMPLES + SYNC_GAP_SAMPLES) * (fs_in_emp / float(QUADRF_FS))

    return {
        "f_cfo_bulk_hz": float(f_cfo_bulk),
        "f_cfo_chirp_res_hz": float(f_res_start),
        "f_cfo_chirp_end_res_hz": float(f_res_end),
        "f_cfo_init_hz": float(f_cfo_total),
        "t_start_nom": float(t_start_nom),
        "t_end_nom": float(t_end_nom),
        "psr_start": psr_start,
        "psr_end": psr_end,
        "fs_in_nom": float(fs_in),
        "fs_in_emp": float(fs_in_emp),
        "clock_ppm": float(ppm_error),
        "t_gop0_in": float(t_gop0_in),
        "xc_full_m2": xc_full_m2,
    }


def extract_resynced_4ch_gops(
    iq_4ch_in: np.ndarray,
    sync_info: dict[str, Any],
    n_gops: int,
    device: torch.device,
) -> np.ndarray:
    """Derotate bulk+chirp CFO on native capture and resample exact `(4, n_gops*64000)` @ 256 kSps."""
    fs_emp = sync_info["fs_in_emp"]
    t_in = np.arange(iq_4ch_in.shape[1], dtype=np.float64) / float(fs_emp)
    # Note: estimate used fs_in; scale CFO consistently with fs_emp
    f_cfo = sync_info["f_cfo_init_hz"] * (fs_emp / sync_info["fs_in_nom"])
    iq_derot = iq_4ch_in * np.exp(-2j * np.pi * f_cfo * t_in).astype(np.complex64)[None, :]
    iq_256k = gpu_resample_windowed_sinc(
        iq_derot,
        start_sample=sync_info["t_gop0_in"],
        out_len=n_gops * QUADRF_GOP_SAMPLES,
        ratio_in_per_out=fs_emp / float(QUADRF_FS),
        fs_in=fs_emp,
        device=device,
    )
    return iq_256k.reshape(4, n_gops, QUADRF_GOP_SAMPLES).transpose(1, 0, 2)  # (G, 4, 64000)


def process_ota_gops_4ch_vs_1ch(
    rx_gops_4ch: np.ndarray,
    device: torch.device,
    *, pilot_tracking: bool = False, timing_locked: bool = False, carrier_locked: bool = False,
    residual_cfo_limit_hz: float | None = None,
) -> dict[str, Any]:
    """Combine four channels after timing and CFO correction.

    A receiver with a coherent external carrier reference can constrain the
    remaining CFO to keep the pilot phase search away from symbol-rate aliases.
    """
    if residual_cfo_limit_hz is not None and not 0 < residual_cfo_limit_hz <= 750.0:
        raise ValueError("residual_cfo_limit_hz must be in (0, 750]")
    n_gops = rx_gops_4ch.shape[0]
    tbl = _get_tensors(device)
    zc_ref = torch.from_numpy(_LAYOUT["zc"].copy()).to(device=device, dtype=torch.complex64)
    active_bins = tbl["active_bins"]
    noise_bins = tbl["noise_bins"]
    pilot_pos = tbl["pilot_pos"]
    all_pilot_pos = tbl["all_pilot_pos"]
    gaps_sec = tbl["all_pilot_gaps_sec"]
    t_all_pilots = tbl["t_all_pilots"]

    # Reference time-domain 2-symbol ZC preamble for fine ±16 sample timing check
    with torch.no_grad():
        tx_p_grid = torch.zeros(QUADRF_NFFT, dtype=torch.complex64, device=device)
        tx_p_grid[active_bins] = zc_ref
        tx_p_t = torch.fft.ifft(tx_p_grid) * math.sqrt(float(QUADRF_NFFT))
        pre_1sym = torch.cat([tx_p_t[-QUADRF_NCP:], tx_p_t])  # (144,)
        pre_2sym = torch.cat([pre_1sym, pre_1sym])            # (288,)

    iq_4ch_comb = np.empty((n_gops, QUADRF_GOP_SAMPLES), dtype=np.complex64)
    iq_ch_all = np.empty((4, n_gops, QUADRF_GOP_SAMPLES), dtype=np.complex64)
    per_gop_diag: list[dict[str, Any]] = []

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        for g in range(n_gops):
            x_np = rx_gops_4ch[g]  # (4, 64000)
            x = torch.from_numpy(x_np.copy()).to(device=device, dtype=torch.complex64)

            # Fine ZC preamble timing check around sample 0 (±16 samples)
            best_dt = 0
            if not timing_locked:
                offs = list(range(-16, 17))
                scores_t = []
                for d in offs:
                    if d >= 0:
                        seg = x[:, d : d + 2 * QUADRF_NSYM]
                    else:
                        seg = torch.cat([torch.zeros((4, -d), device=device, dtype=torch.complex64), x[:, : 2 * QUADRF_NSYM + d]], dim=1)
                    c_val = (seg * pre_2sym.conj().unsqueeze(0)).sum(dim=1)
                    scores_t.append(float((c_val.real.pow(2) + c_val.imag.pow(2)).sum().item()))
                best_dt = offs[int(np.argmax(scores_t))]
            if best_dt != 0:
                if best_dt > 0:
                    x = torch.cat([x[:, best_dt:], torch.zeros((4, best_dt), device=device, dtype=torch.complex64)], dim=1)
                else:
                    x = torch.cat([torch.zeros((4, -best_dt), device=device, dtype=torch.complex64), x[:, :best_dt]], dim=1)

            # Joint 4-channel CFO estimation (4 channels share one MAX2851 MEMS LO)
            body = x[:, : QUADRF_TOTAL_SYMS * QUADRF_NSYM]
            syms_cp = body.reshape(4, QUADRF_TOTAL_SYMS, QUADRF_NSYM)
            p_all = syms_cp[:, all_pilot_pos, QUADRF_NCP:]  # (4, 47, 128)
            zc_conj = zc_ref.conj().view(1, 1, -1)

            f_est = 0.0
            if not carrier_locked:
                f_coarse = 0.0
                if residual_cfo_limit_hz is None:
                    # Coarse FFT zero-padded 2x search ±20 bins -> ±20 kHz
                    y_all_zp = torch.fft.fft(p_all, n=2 * QUADRF_NFFT, dim=-1) / math.sqrt(float(QUADRF_NFFT))
                    shifts = torch.arange(-20, 21, device=device, dtype=torch.long)
                    bins_2x = ((2 * active_bins).unsqueeze(0) + shifts.unsqueeze(1)) % (2 * QUADRF_NFFT)
                    corr = (y_all_zp[:, :, bins_2x] * zc_conj.unsqueeze(2)).sum(dim=-1)
                    mag2 = (corr.real.pow(2) + corr.imag.pow(2)).sum(dim=(0, 1))
                    f_coarse = float(shifts[int(mag2.argmax().item())].item()) * (float(QUADRF_FS) / float(2 * QUADRF_NFFT))

                if pilot_tracking and residual_cfo_limit_hz is None:
                    # Reuse the V8 receiver's CP phase prior to refine the pilot
                    # search within the selected OFDM subcarrier interval.
                    cp = syms_cp[:, :, :QUADRF_NCP]
                    tail = syms_cp[:, :, QUADRF_NFFT:]
                    cross = (cp.conj() * tail).sum()
                    norm = torch.sqrt(cp.abs().square().sum() * tail.abs().square().sum()).clamp_min(1e-12)
                    if float((cross.abs() / norm).item()) >= 0.10:
                        spacing = QUADRF_FS / QUADRF_NFFT
                        frac = float(cross.angle().item()) * spacing / (2 * math.pi)
                        cp_prior = frac + spacing * round((f_coarse - frac) / spacing)
                        if abs(cp_prior - f_coarse) <= 750.0:
                            f_coarse = cp_prior

                # Vernier ±750 Hz (summed across 4 antennas!)
                p_d1 = p_all * torch.exp(-2j * math.pi * f_coarse * t_all_pilots)
                h1 = torch.fft.fft(p_d1, dim=-1)[:, :, active_bins] * zc_conj  # (4, 47, 96)
                c1 = (h1[:, :-1, :].conj() * h1[:, 1:, :]).sum(dim=(0, 2))      # (46,)
                scores = (c1.unsqueeze(-1) * tbl["cfo_phase_mat"]).real.sum(dim=0)
                if residual_cfo_limit_hz is not None:
                    scores = scores.masked_fill(tbl["cfo_df_grid"].abs() > residual_cfo_limit_hz, -torch.inf)
                f_est = f_coarse + float(tbl["cfo_df_grid"][int(scores.argmax().item())].item())

                # Newton polish
                for _ in range(2):
                    p_d2 = p_all * torch.exp(-2j * math.pi * f_est * t_all_pilots)
                    h2 = torch.fft.fft(p_d2, dim=-1)[:, :, active_bins] * zc_conj
                    c2 = (h2[:, :-1, :].conj() * h2[:, 1:, :]).sum(dim=(0, 2))
                    num = float((gaps_sec * c2.imag).sum().item())
                    den = max(1e-9, float((2.0 * math.pi * gaps_sec.pow(2) * c2.real).sum().item()))
                    f_est += max(-50.0, min(50.0, num / den))
                    if residual_cfo_limit_hz is not None:
                        f_est = max(-residual_cfo_limit_hz, min(residual_cfo_limit_hz, f_est))

            # Derotate all 4 channels jointly for beamforming measurement
            t_all = torch.arange(QUADRF_GOP_SAMPLES, device=device, dtype=torch.float32) / float(QUADRF_FS)
            x_d = x * torch.exp((-2j * math.pi) * f_est * t_all).unsqueeze(0)

            # Measure per-channel SNR & spatial channel vector h_c from 45 DMRS pilots + guard noise
            syms_d = x_d[:, : QUADRF_TOTAL_SYMS * QUADRF_NSYM].reshape(4, QUADRF_TOTAL_SYMS, QUADRF_NSYM)
            fft_g = torch.fft.fft(syms_d[:, :, QUADRF_NCP:], dim=-1) / math.sqrt(float(QUADRF_NFFT))
            n_re = fft_g[:, QUADRF_PREAMBLE_SYMS:, noise_bins]  # (4, 442, 16)
            sigma2_c = (n_re.real.pow(2) + n_re.imag.pow(2)).mean(dim=-1).median(dim=-1).values.clamp_min(1e-9)  # (4,)

            h_pilots = fft_g[:, pilot_pos, :][:, :, active_bins] * zc_conj  # (4, 45, 96)
            if pilot_tracking and not carrier_locked:
                # Estimate a common phase from all occupied DMRS bins, then
                # interpolate it between pilots before forming the spatial sum.
                ref = h_pilots.mean(dim=1)
                z = (h_pilots * ref[:, None, :].conj() / sigma2_c[:, None, None]).sum(dim=(0, 2))
                phase = np.unwrap(z.angle().cpu().numpy())
                phase = np.interp(np.arange(QUADRF_TOTAL_SYMS), _LAYOUT["pilot_pos"], phase)
                phase = torch.from_numpy(phase).to(device=device, dtype=torch.float32)
                cpe = torch.exp(-1j * phase)
                corrected = (syms_d * cpe[None, :, None]).reshape(4, -1)
                x_d = torch.cat([corrected, x_d[:, corrected.shape[1]:]], dim=1)
                h_pilots = h_pilots * cpe[pilot_pos][None, :, None]

            # Note: y_pilot contains desired signal (sqrt(Nfft/Nactive) scale) + noise; unbiased signal power
            h_mean_c = h_pilots.mean(dim=(1, 2))  # (4,)
            sig_pwr_c = (h_mean_c.real.pow(2) + h_mean_c.imag.pow(2))
            # Scale correction between pilot bin and outer noise bin: pilot active bin carries Nfft/Nactive power vs mean symbol, wait:
            # compare h_mean_c^2 directly to sigma2_c since FFT unitary!
            snr_c_lin = (sig_pwr_c / sigma2_c).clamp_min(1e-6)
            snr_c_db = [float(10.0 * math.log10(v)) for v in snr_c_lin.cpu().tolist()]

            # Optimal spatial-whitened MRC weights w_c = h_c / sigma2_c
            w_raw = h_mean_c / sigma2_c  # (4,)
            w_norm = w_raw / torch.sqrt((w_raw.real.pow(2) + w_raw.imag.pow(2)).sum().clamp_min(1e-12))
            y_comb = (w_norm.conj().unsqueeze(1) * x_d).sum(dim=0)  # (64000,)

            # Unit-RMS normalize both combined and single-channel signals before PHY demodulator
            # so demodulator's sigma2 clamp (1e-7) never biases SNR regardless of RF gain!
            y_comb_norm = y_comb / torch.sqrt((y_comb.real.pow(2) + y_comb.imag.pow(2)).mean().clamp_min(1e-12))
            iq_4ch_comb[g] = y_comb_norm.cpu().numpy().astype(np.complex64)

            for c in range(4):
                xc_norm = x[c] / torch.sqrt((x[c].real.pow(2) + x[c].imag.pow(2)).mean().clamp_min(1e-12))
                iq_ch_all[c, g] = xc_norm.cpu().numpy().astype(np.complex64)

            # Steering phases relative to antenna 0
            h_rel = h_mean_c * h_mean_c[0].conj()
            phases_deg = [float(np.degrees(np.angle(v))) for v in h_rel.cpu().numpy()]

            per_gop_diag.append({
                "gop": g,
                "dt_samp": int(best_dt),
                "cfo_hz": float(f_est),
                "snr_ch_db": snr_c_db,
                "phases_rel_ch0_deg": phases_deg,
                "predicted_4ch_snr_db": float(10.0 * math.log10(float(snr_c_lin.sum().item()))),
            })

    # Choose best single antenna by median SNR across all GOPs
    med_snr = [float(np.median([d["snr_ch_db"][c] for d in per_gop_diag])) for c in range(4)]
    best_ch = int(np.argmax(med_snr))
    return {
        "iq_4ch_comb": iq_4ch_comb,
        "iq_best_1ch": iq_ch_all[best_ch],
        "iq_all_4ch": iq_ch_all,
        "best_ch_idx": best_ch,
        "median_ch_snr_db": med_snr,
        "per_gop": per_gop_diag,
    }


@torch.no_grad()
def demod_and_decode_stream(
    iq_gops: np.ndarray,
    model: QuadRFH3Codec,
    device: torch.device,
    *, carrier_locked: bool = False,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Demodulate `(N_gops, 64000)` IQ and continuously decode stateful `H3-QuadRF-250k` frames."""
    n_gops = iq_gops.shape[0]
    rx_state = None
    frames = []
    demod_diags = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for g in range(n_gops):
            iq_t = torch.from_numpy(iq_gops[g].copy()).to(device=device, dtype=torch.complex64)
            y_lat, w_lat, diag = demodulate_quadrf_gop(
                iq_t, waveform_mode="dfts_ofdm", coarse_cfo=not carrier_locked, cfo_correct=not carrier_locked,
            )
            rgb, rx_state, _, _ = model.decode_gop(
                y_lat.unsqueeze(0).to(torch.bfloat16),
                w_lat.unsqueeze(0).to(torch.bfloat16),
                rx_state=rx_state,
            )
            u8 = (rgb[0].float().clamp(0.0, 1.0).permute(1, 2, 3, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            frames.append(u8)
            demod_diags.append(diag)
    return np.concatenate(frames, axis=0), demod_diags


@torch.no_grad()
def encode_clip_30s(
    src_u8: np.ndarray,
    model: QuadRFH3Codec,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(N_frames, 288, 512, 3)` uint8 video -> `(N_gops, 64000)` IQ + clean loopback frames."""
    n_gops = src_u8.shape[0] // QUADRF_H3_GOP_FRAMES
    tx_state = None
    rx_state = None
    gop_iqs = []
    clean_frames = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for g in range(n_gops):
            gop = (
                torch.from_numpy(src_u8[g * 4 : (g + 1) * 4].copy())
                .permute(3, 0, 1, 2)
                .unsqueeze(0)
                .float()
                .to(device)
                / 255.0
            )
            iq_tx, tx_state = model.encode_iq(gop, tx_state=tx_state)
            iq_np = iq_tx[0].cpu().numpy().astype(np.complex64)
            gop_iqs.append(iq_np)
            # Noiseless local PHY loopback ceiling
            y_lat, w_lat, _ = demodulate_quadrf_gop(iq_tx[0], waveform_mode="dfts_ofdm", coarse_cfo=False, cfo_correct=False)
            rgb, rx_state, _, _ = model.decode_gop(
                y_lat.unsqueeze(0).to(torch.bfloat16),
                w_lat.unsqueeze(0).to(torch.bfloat16),
                rx_state=rx_state,
            )
            u8 = (rgb[0].float().clamp(0.0, 1.0).permute(1, 2, 3, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            clean_frames.append(u8)
    return np.stack(gop_iqs, axis=0), np.concatenate(clean_frames, axis=0)


# ---------------------------------------------------------------------------
# Rendering & Diagnostics
# ---------------------------------------------------------------------------

def _extract_pilot_constellation(iq_gop: np.ndarray) -> np.ndarray:
    """Return equalized DMRS pilot complex symbols normalized around `(1+0j)` for scatter plot."""
    x = np.asarray(iq_gop[: QUADRF_TOTAL_SYMS * QUADRF_NSYM], dtype=np.complex64).reshape(
        QUADRF_TOTAL_SYMS, QUADRF_NSYM
    )
    pilots = x[_LAYOUT["pilot_pos"], QUADRF_NCP:]
    # Remove any small residual CFO across the 250 ms GOP before plotting constellation
    t_pil = (
        (_LAYOUT["pilot_pos"][:, None] * QUADRF_NSYM + QUADRF_NCP + np.arange(QUADRF_NFFT)[None, :])
        .astype(np.float64)
        / float(QUADRF_FS)
    )
    ft = np.fft.fft(pilots, axis=-1)[:, QUADRF_ACTIVE_BINS] / math.sqrt(float(QUADRF_NFFT))
    h = ft * _LAYOUT["zc"].conj()[None, :]
    c_adj = np.sum(h[:-1].conj() * h[1:])
    dt_mean = float(np.mean(np.diff(_LAYOUT["pilot_pos"])) * QUADRF_NSYM / float(QUADRF_FS))
    f_res = float(np.angle(c_adj) / (2.0 * np.pi * dt_mean))
    pilots_d = pilots * np.exp(-2j * np.pi * f_res * t_pil).astype(np.complex64)
    ft_d = np.fft.fft(pilots_d, axis=-1)[:, QUADRF_ACTIVE_BINS] / math.sqrt(float(QUADRF_NFFT))
    h_d = ft_d * _LAYOUT["zc"].conj()[None, :]
    # Equalize each subcarrier using the other pilots in the GOP.
    h_ref = (h_d.sum(axis=0, keepdims=True) - h_d) / (len(h_d) - 1)
    equalized = np.divide(h_d, h_ref, out=np.full_like(h_d, np.nan), where=np.abs(h_ref) > 1e-9)
    return equalized.reshape(-1)


def save_iq_visual_plot(
    out_png: Path,
    *,
    iq_4ch_raw: np.ndarray,
    fs_in: float,
    sync_info: dict[str, Any],
    comb: dict[str, Any],
    title_prefix: str = "5.800 GHz OTA",
) -> None:
    """Generate 6-panel visual I/Q figure: Waterfall, 4-Ch Envelope, Time I/Q, PSD, Constellation, Phases."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=150)
    best_ch = comb["best_ch_idx"]
    n_tot = iq_4ch_raw.shape[1]
    t_tot_s = float(n_tot) / float(fs_in)

    # 1. Waterfall Spectrogram (f vs t) of coherent/summed capture
    ax = axes[0, 0]
    nfft_w = 512
    # Aim for ~300 time slices across the whole capture
    n_slices = 320
    starts = np.linspace(0, max(0, n_tot - nfft_w), n_slices, dtype=np.int64)
    hann_w = np.hanning(nfft_w).astype(np.float32)
    spec = np.zeros((n_slices, nfft_w), dtype=np.float32)
    for idx_s, s in enumerate(starts):
        blk = iq_4ch_raw[:, s : s + nfft_w] * hann_w[None, :]
        ft = np.fft.fftshift(np.fft.fft(blk, axis=1), axes=1)
        spec[idx_s] = np.sum(np.abs(ft) ** 2, axis=0)
    spec_db = 10.0 * np.log10(spec + 1e-18)
    noise_med = float(np.median(spec_db))
    spec_rel = np.clip(spec_db - noise_med, -3.0, 28.0)
    f_span_khz = 0.5 * fs_in / 1e3
    im_wf = ax.imshow(
        spec_rel.T,
        origin="lower",
        aspect="auto",
        extent=[0.0, t_tot_s, -f_span_khz, f_span_khz],
        cmap="inferno",
        vmin=-2.0,
        vmax=24.0,
    )
    ax.axhline(capture_cfo_hz(sync_info) / 1e3, color="#22d3ee", ls="--", lw=1.0,
               label=f"Center={capture_cfo_hz(sync_info)/1e3:+.1f} kHz")
    fig.colorbar(im_wf, ax=ax, label="dB > Noise")
    ax.set_title(f"{title_prefix}: Waterfall Spectrogram")
    ax.set_xlabel("Capture Time (s)")
    ax.set_ylabel("Baseband Freq (kHz)")
    ax.legend(fontsize=8, loc="upper right")

    # 2. Time-Domain RMS Envelope per Antenna Channel
    ax = axes[0, 1]
    blk_s = max(1024, int(0.02 * fs_in))
    nb = n_tot // blk_s
    t_env = (np.arange(nb) + 0.5) * float(blk_s) / float(fs_in)
    rms_4 = np.sqrt(np.mean(np.abs(iq_4ch_raw[:, : nb * blk_s].reshape(4, nb, blk_s)) ** 2, axis=2))
    for c in range(4):
        ax.plot(t_env, rms_4[c] * 1000.0, lw=1.0, alpha=0.85, label=f"Ch{c}")
    t_s0 = sync_info["t_gop0_in"] / float(fs_in)
    ax.axvline(t_s0, color="#16a34a", ls="--", lw=1.0, label="GOP 0 Start")
    ax.set_title("Time-Domain RX Amplitude Envelope (4 Coherent Chains)")
    ax.set_xlabel("Capture Time (s)")
    ax.set_ylabel("RMS Amplitude (x1e-3 FS)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)

    # 3. Zoomed Baseband I(t) & Q(t) Time Waveform (2 ms of active GOP 0 payload)
    ax = axes[0, 2]
    g_iq = comb["iq_4ch_comb"][min(1, len(comb["iq_4ch_comb"]) - 1)]
    s_off = 2000
    n_zoom = 512  # 2.0 ms @ 256 kSps
    t_ms = np.arange(n_zoom) / float(QUADRF_FS) * 1e3
    seg_z = g_iq[s_off : s_off + n_zoom]
    ax.plot(t_ms, seg_z.real, lw=1.1, color="#2563eb", label="I(t) In-Phase")
    ax.plot(t_ms, seg_z.imag, lw=1.1, color="#e11d48", alpha=0.85, label="Q(t) Quadrature")
    ax.set_title("Zoomed 4-Ch Beamformed Baseband I(t)/Q(t) (2 ms)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Normalized Amplitude")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Active Payload PSD vs Quiet Noise Floor (CFO-aligned)
    ax = axes[1, 0]
    nfft_p = 4096
    hann_p = np.hanning(nfft_p).astype(np.float32)
    freqs_khz = np.fft.fftshift(np.fft.fftfreq(nfft_p, d=1.0 / fs_in)) / 1e3

    def _avg_psd(sl: np.ndarray) -> np.ndarray:
        acc = np.zeros(nfft_p, dtype=np.float64)
        cnt = 0
        for off in range(0, sl.shape[1] - nfft_p + 1, nfft_p // 2):
            ft = np.fft.fftshift(np.fft.fft(sl[:, off : off + nfft_p] * hann_p[None, :], axis=1), axes=1)
            acc += np.sum(np.abs(ft) ** 2, axis=0)
            cnt += 1
        return 10.0 * np.log10(acc / max(cnt, 1) + 1e-18)

    s_act0 = max(0, int(sync_info["t_gop0_in"]))
    s_act1 = min(n_tot, s_act0 + int(min(1.5 * fs_in, max(0.4 * fs_in, n_tot - s_act0))))
    q_len = max(nfft_p * 2, min(int(0.4 * fs_in), max(0, s_act0 - int(0.4 * fs_in))))
    psd_act = _avg_psd(iq_4ch_raw[:, s_act0:s_act1])
    if q_len >= nfft_p:
        psd_noise = _avg_psd(iq_4ch_raw[:, :q_len])
    else:
        psd_noise = _avg_psd(iq_4ch_raw[:, max(0, n_tot - int(0.3 * fs_in)) :])
    ref_lvl = float(np.median(psd_noise))
    ax.plot(freqs_khz, psd_act - ref_lvl, lw=1.1, color="#0284c7", label="Active Payload")
    ax.plot(freqs_khz, psd_noise - ref_lvl, lw=1.0, color="#64748b", alpha=0.8, label="Noise Baseline")
    f_c_k = capture_cfo_hz(sync_info) / 1e3
    ax.axvspan(f_c_k - 96, f_c_k + 96, color="#38bdf8", alpha=0.14, label="OFDM data band")
    if pilot := sync_info.get("tracking_pilot"):
        ax.axvline(pilot["rx_pilot_hz"] / 1e3, color="#be185d", lw=1.0, label="Tracking pilot")
    ax.set_title("Active vs Noise-Floor Spectrum")
    ax.set_xlabel("Baseband Freq (kHz)")
    ax.set_ylabel("PSD Above Noise Floor (dB)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. Equalized DMRS Pilot Constellation (1-Ch vs 4-Ch Beamformed)
    ax = axes[1, 1]
    n_c_gops = min(8, len(comb["iq_4ch_comb"]))
    pts_4 = np.concatenate([_extract_pilot_constellation(comb["iq_4ch_comb"][g]) for g in range(n_c_gops)])
    pts_1 = np.concatenate([_extract_pilot_constellation(comb["iq_best_1ch"][g]) for g in range(n_c_gops)])
    step_pt = max(1, len(pts_4) // 2500)
    ax.scatter(pts_1[::step_pt].real, pts_1[::step_pt].imag, s=4, alpha=0.25, color="#ea580c", label=f"Best Ch{best_ch} 1-Ch")
    ax.scatter(pts_4[::step_pt].real, pts_4[::step_pt].imag, s=4, alpha=0.35, color="#2563eb", label="QuadRF 4-Ch MRC")
    ax.scatter([1.0], [0.0], s=60, marker="+", color="#111827", linewidths=1.8, label="Ideal (1, 0)")
    ax.set_xlim(-0.8, 2.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal", "box")
    ax.set_title("Equalized DMRS Pilot Constellation")
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # 6. 4-Element Array Steering Phases Relative to Ch0
    ax = axes[1, 2]
    g_idxs = np.array([d["gop"] * 0.25 for d in comb["per_gop"]])
    phases = np.array([d["phases_rel_ch0_deg"] for d in comb["per_gop"]])
    for c in range(4):
        ax.plot(g_idxs, phases[:, c], lw=1.2, marker="o" if len(g_idxs) <= 10 else None, ms=4, label=f"Ant {c}")
    ax.set_ylim(-190, 190)
    ax.set_title("4-Element Coherent Phase Alignment (Rel Ch0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Phase (deg)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def render_outputs(
    out_dir: Path,
    *,
    src_u8: np.ndarray,
    clean_u8: np.ndarray,
    ota_4ch_u8: np.ndarray,
    ota_1ch_u8: np.ndarray,
    report: dict[str, Any],
    sync_info: dict[str, Any],
    iq_4ch_raw: np.ndarray | None,
    comb: dict[str, Any] | None = None,
    fs_in: float,
    best_ch: int,
    video_path: str,
    start_s: float,
    seconds: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames = len(src_u8)

    # 1. Side-by-side 2x2 Comparison MP4 (1024x576 @ 16fps) with source audio
    mp4_out = out_dir / "rick_ota_30s_16fps.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1024x576", "-r", str(QUADRF_H3_FPS), "-i", "pipe:0",
            "-ss", f"{start_s:.2f}", "-t", str(seconds), "-i", video_path,
            "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", str(mp4_out),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    p_clean = report["metrics"]["clean_loopback"]["psnr"]
    p_4ch = report["metrics"]["ota_4ch_beamformed"]["psnr"]
    p_1ch = report["metrics"]["ota_best_1ch"]["psnr"]
    snr4 = report["rf_summary"]["inband_preamble_snr_4ch_db"]
    snr1 = report["rf_summary"]["inband_preamble_snr_1ch_db"]
    for i in range(n_frames):
        tl = put_banner(src_u8[i], f"Source 512x288@16fps | t={i/16.0:4.1f}s")
        tr = put_banner(clean_u8[i], f"Noiseless Loopback Ceiling ({p_clean:.2f} dB)")
        bl = put_banner(ota_4ch_u8[i], f"5.8GHz OTA QuadRF 4-Ch ({p_4ch:.2f} dB | {snr4:.1f}dB SNR)")
        br = put_banner(ota_1ch_u8[i], f"5.8GHz OTA Ch{best_ch} 1-Ch ({p_1ch:.2f} dB | {snr1:.1f}dB SNR)")
        grid = np.concatenate([np.concatenate([tl, tr], axis=1), np.concatenate([bl, br], axis=1)], axis=0)
        proc.stdin.write(grid.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    # 2. PNG Visual Contact Sheet (t = 2, 8, 14, 20, 26 s)
    def _tile(img: np.ndarray, lbl: str) -> np.ndarray:
        bar = np.zeros((24, 512, 3), dtype=np.uint8)
        cv2.putText(bar, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        return np.vstack([bar, img])

    sheet_ts = [2, 8, 14, 20, 26]
    rows = []
    for ts in sheet_ts:
        fi = min(n_frames - 1, ts * 16 + 2)
        rows.append(
            np.hstack([
                _tile(src_u8[fi], f"Source t={ts}s"),
                _tile(clean_u8[fi], f"Clean Ceiling ({p_clean:.2f} dB)"),
                _tile(ota_4ch_u8[fi], f"OTA QuadRF 4-Ch ({p_4ch:.2f} dB)"),
                _tile(ota_1ch_u8[fi], f"OTA Ch{best_ch} 1-Ch ({p_1ch:.2f} dB)"),
            ])
        )
    cv2.imwrite(str(out_dir / "rick_ota_sheet.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

    # 3. RF Diagnostics Figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=150)
    gops = report["per_gop_telemetry"]
    t_gop = np.array([g["gop"] * 0.25 for g in gops])

    # Panel A: Spectrum of received 4-ch capture around bulk CFO
    ax = axes[0, 0]
    if iq_4ch_raw is not None:
        s0 = max(0, int(sync_info["t_gop0_in"]))
        seg = iq_4ch_raw[:, s0 : min(iq_4ch_raw.shape[1], s0 + int(1.5 * fs_in))]
        nfft = 4096
        hann = np.hanning(nfft).astype(np.float32)
        psd = np.zeros(nfft)
        cnt = 0
        for off in range(0, seg.shape[1] - nfft + 1, nfft // 2):
            ft = np.fft.fftshift(np.fft.fft(seg[:, off : off + nfft] * hann[None, :], axis=1), axes=1)
            psd += np.sum(np.abs(ft) ** 2, axis=0)
            cnt += 1
        psd = 10.0 * np.log10(psd / max(cnt, 1) + 1e-12)
        freqs_khz = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs_in)) / 1e3
        ax.plot(freqs_khz, psd - np.max(psd), lw=1.0, color="#0284c7")
        ax.axvline(capture_cfo_hz(sync_info) / 1e3, color="#e11d48", ls="--", lw=1.2,
                   label=f"CFO={capture_cfo_hz(sync_info)/1e3:+.2f} kHz")
        ax.legend(fontsize=8)
    if_khz = report.get("rf_config", {}).get("digital_if_hz", DIGITAL_IF_HZ) / 1e3
    rf_ghz = report.get("rf_config", {}).get("rf_hz", 5.8e9) / 1e9
    ax.set_title(f"QuadRF {rf_ghz:.3f} GHz RX Spectrum (Around +{if_khz:.0f} kHz IF)")
    ax.set_xlabel("Baseband Offset (kHz)")
    ax.set_ylabel("Normalized PSD (dB)")
    ax.grid(True, alpha=0.3)

    # Panel B: Sync Marker Correlation
    ax = axes[0, 1]
    xc = sync_info["xc_full_m2"]
    step = max(1, len(xc) // 4000)
    t_xc = np.arange(0, len(xc), step) / float(QUADRF_FS)
    xc_db = 10.0 * np.log10(np.maximum(xc[::step], np.median(xc) * 0.1) / (np.median(xc) + 1e-12))
    ax.plot(t_xc, xc_db, lw=0.9, color="#0f766e")
    ax.axvline(sync_info["t_start_nom"] / QUADRF_FS, color="#2563eb", ls="--", lw=1.0,
               label=f"START PSR={sync_info['psr_start']:.0f}")
    ax.axvline(sync_info["t_end_nom"] / QUADRF_FS, color="#dc2626", ls="--", lw=1.0,
               label=f"END PSR={sync_info['psr_end']:.0f}")
    sync_title = {
        "pilot_train": "GOP Pilot Sync", "coded_bookends": "Coded Burst Sync",
        "bulk_cfo_bookends": "Coded Burst Sync", "chirp_pair": "Barker-4 Chirp Sync",
        "narrow_guard_chirps": "Narrow-Pilot Chirp Sync",
    }[sync_info.get("sync_method", "chirp_pair")]
    ax.set_title(f"{sync_title} (Clock={sync_info['clock_ppm']:+.2f} ppm)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Matched Filter PSR (dB)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel C: Per-GOP SNR (4-Ch Beamformed vs Antenna Channels)
    ax = axes[1, 0]
    snr4_arr = np.array([g["inband_preamble_snr_4ch_db"] for g in gops])
    snr1_arr = np.array([g["inband_preamble_snr_1ch_db"] for g in gops])
    ax.plot(t_gop, snr4_arr, lw=1.5, color="#16a34a", label=f"4-Ch Beamformed (burst {snr4:.1f} dB)")
    ax.plot(t_gop, snr1_arr, lw=1.2, color="#ea580c", ls="--", label=f"Best Ch{best_ch} 1-Ch (burst {snr1:.1f} dB)")
    ax.set_title(f"Occupied Pilot SNR ({snr4 - snr1:+.2f} dB Array Gain)")
    ax.set_xlabel("Video Time (s)")
    ax.set_ylabel("Channel SNR (dB)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel D: Per-GOP Video PSNR + Residual CFO
    ax = axes[1, 1]
    ps4 = np.array([g["psnr_4ch"] for g in gops])
    ps1 = np.array([g["psnr_1ch"] for g in gops])
    psc = np.array([g["psnr_clean"] for g in gops])
    ax.plot(t_gop, psc, lw=1.0, color="#64748b", ls=":", label=f"Clean ({p_clean:.2f} dB)")
    ax.plot(t_gop, ps4, lw=1.5, color="#2563eb", label=f"OTA 4-Ch ({p_4ch:.2f} dB)")
    ax.plot(t_gop, ps1, lw=1.2, color="#d97706", alpha=0.85, label=f"OTA 1-Ch ({p_1ch:.2f} dB)")
    ax.set_title("Per-GOP Decoded Video PSNR (512x288 @ 16 fps)")
    ax.set_xlabel("Video Time (s)")
    ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "rick_ota_rf_diag.png")
    plt.close(fig)

    if iq_4ch_raw is not None and comb is not None:
        save_iq_visual_plot(
            out_dir / "rick_ota_iq_plot.png",
            iq_4ch_raw=iq_4ch_raw,
            fs_in=fs_in,
            sync_info=sync_info,
            comb=comb,
            title_prefix=f"{seconds}s {report['rf_config']['rf_hz']/1e9:.3f} GHz {report['rf_config']['quadrf_pol'].upper()} OTA",
        )


# ---------------------------------------------------------------------------
# Probe and Full 30s Entrypoints
# ---------------------------------------------------------------------------

def run_probe(args, model: QuadRFH3Codec, device: torch.device) -> None:
    src_u8 = decode_ffmpeg_segment(DEFAULT_SOURCE_VID, 2.0, QUADRF_H3_FPS, 512, 288, 16)
    gop_iqs, _ = encode_clip_30s(src_u8, model, device)  # 4 GOPs = 1.0 s
    tx_bb = assemble_ota_waveform(
        gop_iqs, tracking_pilot=args.tracking_pilot, beacon_sync=args.beacon_sync,
        beacon_pilot_dbc=args.beacon_pilot_dbc, beacon_diversity=args.beacon_diversity,
    )  # 3.0 s with padding and markers
    tx_rf = prepare_pluto_tx_iq(tx_bb)
    expected_gap_s = float(len(tx_bb) - SYNC_PAD_BEFORE_SAMPLES - SYNC_PAD_AFTER_SAMPLES - SYNC_MARKER_SAMPLES) / float(QUADRF_FS)

    probe_results = {}
    best_pol_snr = -1e9
    best_pol_png = None
    for pol in ("rhcp", "lhcp"):
        cap_bin = args.out / f"probe_{pol}.bin"
        print(f"\n=== OTA PROBE ({pol.upper()} @ 5.800 GHz | Pluto TX={args.pluto_gain} dB, QuadRF RX={args.quadrf_gain} dB) ===", flush=True)
        tx_meta, rx_meta = run_synchronized_ota_capture(
            tx_iq=tx_rf,
            pluto_uri=args.pluto_uri,
            rf_hz=args.freq_hz,
            pluto_gain_db=args.pluto_gain,
            quadrf_host=args.quadrf_host,
            quadrf_user=args.quadrf_user,
            quadrf_pass=args.quadrf_pass,
            quadrf_gain_db=args.quadrf_gain,
            quadrf_pol=pol,
            quadrf_bw_hz=args.quadrf_bw,
            decim=args.decim,
            capture_sec=6.0,
            local_bin_path=cap_bin,
            lead_in_sec=1.2,
        )
        iq_4ch, _ = load_quadrf_capture(cap_bin)
        if args.beacon_sync:
            sync_info, comb = receive_quad_rf_beacon(
                iq_4ch, rx_meta["fs_out_nom"], 4, device, args.cfo_hint_hz, diversity=args.beacon_diversity,
            )
        else:
            tracked, sync_info = synchronize_ota_capture(
                iq_4ch, rx_meta["fs_out_nom"], expected_gap_s, device,
                TRACKING_PILOT_HZ if args.tracking_pilot else None, args.cfo_hint_hz,
            )
            rx_gops = extract_resynced_4ch_gops(tracked, sync_info, 4, device)
            comb = process_ota_gops_4ch_vs_1ch(rx_gops, device)

        # Keep legacy PHY diagnostics and measure SNR on the occupied pilots.
        _, diag_4ch = demod_and_decode_stream(
            comb["iq_4ch_comb"], model, device, carrier_locked="fine_tracking" in sync_info,
        )
        _, diag_1ch = demod_and_decode_stream(
            comb["iq_best_1ch"], model, device, carrier_locked="fine_tracking" in sync_info,
        )
        s4 = float(np.mean([d["channel_snr_db"] for d in diag_4ch]))
        s1 = float(np.mean([d["channel_snr_db"] for d in diag_1ch]))
        p4 = float(np.mean([d["post_mrc_snr_db"] for d in diag_4ch]))
        inband4 = estimate_quadrf_inband_snr(comb["iq_4ch_comb"])
        inband1 = estimate_quadrf_inband_snr(comb["iq_best_1ch"])

        pol_png = args.out / f"probe_{pol}_iq_plot.png"
        save_iq_visual_plot(
            pol_png,
            iq_4ch_raw=iq_4ch,
            fs_in=sync_info["fs_in_emp"],
            sync_info=sync_info,
            comb=comb,
            title_prefix=f"Probe {pol.upper()} (Pluto {args.pluto_gain:+.0f}dB / QuadRF {args.quadrf_gain}dB)",
        )
        if inband4 > best_pol_snr:
            best_pol_snr = inband4
            best_pol_png = pol_png

        res = {
            "pol": pol,
            "peak_cs8": rx_meta["peak_cs8"],
            "clip_frac": rx_meta["clip_frac"],
            "read_errors": rx_meta["read_errors"],
            "timeouts": rx_meta["timeouts"],
            "overflows": rx_meta["overflows"],
            "queue_drops": rx_meta.get("queue_drops", 0),
            "measured_fs_out": rx_meta.get("measured_fs_out", 0.0),
            "psr_start": sync_info["psr_start"],
            "psr_end": sync_info["psr_end"],
            "cfo_init_hz": capture_cfo_hz(sync_info),
            "tracking_pilot": sync_info.get("tracking_pilot"),
            "fine_tracking": sync_info.get("fine_tracking"),
            "sync_method": sync_info.get("sync_method", "chirp_pair"),
            "verified_beacons": sync_info.get("verified_beacons", []),
            "clock_ppm": sync_info["clock_ppm"],
            "best_ch": comb["best_ch_idx"],
            "median_ch_snr_db": comb["median_ch_snr_db"],
            "inband_preamble_snr_4ch_db": inband4,
            "inband_preamble_snr_1ch_db": inband1,
            "chan_snr_4ch_db": s4,
            "chan_snr_best1ch_db": s1,
            "array_gain_db": s4 - s1,
            "post_mrc_snr_4ch_db": p4,
        }
        probe_results[pol] = res
        print(
            f"  {pol.upper()} result: peak_cs8={res['peak_cs8']} clip={max(res['clip_frac']):.4f} drops={res['queue_drops']} | "
            f"PSR=({res['psr_start']:.0f}, {res['psr_end']:.0f}) CFO={res['cfo_init_hz']:+.1f} Hz ({res['clock_ppm']:+.2f} ppm) | "
            f"Occupied pilot SNR 1ch={inband1:.2f} dB -> 4ch={inband4:.2f} dB",
            flush=True,
        )

    if best_pol_png is not None:
        (args.out / "probe_iq_plot.png").write_bytes(best_pol_png.read_bytes())

    (args.out / "probe_report.json").write_text(json.dumps(probe_results, indent=2))
    print(f"\nSaved probe report -> {args.out / 'probe_report.json'}", flush=True)


def run_decode_pipeline(
    args,
    model: QuadRFH3Codec,
    lpips_fn,
    device: torch.device,
    *,
    tx_meta: dict[str, Any],
    rx_meta: dict[str, Any],
) -> None:
    bin_path = args.out / "quadrf_ota_rx.bin"
    src_u8 = np.load(args.out / "src_frames_u8.npy")
    clean_u8 = np.load(args.out / "clean_frames_u8.npy")
    n_gops = src_u8.shape[0] // QUADRF_H3_GOP_FRAMES

    tx_bb_len = (
        SYNC_PAD_BEFORE_SAMPLES
        + SYNC_MARKER_SAMPLES
        + SYNC_GAP_SAMPLES
        + n_gops * QUADRF_GOP_SAMPLES
        + SYNC_GAP_SAMPLES
        + SYNC_MARKER_SAMPLES
        + SYNC_PAD_AFTER_SAMPLES
    )
    expected_gap_s = float(tx_bb_len - SYNC_PAD_BEFORE_SAMPLES - SYNC_PAD_AFTER_SAMPLES - SYNC_MARKER_SAMPLES) / float(QUADRF_FS)

    print("Loading 4-channel QuadRF OTA IQ & locking sync...", flush=True)
    iq_4ch, loaded_meta = load_quadrf_capture(bin_path)
    if not rx_meta:
        rx_meta = loaded_meta
    if args.beacon_sync or tx_meta.get("beacon_sync", False):
        sync_info, comb = receive_quad_rf_beacon(
            iq_4ch, rx_meta["fs_out_nom"], n_gops, device, args.cfo_hint_hz,
            diversity=args.beacon_diversity or tx_meta.get("beacon_diversity", False),
        )
    else:
        tracked, sync_info = synchronize_ota_capture(
            iq_4ch, rx_meta["fs_out_nom"], expected_gap_s, device,
            tx_meta.get("tracking_pilot_hz", TRACKING_PILOT_HZ if args.tracking_pilot else None),
            args.cfo_hint_hz,
        )
        rx_gops = extract_resynced_4ch_gops(tracked, sync_info, n_gops, device)
        del tracked
        comb = process_ota_gops_4ch_vs_1ch(rx_gops, device)
    print(f"Sync lock at {capture_cfo_hz(sync_info):+.1f} Hz, clock {sync_info['clock_ppm']:+.2f} ppm", flush=True)
    best_ch = comb["best_ch_idx"]

    print("Decoding Clean Loopback, OTA 4-Ch Beamformed, and OTA Best 1-Ch...", flush=True)
    ota_4ch_u8, diag_4ch = demod_and_decode_stream(
        comb["iq_4ch_comb"], model, device, carrier_locked="fine_tracking" in sync_info,
    )
    ota_1ch_u8, diag_1ch = demod_and_decode_stream(
        comb["iq_best_1ch"], model, device, carrier_locked="fine_tracking" in sync_info,
    )

    np.save(args.out / "ota_4ch_frames_u8.npy", ota_4ch_u8)
    np.save(args.out / "ota_1ch_frames_u8.npy", ota_1ch_u8)

    print("Scoring video quality across all frames...", flush=True)

    def _t(arr_u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(arr_u8).permute(3, 0, 1, 2).float().div_(255.0)

    def lpips_batched(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Keep the full-clip metric tensors on the host and bound GPU feature-map memory.
        return torch.cat([
            lpips_fn(r.to(device), t.to(device)).cpu()
            for r, t in zip(recon.split(16), target.split(16), strict=True)
        ])

    gt_f = _t(src_u8)
    m_clean = compute_multigop_metrics(_t(clean_u8), gt_f, lpips_batched, gop_frames=4)
    m_4ch = compute_multigop_metrics(_t(ota_4ch_u8), gt_f, lpips_batched, gop_frames=4)
    m_1ch = compute_multigop_metrics(_t(ota_1ch_u8), gt_f, lpips_batched, gop_frames=4)

    per_gop = []
    for g in range(n_gops):
        s0, s1 = g * 4, (g + 1) * 4
        row = dict(comb["per_gop"][g])
        row.update({
            "inband_preamble_snr_4ch_db": estimate_quadrf_inband_snr(comb["iq_4ch_comb"][g:g+1]),
            "inband_preamble_snr_1ch_db": estimate_quadrf_inband_snr(comb["iq_best_1ch"][g:g+1]),
            "demod_4ch_cfo_hz": diag_4ch[g]["cfo_hz"],
            "demod_4ch_chan_snr_db": diag_4ch[g]["channel_snr_db"],
            "demod_4ch_post_mrc_snr_db": diag_4ch[g]["post_mrc_snr_db"],
            "demod_1ch_chan_snr_db": diag_1ch[g]["channel_snr_db"],
            "demod_1ch_post_mrc_snr_db": diag_1ch[g]["post_mrc_snr_db"],
            "psnr_clean": psnr_np(clean_u8[s0:s1], src_u8[s0:s1]),
            "psnr_4ch": psnr_np(ota_4ch_u8[s0:s1], src_u8[s0:s1]),
            "psnr_1ch": psnr_np(ota_1ch_u8[s0:s1], src_u8[s0:s1]),
        })
        per_gop.append(row)

    snr4_mean = float(np.mean([r["demod_4ch_chan_snr_db"] for r in per_gop]))
    snr1_mean = float(np.mean([r["demod_1ch_chan_snr_db"] for r in per_gop]))
    post4_mean = float(np.mean([r["demod_4ch_post_mrc_snr_db"] for r in per_gop]))
    post1_mean = float(np.mean([r["demod_1ch_post_mrc_snr_db"] for r in per_gop]))

    report = {
        "ckpt": str(args.ckpt),
        "inference": {"merged_lora": args.merge_lora, "compiled_decoder": args.compile_decoder},
        "video": DEFAULT_SOURCE_VID,
        "seconds": int(n_gops // 4),
        "frames": int(src_u8.shape[0]),
        "gops": int(n_gops),
        "rf_config": {
            "rf_hz": rx_meta.get("freq_hz", args.freq_hz),
            "digital_if_hz": rx_meta.get("if_hz", DIGITAL_IF_HZ),
            "pluto_fs_hz": tx_meta.get("sample_rate", PLUTO_FS),
            "pluto_tx_gain_db": tx_meta.get("tx_gain_db", args.pluto_gain),
            "quadrf_gain_db": rx_meta.get("gain_db", args.quadrf_gain),
            "quadrf_pol": rx_meta.get("pol", args.quadrf_pol),
            "quadrf_bw_hz": rx_meta.get("bw_hz", args.quadrf_bw),
            "quadrf_decim": rx_meta.get("decim", args.decim),
        },
        "tx_meta": tx_meta,
        "rx_meta": {k: v for k, v in rx_meta.items() if k != "worker_log"},
        "rf_summary": {
            "f_cfo_bulk_hz": sync_info["f_cfo_bulk_hz"],
            "f_cfo_init_hz": capture_cfo_hz(sync_info),
            "f_cfo_after_tracking_hz": sync_info["f_cfo_init_hz"] if "tracking_pilot" in sync_info else None,
            "tracking_pilot": sync_info.get("tracking_pilot"),
            "fine_tracking": sync_info.get("fine_tracking"),
            "sync_method": sync_info.get("sync_method", "chirp_pair"),
            "verified_beacons": sync_info.get("verified_beacons", []),
            "clock_ppm": sync_info["clock_ppm"],
            "psr_start": sync_info["psr_start"],
            "psr_end": sync_info["psr_end"],
            "best_rx_ch": best_ch,
            "median_ch_snr_db": comb["median_ch_snr_db"],
            "inband_preamble_snr_4ch_db": estimate_quadrf_inband_snr(comb["iq_4ch_comb"]),
            "inband_preamble_snr_1ch_db": estimate_quadrf_inband_snr(comb["iq_best_1ch"]),
            "mean_4ch_chan_snr_db": snr4_mean,
            "mean_1ch_chan_snr_db": snr1_mean,
            "measured_array_gain_db": snr4_mean - snr1_mean,
            "mean_4ch_post_mrc_snr_db": post4_mean,
            "mean_1ch_post_mrc_snr_db": post1_mean,
            "max_abs_dt_samp": int(max(abs(r["dt_samp"]) for r in per_gop)),
            "residual_cfo_std_hz": float(np.std([r["demod_4ch_cfo_hz"] for r in per_gop])),
        },
        "metrics": {
            "clean_loopback": m_clean,
            "ota_4ch_beamformed": m_4ch,
            "ota_best_1ch": m_1ch,
        },
        "per_gop_telemetry": per_gop,
    }
    (args.out / "ota_report.json").write_text(json.dumps(report, indent=2))

    render_outputs(
        args.out,
        src_u8=src_u8,
        clean_u8=clean_u8,
        ota_4ch_u8=ota_4ch_u8,
        ota_1ch_u8=ota_1ch_u8,
        report=report,
        sync_info=sync_info,
        iq_4ch_raw=iq_4ch,
        comb=comb,
        fs_in=sync_info["fs_in_emp"],
        best_ch=best_ch,
        video_path=DEFAULT_SOURCE_VID,
        start_s=0.0,
        seconds=int(n_gops // 4),
    )

    print(f"\n=== {report['seconds']}s {report['rf_config']['rf_hz']/1e9:.3f} GHz OTA (512x288 @ 16 fps) ===", flush=True)
    for name, m in report["metrics"].items():
        print(
            f"  {name:22s} | PSNR {m['psnr']:5.2f} dB | SSIM {m['ssim']:.4f} | "
            f"LPIPS {m['lpips']:.4f} | Flk {m['flicker_ratio']:.2f}x | TCorr {m['temporal_corr']:.3f}",
            flush=True,
        )
    rs = report["rf_summary"]
    print(
        f"  Occupied pilot SNR    | 1-Ch {rs['inband_preamble_snr_1ch_db']:.2f} dB "
        f"-> 4-Ch {rs['inband_preamble_snr_4ch_db']:.2f} dB | "
        f"CFO={rs['f_cfo_init_hz']:+.1f} Hz | Clock={rs['clock_ppm']:+.2f} ppm | max_dt={rs['max_abs_dt_samp']} samp",
        flush=True,
    )
    print(f"Saved full OTA deliverables -> {args.out}", flush=True)


def run_30s(args, model: QuadRFH3Codec, lpips_fn, device: torch.device) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    n_frames = round(args.seconds * QUADRF_H3_FPS)
    print(f"Decoding {args.seconds}s ({n_frames} frames @ 512x288x16) from {DEFAULT_SOURCE_VID}...", flush=True)
    src_u8 = decode_ffmpeg_segment(DEFAULT_SOURCE_VID, 0.0, QUADRF_H3_FPS, 512, 288, n_frames)
    if len(src_u8) != n_frames:
        raise RuntimeError(f"Source supplied {len(src_u8)} of {n_frames} requested frames")
    print(f"Encoding {len(src_u8) // QUADRF_H3_GOP_FRAMES} GOPs with H3-QuadRF-250k...", flush=True)
    gop_iqs, clean_u8 = encode_clip_30s(src_u8, model, device)
    np.save(args.out / "src_frames_u8.npy", src_u8)
    np.save(args.out / "clean_frames_u8.npy", clean_u8)
    np.save(args.out / "tx_gop_iq.npy", gop_iqs)

    tx_bb = assemble_ota_waveform(
        gop_iqs, tracking_pilot=args.tracking_pilot, beacon_sync=args.beacon_sync,
        beacon_pilot_dbc=args.beacon_pilot_dbc, beacon_diversity=args.beacon_diversity,
    )
    print(f"Upsampling {len(tx_bb)/QUADRF_FS:.2f}s TX waveform to {PLUTO_FS/1e6:.3f} MSps (+{DIGITAL_IF_HZ/1e3:.0f} kHz IF)...", flush=True)
    tx_rf = prepare_pluto_tx_iq(tx_bb)

    cap_sec = float(len(tx_bb)) / float(QUADRF_FS) + 3.5
    tx_meta, rx_meta = run_synchronized_ota_capture(
        tx_iq=tx_rf,
        pluto_uri=args.pluto_uri,
        rf_hz=args.freq_hz,
        pluto_gain_db=args.pluto_gain,
        quadrf_host=args.quadrf_host,
        quadrf_user=args.quadrf_user,
        quadrf_pass=args.quadrf_pass,
        quadrf_gain_db=args.quadrf_gain,
        quadrf_pol=args.quadrf_pol,
        quadrf_bw_hz=args.quadrf_bw,
        decim=args.decim,
        capture_sec=cap_sec,
        local_bin_path=args.out / "quadrf_ota_rx.bin",
        lead_in_sec=1.5,
    )
    if args.tracking_pilot or args.beacon_sync:
        tx_meta["tracking_pilot_hz"] = TRACKING_PILOT_HZ
        tx_meta["tracking_pilot_dbc"] = args.beacon_pilot_dbc if args.beacon_sync else TRACKING_PILOT_DBC
        tx_meta["beacon_sync"] = args.beacon_sync
        tx_meta["beacon_diversity"] = args.beacon_diversity
    (args.out / "tx_meta.json").write_text(json.dumps(tx_meta, indent=2))
    run_decode_pipeline(args, model, lpips_fn, device, tx_meta=tx_meta, rx_meta=rx_meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["probe", "run30s", "decode-only"], required=True)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--freq-hz", type=float, default=5_800_000_000.0)
    ap.add_argument("--pluto-uri", type=str, default=DEFAULT_PLUTO_URI)
    ap.add_argument("--pluto-gain", type=float, default=-15.0)
    ap.add_argument("--quadrf-host", type=str, default=DEFAULT_QUADRF_HOST)
    ap.add_argument("--quadrf-user", type=str, default=DEFAULT_QUADRF_USER)
    ap.add_argument("--quadrf-pass", type=str, default=DEFAULT_QUADRF_PASS)
    ap.add_argument("--quadrf-gain", type=int, default=55)
    ap.add_argument("--quadrf-pol", choices=["rhcp", "lhcp"], default="rhcp")
    ap.add_argument("--quadrf-bw", type=float, default=5_000_000.0)
    ap.add_argument("--decim", type=int, default=QUADRF_DECIM)
    ap.add_argument("--tracking-pilot", action="store_true", help="Use a continuous upper-guard pilot for CFO tracking")
    ap.add_argument("--beacon-sync", action="store_true", help="Use V8 beacon and pilot-train acquisition")
    ap.add_argument("--beacon-diversity", action="store_true", help="Use coded burst timing and spread the V8 beacon across spare subcarriers")
    ap.add_argument("--beacon-pilot-dbc", type=float, default=BEACON_TRACKING_PILOT_DBC,
                    help="Upper-guard tone power relative to the beacon-mode payload")
    ap.add_argument("--cfo-hint-hz", type=float, help="Optional acquisition hint for the tracking pilot")
    ap.add_argument("--merge-lora", action="store_true", help="Fold VAE LoRA weights for faster BF16 inference")
    ap.add_argument("--compile-decoder", action="store_true", help="Use torch.compile for decoder blocks and refiner")
    args = ap.parse_args()
    if args.beacon_diversity:
        args.beacon_sync = True

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    import lpips

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    model = load_quadrf_h3_from_ckpt(args.ckpt, device)
    if args.merge_lora:
        model.merge_lora_for_inference()
    if args.compile_decoder:
        model.compile_decoder_for_inference()

    if args.mode == "probe":
        run_probe(args, model, device)
    elif args.mode == "run30s":
        run_30s(args, model, lpips_fn, device)
    elif args.mode == "decode-only":
        tx_meta_p = args.out / "tx_meta.json"
        tx_meta = json.loads(tx_meta_p.read_text()) if tx_meta_p.is_file() else {}
        run_decode_pipeline(args, model, lpips_fn, device, tx_meta=tx_meta, rx_meta={})


if __name__ == "__main__":
    main()
