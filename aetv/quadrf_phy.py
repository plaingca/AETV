"""5.8 GHz Narrowband Beamformed QuadRF PHY, DFT-s-OFDM Modem, and RF Channel Simulator.

Designed specifically for the ScaleRF QuadRF 4x4 MIMO SDR / phased-array tile:
  - 4 coherent TX/RX chains (MAX2850 / MAX2851) + 4x 1W SE5003L SiGe PAs (+30 dBm/ch)
  - 4x4 TX/RX ULA beamforming (+12 dBi / +11 dBi net array gain, +47 dBm EIRP)
  - Low receiver noise figure (NF = 1.3 dB) + 40 MHz MEMS TCXO reference
  - 256 kHz baseband IQ (<= 198 kHz OBW99, df = 2.0 kHz, N_cp = 16 = 62.5 us / 18.75 km)
  - Low-PAPR DFT-s-OFDM (SC-FDMA) waveform + 4x time-frequency interleaved MRC spreading
  - Exact 250.000 ms GOP = 64,000 complex64 IQ samples carrying 19,056 JSCC floats/GOP
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 5.8 GHz QuadRF Narrowband Waveform Numerology (BAND_Q250)
# ---------------------------------------------------------------------------

QUADRF_FS = 256_000                 # Baseband IQ sample rate (Hz)
QUADRF_RF_HZ = 5_800_000_000.0      # Nominal 5.8 GHz carrier frequency
QUADRF_NFFT = 128                   # IFFT/FFT size -> df = 2,000 Hz subcarrier spacing
QUADRF_NCP = 16                     # Cyclic prefix = 62.5 us (~18.75 km excess delay)
QUADRF_NSYM = QUADRF_NFFT + QUADRF_NCP  # 144 samples = 562.5 us per symbol
QUADRF_NACTIVE = 96                 # k in [-48..-1, +1..+48] -> 192 kHz nominal / <= 198 kHz OBW99

# Exact 250.000 ms GOP = 64,000 complex64 IQ samples:
#   2 ZC preamble symbols + 44 slots * (1 DMRS + 9 data) + 1 closing slot * (1 DMRS + 1 data) + 64 guard
QUADRF_PREAMBLE_SYMS = 2
QUADRF_NUM_SLOTS = 44
QUADRF_DATA_PER_SLOT = 9
QUADRF_DATA_SYMS = QUADRF_NUM_SLOTS * QUADRF_DATA_PER_SLOT + 1   # 397 data symbols
QUADRF_PILOT_SYMS = QUADRF_NUM_SLOTS + 1                          # 45 DMRS pilots (every 5.625 ms)
QUADRF_TOTAL_SYMS = QUADRF_PREAMBLE_SYMS + QUADRF_DATA_SYMS + QUADRF_PILOT_SYMS  # 444 symbols
QUADRF_GUARD_SAMPLES = 64
QUADRF_GOP_SAMPLES = QUADRF_TOTAL_SYMS * QUADRF_NSYM + QUADRF_GUARD_SAMPLES      # 64,000 exact

QUADRF_WIRE_FLOATS = QUADRF_DATA_SYMS * QUADRF_NACTIVE * 2        # 76,224 real wire floats/GOP
QUADRF_DIVERSITY = 4
QUADRF_LATENTS_PER_GOP = QUADRF_WIRE_FLOATS // QUADRF_DIVERSITY   # 19,056 informative JSCC floats/GOP

# Subcarrier bins ordered k = -48..-1, +1..+48 (mod 128); DC bin 0 strictly nulled.
_ACTIVE_KS = np.concatenate([np.arange(-48, 0), np.arange(1, 49)])
QUADRF_ACTIVE_BINS = (_ACTIVE_KS % QUADRF_NFFT).astype(np.int64)
# Far outer guard bins (k in [-63..-56, +56..+63]) for clean noise floor estimation
_GUARD_KS = np.concatenate([np.arange(-63, -55), np.arange(56, 64)])
QUADRF_NOISE_BINS = (_GUARD_KS % QUADRF_NFFT).astype(np.int64)


@dataclass(frozen=True)
class QuadRFBandSpec:
    name: str = "Q250"
    rf_hz: float = QUADRF_RF_HZ
    fs: int = QUADRF_FS
    nfft: int = QUADRF_NFFT
    ncp: int = QUADRF_NCP
    nsym: int = QUADRF_NSYM
    nactive: int = QUADRF_NACTIVE
    preamble_syms: int = QUADRF_PREAMBLE_SYMS
    pilot_syms: int = QUADRF_PILOT_SYMS
    data_syms: int = QUADRF_DATA_SYMS
    total_syms: int = QUADRF_TOTAL_SYMS
    guard_samples: int = QUADRF_GUARD_SAMPLES
    gop_samples: int = QUADRF_GOP_SAMPLES
    diversity: int = QUADRF_DIVERSITY
    wire_floats: int = QUADRF_WIRE_FLOATS
    latents_per_gop: int = QUADRF_LATENTS_PER_GOP


BAND_Q250 = QuadRFBandSpec()


# ---------------------------------------------------------------------------
# Deterministic Frame Layout, Zadoff-Chu Pilots, and 4x Time-Freq Interleaver
# ---------------------------------------------------------------------------

def _build_layout() -> dict[str, np.ndarray]:
    pilot_pos: list[int] = []
    data_pos: list[int] = []
    sym_idx = QUADRF_PREAMBLE_SYMS
    slot_data_counts = (6, 8, 10, 12)  # Adjacent DMRS gaps cycle [7, 9, 11, 13] -> breaks 177.8 Hz comb alias
    for slot_idx in range(QUADRF_NUM_SLOTS):
        pilot_pos.append(sym_idx)
        sym_idx += 1
        for _ in range(slot_data_counts[slot_idx % 4]):
            data_pos.append(sym_idx)
            sym_idx += 1
    pilot_pos.append(sym_idx)
    sym_idx += 1
    data_pos.append(sym_idx)
    sym_idx += 1
    assert sym_idx == QUADRF_TOTAL_SYMS
    assert len(pilot_pos) == QUADRF_PILOT_SYMS
    assert len(data_pos) == QUADRF_DATA_SYMS

    # Interpolation weights mapping 45 pilot estimates -> 397 data symbols in time
    p_arr = np.asarray(pilot_pos, dtype=np.int64)
    d_arr = np.asarray(data_pos, dtype=np.int64)
    p_left = np.empty(len(d_arr), dtype=np.int64)
    p_right = np.empty(len(d_arr), dtype=np.int64)
    w_right = np.empty(len(d_arr), dtype=np.float32)
    for i, d in enumerate(d_arr):
        idx = int(np.searchsorted(p_arr, d, side="right")) - 1
        idx = max(0, min(idx, len(p_arr) - 1))
        if idx == len(p_arr) - 1:
            p_left[i] = idx
            p_right[i] = idx
            w_right[i] = 0.0
        else:
            p_left[i] = idx
            p_right[i] = idx + 1
            w_right[i] = float(d - p_arr[idx]) / float(p_arr[idx + 1] - p_arr[idx])

    # Zadoff-Chu sequence N_zc=97 truncated to 96 subcarriers (root u=29)
    n_zc = 97
    u_zc = 29
    m = np.arange(QUADRF_NACTIVE, dtype=np.float64)
    zc = np.exp(-1j * np.pi * u_zc * m * (m + 1.0) / float(n_zc)).astype(np.complex64)

    # 4x Time-Frequency Interleaver over the 397 * 96 = 38,112 complex REs:
    # 4 * 9,528 == 38,112 exact. Quarter b occupies RE block [b*9528 : (b+1)*9528]
    # (~62 ms temporal separation per branch) with per-branch frequency/symbol shuffle.
    n_cplx = QUADRF_LATENTS_PER_GOP // 2  # 9,528 complex elements per copy
    rng = np.random.default_rng(20261201)
    re_map = np.empty((QUADRF_DIVERSITY, n_cplx), dtype=np.int64)
    re_sign = np.empty((QUADRF_DIVERSITY, n_cplx), dtype=np.float32)
    for b in range(QUADRF_DIVERSITY):
        perm = rng.permutation(n_cplx) + b * n_cplx
        re_map[b] = perm
        re_sign[b] = rng.choice([-1.0, 1.0], size=n_cplx).astype(np.float32)

    return {
        "pilot_pos": p_arr,
        "data_pos": d_arr,
        "p_left": p_left,
        "p_right": p_right,
        "w_right": w_right,
        "zc": zc,
        "re_map": re_map,       # (4, 9528)
        "re_sign": re_sign,     # (4, 9528)
    }


_LAYOUT = _build_layout()
_DEVICE_CACHE: dict[tuple[str, int], dict[str, torch.Tensor]] = {}


def _get_tensors(device: torch.device) -> dict[str, torch.Tensor]:
    key = (device.type, device.index if device.index is not None else -1)
    cached = _DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        pilot_pos = torch.from_numpy(_LAYOUT["pilot_pos"].copy()).to(device=device, dtype=torch.long)
        all_pilot_pos = torch.cat([torch.tensor([0, 1], device=device, dtype=torch.long), pilot_pos])
        all_pilot_gaps_sec = (all_pilot_pos[1:] - all_pilot_pos[:-1]).float() * (float(QUADRF_NSYM) / float(QUADRF_FS))
        cfo_df_grid = torch.linspace(-750.0, 750.0, 151, device=device, dtype=torch.float32)
        cfo_phase_mat = torch.exp(-2j * math.pi * all_pilot_gaps_sec.unsqueeze(1) * cfo_df_grid.unsqueeze(0)).to(
            torch.complex64
        )
        t_all_pilots = (
            (all_pilot_pos.view(1, -1, 1) * QUADRF_NSYM + QUADRF_NCP)
            + torch.arange(QUADRF_NFFT, device=device, dtype=torch.long).view(1, 1, -1)
        ).float() / float(QUADRF_FS)
        t = {
            "active_bins": torch.from_numpy(QUADRF_ACTIVE_BINS.copy()).to(device=device, dtype=torch.long),
            "noise_bins": torch.from_numpy(QUADRF_NOISE_BINS.copy()).to(device=device, dtype=torch.long),
            "pilot_pos": pilot_pos,
            "all_pilot_pos": all_pilot_pos,
            "all_pilot_gaps_sec": all_pilot_gaps_sec,
            "cfo_df_grid": cfo_df_grid,
            "cfo_phase_mat": cfo_phase_mat,
            "t_all_pilots": t_all_pilots,
            "data_pos": torch.from_numpy(_LAYOUT["data_pos"].copy()).to(device=device, dtype=torch.long),
            "p_left": torch.from_numpy(_LAYOUT["p_left"].copy()).to(device=device, dtype=torch.long),
            "p_right": torch.from_numpy(_LAYOUT["p_right"].copy()).to(device=device, dtype=torch.long),
            "w_right": torch.from_numpy(_LAYOUT["w_right"].copy()).to(device=device, dtype=torch.float32),
            "zc": torch.from_numpy(_LAYOUT["zc"].copy()).to(device=device, dtype=torch.complex64),
            "re_map": torch.from_numpy(_LAYOUT["re_map"].copy()).to(device=device, dtype=torch.long),
            "re_sign": torch.from_numpy(_LAYOUT["re_sign"].copy()).to(device=device, dtype=torch.float32),
        }
    _DEVICE_CACHE[key] = t
    return t


def _as_batch_latents(y_lat: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, bool]:
    if isinstance(y_lat, np.ndarray):
        t = torch.from_numpy(y_lat).float()
    else:
        t = y_lat.float()
    squeeze = t.ndim == 1
    if squeeze:
        t = t.unsqueeze(0)
    if t.shape[-1] != QUADRF_LATENTS_PER_GOP:
        raise ValueError(f"Expected last dim={QUADRF_LATENTS_PER_GOP}, got {tuple(t.shape)}")
    return t, squeeze


# ---------------------------------------------------------------------------
# Link Budget & RF Utilities (ScaleRF QuadRF 5.8 GHz)
# ---------------------------------------------------------------------------

def quadrf_link_budget_table(
    *,
    eirp_dbm: float = 47.0,
    rx_gain_dbi: float = 11.0,
    noise_figure_db: float = 1.3,
    occ_bw_hz: float = 192_000.0,
    rf_hz: float = QUADRF_RF_HZ,
    fade_margin_db: float = 0.0,
) -> list[dict[str, float]]:
    """Compute exact 5.8 GHz Friis range vs SNR for QuadRF (`+47 dBm` EIRP TX).

    Defaults reflect QuadRF-to-QuadRF coherent 4x4 beamforming:
      - TX: 4 x 1W (+30 dBm) + 5 dBi patch + 6 dB array factor (+6 dB coherent) = +47 dBm EIRP
      - RX: 5 dBi patch + 6 dB 4x array factor = +11 dBi effective RX gain, NF = 1.3 dB
    """
    thermal_dbm_hz = -174.0
    noise_floor_dbm = thermal_dbm_hz + 10.0 * math.log10(occ_bw_hz) + noise_figure_db
    wl_m = 299_792_458.0 / rf_hz
    c_fspl = 20.0 * math.log10(4.0 * math.pi / wl_m)  # FSPL at d = 1 m (~47.7 dB at 5.8 GHz)
    rows = []
    for snr_db in (-6.0, -3.0, 0.0, 3.0, 6.0, 12.0, 18.0):
        max_path_loss_db = eirp_dbm + rx_gain_dbi - (noise_floor_dbm + snr_db) - fade_margin_db
        d_m = 10.0 ** ((max_path_loss_db - c_fspl) / 20.0)
        rows.append(
            {
                "snr_db": snr_db,
                "noise_floor_dbm": noise_floor_dbm,
                "max_path_loss_db": max_path_loss_db,
                "range_km": d_m / 1000.0,
            }
        )
    return rows


def measure_iq_obw99_and_papr(iq: torch.Tensor | np.ndarray, fs: int = QUADRF_FS) -> tuple[float, float]:
    """Return `(obw99_hz, papr999_db)` for complex baseband IQ `(..., N)`."""
    x = torch.from_numpy(iq) if isinstance(iq, np.ndarray) else iq
    with torch.amp.autocast("cuda", enabled=False):
        xf = x.to(torch.complex64).reshape(-1, x.shape[-1])
        # Instantaneous power -> 99.9th percentile PAPR (standard PA metric)
        pwr = (xf.real.pow(2) + xf.imag.pow(2)).reshape(-1)
        p_mean = pwr.mean().clamp_min(1e-12)
        p_999 = torch.quantile(pwr, 0.999)
        papr_db = float(10.0 * torch.log10((p_999 / p_mean).clamp_min(1.0)).item())

        # PSD via Hann-windowed FFT -> OBW99 (0.5%..99.5% energy bounds)
        n = xf.shape[-1]
        win = torch.hann_window(n, device=xf.device, dtype=torch.float32)
        spec = torch.fft.fftshift(torch.fft.fft(xf * win, dim=-1), dim=-1)
        psd = (spec.real.pow(2) + spec.imag.pow(2)).mean(dim=0)
        freqs = torch.fft.fftshift(torch.fft.fftfreq(n, d=1.0 / float(fs))).to(xf.device)
        cdf = torch.cumsum(psd, dim=0) / psd.sum().clamp_min(1e-12)
        lo_idx = int(torch.searchsorted(cdf, torch.tensor(0.005, device=xf.device)).clamp(0, n - 1).item())
        hi_idx = int(torch.searchsorted(cdf, torch.tensor(0.995, device=xf.device)).clamp(0, n - 1).item())
        obw99_hz = float((freqs[hi_idx] - freqs[lo_idx]).abs().item())
    return obw99_hz, papr_db


# ---------------------------------------------------------------------------
# Low-PAPR DFT-s-OFDM Modulator & Demodulator (Real-Time QuadRF Baseband)
# ---------------------------------------------------------------------------

def modulate_quadrf_gop(
    y_lat: torch.Tensor | np.ndarray,
    *,
    waveform_mode: str = "dfts_ofdm",
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
    """Modulate `(B, 19056)` or `(19056,)` JSCC latents into `(B, 64000)` `complex64` IQ."""
    is_np = isinstance(y_lat, np.ndarray)
    lat_t, squeezed = _as_batch_latents(y_lat)
    b = lat_t.shape[0]
    dev = lat_t.device
    tbl = _get_tensors(dev)

    with torch.amp.autocast("cuda", enabled=False):
        # 1. RMS-normalize JSCC latent vector, then map to 9,528 complex symbols * sqrt(2)
        rms_lat = torch.sqrt(lat_t.pow(2).mean(dim=1, keepdim=True) + 1e-6)
        lat_n = lat_t / rms_lat
        s_in = torch.complex(lat_n[:, 0::2], lat_n[:, 1::2]) / math.sqrt(2.0)

        # 2. 4x time-frequency interleaved spreading into 397 * 96 = 38,112 REs
        re_flat = torch.empty((b, QUADRF_DATA_SYMS * QUADRF_NACTIVE), device=dev, dtype=torch.complex64)
        re_flat[:, tbl["re_map"]] = (s_in.unsqueeze(1) * tbl["re_sign"].unsqueeze(0))
        d_grid = re_flat.view(b, QUADRF_DATA_SYMS, QUADRF_NACTIVE)  # (B, 397, 96)

        # 3. Optional DFT-s-OFDM unitary 96-pt precoding (reduces PAPR by ~2 dB on bounded envelopes)
        if waveform_mode == "dfts_ofdm":
            d_freq = torch.fft.fftshift(torch.fft.fft(d_grid, dim=-1), dim=-1) / math.sqrt(float(QUADRF_NACTIVE))
        elif waveform_mode == "ofdm":
            d_freq = d_grid
        else:
            raise ValueError(f"Unknown waveform_mode={waveform_mode!r}")

        # 4. Assemble full 444 x 128 frequency grid (DC=0 and outer guards=0)
        freq_grid = torch.zeros((b, QUADRF_TOTAL_SYMS, QUADRF_NFFT), device=dev, dtype=torch.complex64)
        zc_p = tbl["zc"].view(1, 1, QUADRF_NACTIVE)
        ab = tbl["active_bins"]
        freq_grid[:, 0:QUADRF_PREAMBLE_SYMS, ab] = zc_p
        freq_grid[:, tbl["pilot_pos"].unsqueeze(1), ab.unsqueeze(0)] = zc_p
        freq_grid[:, tbl["data_pos"].unsqueeze(1), ab.unsqueeze(0)] = d_freq

        # 5. Orthogonal 128-pt IFFT (unitary normalization * sqrt(128)) + 16-sample cyclic prefix + 64 guard
        time_syms = torch.fft.ifft(freq_grid, dim=-1) * math.sqrt(float(QUADRF_NFFT))  # (B, 444, 128)
        cp = time_syms[:, :, -QUADRF_NCP:]
        with_cp = torch.cat([cp, time_syms], dim=-1).reshape(b, QUADRF_TOTAL_SYMS * QUADRF_NSYM)  # 63,936
        # Raised-cosine taper on trailing guard boundary
        guard = torch.zeros((b, QUADRF_GUARD_SAMPLES), device=dev, dtype=torch.complex64)
        iq = torch.cat([with_cp, guard], dim=-1)  # (B, 64,000)

        # Normalize GOP IQ to exact unit RMS power
        rms_iq = torch.sqrt((iq.real.pow(2) + iq.imag.pow(2)).mean(dim=1, keepdim=True) + 1e-8)
        iq = iq / rms_iq

    out = iq[0] if squeezed else iq
    if is_np:
        out = out.cpu().numpy()
    if return_stats:
        obw, papr = measure_iq_obw99_and_papr(iq)
        return out, {"obw99_hz": obw, "papr_db": papr, "rms_lat": float(rms_lat.mean().item())}
    return out


def _estimate_cfo_hz(
    time_syms_cp: torch.Tensor,
    tbl: dict[str, torch.Tensor],
    *,
    coarse_cfo: bool = True,
) -> torch.Tensor:
    """Three-stage CFO estimator: 47-pilot ±20 kHz coarse FFT, ±750 Hz staggered vernier, 2x Newton ML."""
    b = time_syms_cp.shape[0]
    p_all = time_syms_cp[:, tbl["all_pilot_pos"], QUADRF_NCP:]  # (B, 47, 128)
    zc_conj = tbl["zc"].conj().view(1, 1, -1)
    active_bins = tbl["active_bins"]
    t_all = tbl["t_all_pilots"]
    gaps_sec = tbl["all_pilot_gaps_sec"]

    # Stage 1: 47-pilot non-coherent 2x-oversampled FFT (±20 kHz, 1,000 Hz steps)
    if coarse_cfo:
        y_all_zp = torch.fft.fft(torch.cat([p_all, torch.zeros_like(p_all)], dim=-1), dim=-1)  # (B, 47, 256)
        shifts = torch.arange(-20, 21, device=p_all.device, dtype=torch.long)  # 41 hypotheses
        bins_2x = ((2 * active_bins).unsqueeze(0) + shifts.unsqueeze(1)) % (2 * QUADRF_NFFT)  # (41, 96)
        cand = y_all_zp[:, :, bins_2x]  # (B, 47, 41, 96)
        corr = (cand * zc_conj.unsqueeze(2)).sum(dim=-1)  # (B, 47, 41)
        mag2 = (corr.real.pow(2) + corr.imag.pow(2)).sum(dim=1)  # (B, 41)
        best_idx = mag2.argmax(dim=1)
        f_coarse = shifts[best_idx].float() * (float(QUADRF_FS) / float(2 * QUADRF_NFFT))
    else:
        f_coarse = torch.zeros(b, device=p_all.device, dtype=torch.float32)

    # Stage 2: Vernier multi-baseline coherent search over f_coarse ± 750 Hz (10 Hz spacing)
    p_d1 = p_all * torch.exp(-2j * math.pi * f_coarse.view(b, 1, 1) * t_all)
    h1 = torch.fft.fft(p_d1, dim=-1)[:, :, active_bins] * zc_conj  # (B, 47, 96)
    c1 = (h1[:, :-1, :].conj() * h1[:, 1:, :]).sum(dim=-1)  # (B, 46)
    scores = (c1.unsqueeze(-1) * tbl["cfo_phase_mat"].unsqueeze(0)).real.sum(dim=1)  # (B, 151)
    f_est = f_coarse + tbl["cfo_df_grid"][scores.argmax(dim=1)]

    # Stage 3: 2-step Newton-Raphson ML polish across staggered adjacent baselines
    for _ in range(2):
        p_d2 = p_all * torch.exp(-2j * math.pi * f_est.view(b, 1, 1) * t_all)
        h2 = torch.fft.fft(p_d2, dim=-1)[:, :, active_bins] * zc_conj
        c2 = (h2[:, :-1, :].conj() * h2[:, 1:, :]).sum(dim=-1)  # (B, 46)
        num = (gaps_sec.view(1, -1) * c2.imag).sum(dim=-1)
        den = (2.0 * math.pi * (gaps_sec.pow(2).view(1, -1) * c2.real).sum(dim=-1)).clamp(min=1e-9)
        f_est = f_est + (num / den).clamp(-50.0, 50.0)

    return f_est.detach()


def demodulate_quadrf_gop(
    iq_rx: torch.Tensor | np.ndarray,
    *,
    waveform_mode: str = "dfts_ofdm",
    coarse_cfo: bool = True,
    cfo_correct: bool = True,
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray, dict[str, float]]:
    """Demodulate `(B, 64000)` or `(64000,)` `complex64` IQ into MRC `(y_lat_19056, w_lat_19056, diag)`."""
    is_np = isinstance(iq_rx, np.ndarray)
    x = torch.from_numpy(iq_rx) if is_np else iq_rx
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)
    if x.shape[-1] != QUADRF_GOP_SAMPLES:
        raise ValueError(f"Expected {QUADRF_GOP_SAMPLES} samples, got {tuple(x.shape)}")

    dev = x.device
    tbl = _get_tensors(dev)
    b = x.shape[0]

    with torch.amp.autocast("cuda", enabled=False):
        iq_body = x[:, : QUADRF_TOTAL_SYMS * QUADRF_NSYM].to(torch.complex64)
        # Re-normalize by active payload amplitude scale matching modulator
        # (modulator normalizes entire 64,000-sample GOP including 64 zero guard samples)
        scale_guard = math.sqrt(float(QUADRF_GOP_SAMPLES) / float(QUADRF_TOTAL_SYMS * QUADRF_NSYM))
        syms_cp = iq_body.reshape(b, QUADRF_TOTAL_SYMS, QUADRF_NSYM)

        if cfo_correct:
            with torch.no_grad():
                f_cfo = _estimate_cfo_hz(syms_cp, tbl, coarse_cfo=coarse_cfo)
            t_all = (torch.arange(QUADRF_TOTAL_SYMS * QUADRF_NSYM, device=dev, dtype=torch.float32) / float(QUADRF_FS))
            derot = torch.exp((-2j * math.pi) * f_cfo.view(b, 1) * t_all.view(1, -1))
            iq_derot = iq_body * derot
            syms_cp = iq_derot.reshape(b, QUADRF_TOTAL_SYMS, QUADRF_NSYM)
        else:
            f_cfo = torch.zeros(b, device=dev, dtype=torch.float32)

        # Strip CP, FFT, normalize by unitary 1/sqrt(N_fft), restore TX active subcarrier gain
        fft_grid = torch.fft.fft(syms_cp[:, :, QUADRF_NCP:], dim=-1) / math.sqrt(float(QUADRF_NFFT))
        tx_norm_gain = math.sqrt(float(QUADRF_NACTIVE) / float(QUADRF_NFFT)) / scale_guard
        fft_grid = fft_grid * tx_norm_gain

        # Noise variance from outer guard bins k in [-63..-56, +56..+63] (zero signal/PA spillover)
        n_re = fft_grid[:, QUADRF_PREAMBLE_SYMS:, tbl["noise_bins"]]
        n_pwr = (n_re.real.pow(2) + n_re.imag.pow(2)).mean(dim=-1, keepdim=True)  # (B, 442, 1)
        sigma2_sym = n_pwr.clamp_min(1e-7)
        sigma2_gop = sigma2_sym.median(dim=1, keepdim=True).values

        # Extract 45 DMRS pilots -> LS channel estimate + 7-tap freq & 3-tap time smoothing + linear time interp
        y_pilots = fft_grid[:, tbl["pilot_pos"], :][:, :, tbl["active_bins"]]  # (B, 45, 96)
        h_pilots = y_pilots * tbl["zc"].conj().view(1, 1, -1)
        # 7-tap frequency smoothing [0.06, 0.12, 0.20, 0.24, 0.20, 0.12, 0.06] edge-replicated
        h_fpad = torch.cat(
            [h_pilots[:, :, :1].expand(-1, -1, 3), h_pilots, h_pilots[:, :, -1:].expand(-1, -1, 3)],
            dim=-1,
        )
        h_freq = (
            0.06 * h_fpad[:, :, :-6]
            + 0.12 * h_fpad[:, :, 1:-5]
            + 0.20 * h_fpad[:, :, 2:-4]
            + 0.24 * h_fpad[:, :, 3:-3]
            + 0.20 * h_fpad[:, :, 4:-2]
            + 0.12 * h_fpad[:, :, 5:-1]
            + 0.06 * h_fpad[:, :, 6:]
        )
        # Gentle 3-tap time smoothing [0.15, 0.70, 0.15] edge-replicated
        h_tpad = torch.cat([h_freq[:, :1, :], h_freq, h_freq[:, -1:, :]], dim=1)
        h_smooth = 0.15 * h_tpad[:, :-2, :] + 0.70 * h_tpad[:, 1:-1, :] + 0.15 * h_tpad[:, 2:, :]

        h_left = h_smooth[:, tbl["p_left"], :]
        h_right = h_smooth[:, tbl["p_right"], :]
        wr = tbl["w_right"].view(1, QUADRF_DATA_SYMS, 1)
        h_data = (1.0 - wr) * h_left + wr * h_right  # (B, 397, 96)

        # Data noise estimate: blend smoothed guard-bin floor with GOP median for robustness vs burst
        sigma2_d = 0.7 * sigma2_gop + 0.3 * sigma2_sym[:, tbl["data_pos"] - QUADRF_PREAMBLE_SYMS, :]
        # Per-subcarrier MMSE FDE
        h_pwr = (h_data.real.pow(2) + h_data.imag.pow(2))
        denom = h_pwr + sigma2_d + 1e-6
        w_fde = h_data.conj() / denom
        y_data_f = fft_grid[:, tbl["data_pos"], :][:, :, tbl["active_bins"]]
        s_eq_f = y_data_f * w_fde  # (B, 397, 96)

        alpha_k = (h_pwr / denom).clamp(1e-4, 0.9999)  # MMSE bias / subcarrier SNR fraction
        if waveform_mode == "dfts_ofdm":
            s_eq = torch.fft.ifft(torch.fft.ifftshift(s_eq_f, dim=-1), dim=-1) * math.sqrt(float(QUADRF_NACTIVE))
            # Unbiased post-MMSE SINR across the 96-subcarrier IDFT block
            alpha_sym = alpha_k.mean(dim=-1, keepdim=True).expand(-1, -1, QUADRF_NACTIVE)
            # Bias compensation divides by alpha_sym so E[s_eq | s] = s
            s_eq = s_eq / alpha_sym.clamp_min(0.05)
            gamma_re = (alpha_sym / (1.0 - alpha_sym + 1e-5)).clamp(1e-4, 1e4)
        else:
            s_eq = s_eq_f / alpha_k.clamp_min(0.05)
            gamma_re = (alpha_k / (1.0 - alpha_k + 1e-5)).clamp(1e-4, 1e4)

        w_re = gamma_re / (1.0 + gamma_re)  # (B, 397, 96) reliability in (0, 1)

        # 4x Time-Frequency MRC Unspreading + Noisy Huber Outlier Rejection
        s_flat = s_eq.reshape(b, QUADRF_DATA_SYMS * QUADRF_NACTIVE)
        g_flat = gamma_re.reshape(b, QUADRF_DATA_SYMS * QUADRF_NACTIVE)
        w_flat = w_re.reshape(b, QUADRF_DATA_SYMS * QUADRF_NACTIVE)

        s_br = s_flat[:, tbl["re_map"]] * tbl["re_sign"].unsqueeze(0)  # (B, 4, 9528)
        g_br = g_flat[:, tbl["re_map"]]
        w_br = w_flat[:, tbl["re_map"]]

        # Convert complex symbols back to real pairs scaled by sqrt(2) matching unit-RMS latents
        y_real_br = torch.stack([s_br.real, s_br.imag], dim=-1).reshape(b, QUADRF_DIVERSITY, QUADRF_LATENTS_PER_GOP) * math.sqrt(2.0)
        g_real_br = g_br.unsqueeze(-1).expand(-1, -1, -1, 2).reshape(b, QUADRF_DIVERSITY, QUADRF_LATENTS_PER_GOP)
        w_real_br = w_br.unsqueeze(-1).expand(-1, -1, -1, 2).reshape(b, QUADRF_DIVERSITY, QUADRF_LATENTS_PER_GOP)

        # Huber outlier guard on noisy branches (suppresses extreme equalizer noise spikes)
        is_noisy = w_real_br < 0.98
        huber = torch.where(is_noisy, (20.25 / (y_real_br.pow(2) + 1e-6)).clamp_max(1.0), torch.ones_like(y_real_br))
        g_eff = g_real_br * huber
        y_clamped = torch.where(is_noisy, y_real_br.clamp(-4.5, 4.5), y_real_br)

        g_sum = g_eff.sum(dim=1)
        y_mrc = (y_clamped * g_eff).sum(dim=1) / (g_sum + 1e-4)
        w_mrc = (g_sum / (1.0 + g_sum)).clamp(0.0, 1.0)

        snr_chan_db = float((10.0 * torch.log10((h_pwr.mean() / sigma2_d.mean()).clamp_min(1e-6))).item())
        snr_post_db = float((10.0 * torch.log10(g_sum.mean().clamp_min(1e-6))).item())
        diag = {
            "cfo_hz": float(f_cfo.mean().item()),
            "channel_snr_db": snr_chan_db,
            "post_mrc_snr_db": snr_post_db,
            "mean_w_mrc": float(w_mrc.mean().item()),
        }

    if squeeze:
        y_mrc = y_mrc[0]
        w_mrc = w_mrc[0]
    if is_np:
        y_mrc = y_mrc.cpu().numpy()
        w_mrc = w_mrc.cpu().numpy()
    return y_mrc, w_mrc, diag


# ---------------------------------------------------------------------------
# Differentiable 5.8 GHz QuadRF Beamformed Channel (Rapp PA + Fading + Burst)
# ---------------------------------------------------------------------------

@dataclass
class QuadRFChannelConfig:
    snr_db_range: tuple[float, float] = (-7.5, 15.0)
    p_fading: float = 0.75
    rician_k_db_range: tuple[float, float] = (-12.0, 10.0)
    doppler_spread_hz_range: tuple[float, float] = (5.0, 90.0)
    cfo_hz_range: tuple[float, float] = (-500.0, 500.0)
    beam_jitter_deg_range: tuple[float, float] = (0.0, 12.0)
    pa_ibo_db: float = 5.5              # SE5003L back-off relative to saturation A_sat
    pa_rapp_p: float = 2.5
    p_phase_noise: float = 0.70
    phase_noise_lw_hz: float = 2.0      # Residual locked 40 MHz MEMS PLL phase wander across 5.6 ms pilots
    p_burst: float = 0.15
    burst_frac_range: tuple[float, float] = (0.12, 0.25)  # 30..62.5 ms beam drop / burst
    n_tx_ant: int = 4
    n_rx_ant: int = 4


class QuadRFChannel(nn.Module):
    """End-to-end differentiable 5.8 GHz QuadRF 4x4 beamformed IQ channel."""

    def __init__(self, cfg: QuadRFChannelConfig | None = None, *, waveform_mode: str = "dfts_ofdm"):
        super().__init__()
        self.cfg = cfg or QuadRFChannelConfig()
        self.waveform_mode = str(waveform_mode)

    @staticmethod
    def rapp_pa(iq: torch.Tensor, *, ibo_db: float = 5.5, p: float = 2.5) -> torch.Tensor:
        """Apply SE5003L SiGe PA Rapp AM-AM saturation nonlinearity to unit-RMS complex IQ."""
        a_sat = 10.0 ** (float(ibo_db) / 20.0)
        amp = torch.sqrt(iq.real.pow(2) + iq.imag.pow(2) + 1e-12)
        gain = 1.0 / (1.0 + (amp / a_sat).pow(2.0 * float(p))).pow(1.0 / (2.0 * float(p)))
        out = iq * gain
        rms = torch.sqrt((out.real.pow(2) + out.imag.pow(2)).mean(dim=-1, keepdim=True) + 1e-8)
        return out / rms

    @staticmethod
    def _ula_steering(theta_rad: torch.Tensor, n_ant: int) -> torch.Tensor:
        """Half-wavelength ULA array response `(..., n_ant)` normalized by 1/sqrt(n_ant)."""
        idx = torch.arange(n_ant, device=theta_rad.device, dtype=torch.float32)
        phase = math.pi * idx.view(*([1] * theta_rad.ndim), n_ant) * torch.sin(theta_rad).unsqueeze(-1)
        return torch.complex(torch.cos(phase), torch.sin(phase)) / math.sqrt(float(n_ant))

    def transmit_iq_through_rf(
        self,
        iq_tx: torch.Tensor,
        *,
        snr_db: torch.Tensor | float | None = None,
        fading_mask: torch.Tensor | bool | None = None,
        k_db: float | None = None,
        doppler_hz: float | None = None,
        cfo_hz: float | None = None,
        beam_jitter_deg: float | None = None,
        burst_mask: torch.Tensor | bool | None = None,
        apply_pa: bool = True,
        cfo_correct: bool = True,
        coarse_cfo: bool = True,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Pass `(B, 64000)` `complex64` IQ through 4x4 beamformed 5.8 GHz channel & demodulate."""
        b = iq_tx.shape[0]
        dev = iq_tx.device
        gen = torch.Generator(device=dev).manual_seed(seed) if seed is not None else None
        cfg = self.cfg

        def _rand(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.rand(shape, device=dev, generator=gen, dtype=torch.float32)

        def _randn(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.randn(shape, device=dev, generator=gen, dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=False):
            x = iq_tx.to(torch.complex64)
            # 1. Per-element SE5003L PA nonlinearity before array launch
            if apply_pa:
                x = self.rapp_pa(x, ibo_db=cfg.pa_ibo_db, p=cfg.pa_rapp_p)

            # 2. Sample channel parameters per GOP in batch
            if snr_db is None:
                lo, hi = cfg.snr_db_range
                snr_t = lo + _rand((b, 1)) * (hi - lo)
            elif isinstance(snr_db, (int, float)):
                snr_t = torch.full((b, 1), float(snr_db), device=dev, dtype=torch.float32)
            else:
                snr_t = snr_db.float().to(dev).view(b, 1)

            if fading_mask is None:
                use_fade = _rand((b, 1)) < cfg.p_fading
            elif isinstance(fading_mask, bool):
                use_fade = torch.full((b, 1), fading_mask, device=dev, dtype=torch.bool)
            else:
                use_fade = fading_mask.bool().to(dev).view(b, 1)

            # 3. 4-antenna TX + 4-antenna RX ULA beamforming with UAV pointing jitter
            theta_0 = (_rand((b, 1)) - 0.5) * (math.pi * 0.45)  # ±40 deg boresight
            if beam_jitter_deg is None:
                j_lo, j_hi = cfg.beam_jitter_deg_range
                jit_rad = torch.deg2rad(j_lo + _rand((b, 1)) * (j_hi - j_lo))
            else:
                jit_rad = torch.full((b, 1), math.radians(float(beam_jitter_deg)), device=dev, dtype=torch.float32)
            # Smooth temporal pointing drift across the 250 ms GOP (~1.5 cycles sinusoidal + random phase)
            n_knots = 9
            t_grid = torch.linspace(0.0, 1.0, QUADRF_GOP_SAMPLES, device=dev).view(1, -1)
            knots = _randn((b, n_knots))
            ang_walk = torch.nn.functional.interpolate(
                knots.unsqueeze(1), size=QUADRF_GOP_SAMPLES, mode="linear", align_corners=True
            ).squeeze(1)
            ang_walk = ang_walk / ang_walk.abs().amax(dim=1, keepdim=True).clamp_min(1e-4)
            theta_t = theta_0 + jit_rad * ang_walk  # (B, 64000)

            w_tx = self._ula_steering(theta_0.squeeze(1), cfg.n_tx_ant)       # (B, 4)
            a_rx = self._ula_steering(theta_t, cfg.n_rx_ant)                  # (B, 64000, 4)
            # Coherent TX-RX beam gain envelope (normalized to <= 1 on boresight)
            beam_gain = (a_rx * w_tx.conj().unsqueeze(1)).sum(dim=-1)         # (B, 64000) complex
            x = x * beam_gain

            # 4. 5.8 GHz 4-tap Rician/Rayleigh multipath with Jakes sum-of-sinusoids Doppler
            if use_fade.any():
                if k_db is None:
                    k_lo, k_hi = cfg.rician_k_db_range
                    k_t = k_lo + _rand((b, 1)) * (k_hi - k_lo)
                else:
                    k_t = torch.full((b, 1), float(k_db), device=dev, dtype=torch.float32)
                k_lin = (10.0 ** (k_t / 10.0)).clamp(1e-4, 1e3)

                if doppler_hz is None:
                    d_lo, d_hi = cfg.doppler_spread_hz_range
                    fd_t = d_lo + _rand((b, 1)) * (d_hi - d_lo)
                else:
                    fd_t = torch.full((b, 1), max(1.0, float(doppler_hz)), device=dev, dtype=torch.float32)

                # Delay profile in samples at 256 kS/s: [0, 1, 2] samples (0..7.8 us <= 62.5 us CP)
                delays = (0, 1, 2)
                pdp = torch.tensor([0.70, 0.22, 0.08], device=dev, dtype=torch.float32)
                n_sin = 6
                t_sec = torch.arange(QUADRF_GOP_SAMPLES, device=dev, dtype=torch.float32) / float(QUADRF_FS)
                x_faded = torch.zeros_like(x)

                # LOS component on tap 0 (normalized so E[|h|^2] = 1)
                los_amp = torch.sqrt(k_lin / (1.0 + k_lin))
                los_ph = _rand((b, 1)) * (2.0 * math.pi)
                h_los = los_amp * torch.complex(torch.cos(los_ph), torch.sin(los_ph))
                x_faded = x_faded + x * h_los

                # Scattered Jakes NLOS taps
                nlos_scale = torch.sqrt(1.0 / (1.0 + k_lin))
                for tap_i, d_samp in enumerate(delays):
                    tap_std = nlos_scale * math.sqrt(float(pdp[tap_i].item()) / float(n_sin))
                    alphas = _rand((b, n_sin)) * (2.0 * math.pi)
                    ph_i = _rand((b, n_sin)) * (2.0 * math.pi)
                    ph_q = _rand((b, n_sin)) * (2.0 * math.pi)
                    f_comp = fd_t.unsqueeze(-1) * torch.cos(alphas).unsqueeze(-1)  # (B, n_sin, 1)
                    ang_i = 2.0 * math.pi * f_comp * t_sec.view(1, 1, -1) + ph_i.unsqueeze(-1)
                    ang_q = 2.0 * math.pi * f_comp * t_sec.view(1, 1, -1) + ph_q.unsqueeze(-1)
                    h_tap = tap_std * torch.complex(torch.cos(ang_i).sum(dim=1), torch.sin(ang_q).sum(dim=1))
                    if d_samp == 0:
                        x_faded = x_faded + x * h_tap
                    else:
                        x_del = torch.cat([torch.zeros((b, d_samp), device=dev, dtype=x.dtype), x[:, :-d_samp]], dim=-1)
                        x_faded = x_faded + x_del * h_tap

                x = torch.where(use_fade, x_faded, x)

            # 5. Bulk UAV Doppler / MEMS LO CFO + Wiener phase noise
            if cfo_hz is None:
                c_lo, c_hi = cfg.cfo_hz_range
                cfo_t = c_lo + _rand((b, 1)) * (c_hi - c_lo)
            else:
                cfo_t = torch.full((b, 1), float(cfo_hz), device=dev, dtype=torch.float32)
            t_sec = torch.arange(QUADRF_GOP_SAMPLES, device=dev, dtype=torch.float32) / float(QUADRF_FS)
            pn_mask = (_rand((b, 1)) < cfg.p_phase_noise).float()
            pn_std = math.sqrt(2.0 * math.pi * cfg.phase_noise_lw_hz / float(QUADRF_FS))
            pn = torch.cumsum(_randn((b, QUADRF_GOP_SAMPLES)) * pn_std, dim=-1) * pn_mask
            tot_phase = 2.0 * math.pi * cfo_t * t_sec.view(1, -1) + pn
            x = x * torch.complex(torch.cos(tot_phase), torch.sin(tot_phase))

            # 6. Burst beam dropout / deep obstruction over 30..62 ms inside the GOP
            if burst_mask is None:
                use_burst = (_rand((b, 1)) < cfg.p_burst).squeeze(1)
            elif isinstance(burst_mask, bool):
                use_burst = torch.full((b,), burst_mask, device=dev, dtype=torch.bool)
            else:
                use_burst = burst_mask.bool().to(dev).view(b)

            if use_burst.any():
                b_lo, b_hi = cfg.burst_frac_range
                gain_mask = torch.ones((b, QUADRF_GOP_SAMPLES), device=dev, dtype=torch.float32)
                for bi in range(b):
                    if not use_burst[bi]:
                        continue
                    frac = b_lo + float(_rand((1,)).item()) * (b_hi - b_lo)
                    blen = max(144, int(round(frac * (QUADRF_GOP_SAMPLES - QUADRF_PREAMBLE_SYMS * QUADRF_NSYM))))
                    s0 = QUADRF_PREAMBLE_SYMS * QUADRF_NSYM + int(
                        _rand((1,)).item() * max(1, QUADRF_GOP_SAMPLES - QUADRF_PREAMBLE_SYMS * QUADRF_NSYM - blen)
                    )
                    gain_mask[bi, s0 : s0 + blen] = 0.03  # -30 dB deep burst fade
                x = x * gain_mask

            # 7. Calibrated wideband complex AWGN matched to exact occupied bandwidth (192 kHz / 256 kHz)
            sig_pwr_active = float(QUADRF_NACTIVE) / float(QUADRF_NFFT)
            # In a unit-RMS modulated signal, complex AWGN noise variance at 256 kHz fs
            # whose in-band power (across 96/128 bins) gives channel SNR = snr_t is:
            # E[|n_k|^2] = sig_pwr_in_bin / snr_lin -> over full Nfft time samples:
            n_var = (float(QUADRF_NFFT) / float(QUADRF_NACTIVE)) * (10.0 ** (-snr_t / 10.0))
            n_std = torch.sqrt(n_var * 0.5)
            noise = torch.complex(_randn(x.shape), _randn(x.shape)) * n_std
            y_iq_rx = x + noise

        y_mrc, w_mrc, diag = demodulate_quadrf_gop(
            y_iq_rx, waveform_mode=self.waveform_mode, coarse_cfo=coarse_cfo, cfo_correct=cfo_correct
        )
        diag["true_snr_db"] = float(snr_t.mean().item())
        return y_mrc, w_mrc, diag

    def forward(
        self,
        y_lat: torch.Tensor,
        *,
        snr_db: torch.Tensor | float | None = None,
        fading_mask: torch.Tensor | bool | None = None,
        k_db: float | None = None,
        doppler_hz: float | None = None,
        cfo_hz: float | None = None,
        beam_jitter_deg: float | None = None,
        burst_mask: torch.Tensor | bool | None = None,
        apply_pa: bool = True,
        coarse_cfo: bool = False,
        seed: int | None = None,
        return_diag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        iq_tx = modulate_quadrf_gop(y_lat, waveform_mode=self.waveform_mode)
        y_mrc, w_mrc, diag = self.transmit_iq_through_rf(
            iq_tx,
            snr_db=snr_db,
            fading_mask=fading_mask,
            k_db=k_db,
            doppler_hz=doppler_hz,
            cfo_hz=cfo_hz,
            beam_jitter_deg=beam_jitter_deg,
            burst_mask=burst_mask,
            apply_pa=apply_pa,
            coarse_cfo=coarse_cfo,
            seed=seed,
        )
        y_out = y_mrc.to(y_lat.dtype)
        w_out = w_mrc.to(y_lat.dtype)
        if return_diag:
            return y_out, w_out, diag
        return y_out, w_out
