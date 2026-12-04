"""Q250 waveform geometry and deterministic resource layout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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

# Split-edge Q250 audio keeps the released picture grid and timing.
Q250_AUDIO_BINS = np.r_[np.arange(-61, -49), np.arange(50, 63)] % QUADRF_NFFT
Q250_AV_NOISE_BINS = np.array([-64, -63, -62]) % QUADRF_NFFT
Q250_AV_PILOT_HZ = 126_000
Q250_AUDIO_VALUES = 4_800
Q250_AUDIO_GAIN = 10 ** (2 / 20)
