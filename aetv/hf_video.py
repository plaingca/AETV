"""HF-optimized SC-FDE (DFT-s-OFDM) video waveform, 2-D LMMSE receiver, and MRC packer.

Built cleanly from scratch for 100 W SSB amateur transmitters and dipole paths,
avoiding the audited bugs in the legacy OFDM/channel path:
  - Constant-envelope Zadoff-Chu pilots matched 1:1 in RMS power to data carriers.
  - Unitary DFT precoding (SC-FDE) + tanh companding + pilot-protected causal CFR
    for ~5.5 dB 99.95% PAPR (~28 W avg / 100 W PEP) and ~25 dB clean EVM SNR.
  - Impulse-robust normalization and unambiguous (+P, -P) polarity-marked preamble.
  - Delay-subspace 2-D LMMSE channel estimation where noise variance comes from
    delay-orthogonal pilot residuals (immune to Doppler) and common CFO is stripped
    before updating temporal Doppler correlation.
  - Diversity-aware GOP slot layout with 4x temporal diversity for H3 globals and
    2x spaced repeats for priority spatial latents.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from typing import Callable, Iterable

import numpy as np
from scipy import fft, signal

from . import beacon, golay

HF_FS = 8000
HF_RS = 50
HF_M = HF_FS // HF_RS  # 160 samples (20.0 ms)
HF_NCP = HF_M // 4     # 40 samples (5.0 ms > 4.0 ms MPD)
HF_NSYM = HF_M + HF_NCP  # 200 samples (25.0 ms)
HF_FCENTER_HZ = 1600   # (1600 * 200) % 8000 == 0 -> exact integer cycles/symbol
HF_DEMOD_BACKOFF = 4   # 0.5 ms inside 5.0 ms CP

HF_PROTOCOL_VERSION = 5
HF_COMPAND = 0.45
HF_COMPAND_RMS = 0.38548985  # sqrt(E[tanh(0.45 * N(0, 1))^2])
HF_CFR_ENV_DB = 5.0
HF_CFR_ITERS = 4
HF_HEADER_SYMS = 4
HF_PREAMBLE_REPEATS = 10  # followed by 2 polarity-marked (+P, -P) symbols

# H3-V2 Sharp GOP latent breakdown (exact match to bbfm_video.py)
H3_MAIN_VALUES = 24 * 7 * 12   # 2,016
H3_AUX_VALUES = 9 * 7 * 12     # 756
H3_SPATIAL_VALUES = H3_MAIN_VALUES + H3_AUX_VALUES  # 2,772
H3_GLOBAL_VALUES = 44
H3_LATENTS = H3_SPATIAL_VALUES + H3_GLOBAL_VALUES  # 2,816

HF_SNR_REF_BW_HZ = 2500.0


@dataclass(frozen=True)
class HFVideoProfile:
    """Numerology and RF geometry for an HF SC-FDE video waveform."""

    name: str
    mode_index: int
    carriers: int
    carrier0_hz: int
    tx_bandpass: tuple[float, float]
    syms_per_frame: int      # 1 pilot + (syms_per_frame - 1) data
    frames_per_gop: int
    beacon_per_frame: int = 4
    fcenter_hz: int = HF_FCENTER_HZ
    fs: int = HF_FS
    rs: int = HF_RS
    m: int = HF_M
    ncp: int = HF_NCP
    nsym: int = HF_NSYM
    demod_backoff: int = HF_DEMOD_BACKOFF
    cfr_env_db: float = HF_CFR_ENV_DB
    compand: float = HF_COMPAND
    compand_rms: float = HF_COMPAND_RMS

    @property
    def data_syms_per_frame(self) -> int:
        return self.syms_per_frame - 1

    @property
    def data_syms_per_gop(self) -> int:
        return self.frames_per_gop * self.data_syms_per_frame

    @property
    def total_syms_per_gop(self) -> int:
        return self.frames_per_gop * self.syms_per_frame

    @property
    def frame_samples(self) -> int:
        return self.syms_per_frame * self.nsym

    @property
    def gop_samples(self) -> int:
        return self.total_syms_per_gop * self.nsym

    @property
    def gop_duration_s(self) -> float:
        return self.gop_samples / float(self.fs)

    @property
    def pilot_interval_s(self) -> float:
        return self.frame_samples / float(self.fs)

    @property
    def real_slots(self) -> int:
        return self.data_syms_per_gop * self.carriers * 2

    @property
    def beacon_chips_per_gop(self) -> int:
        return self.frames_per_gop * self.beacon_per_frame

    @property
    def global_repeats(self) -> int:
        return 4

    @property
    def spatial_repeat_count(self) -> int:
        used = H3_SPATIAL_VALUES + self.global_repeats * H3_GLOBAL_VALUES + self.beacon_chips_per_gop
        rem = self.real_slots - used
        if rem < 0:
            raise ValueError(f"Profile {self.name} has insufficient slots ({self.real_slots} < {used})")
        return rem

    @property
    def preamble_samples(self) -> int:
        # 2*ncp CP + HF_PREAMBLE_REPEATS*m + (+P with ncp CP) + (-P with ncp CP)
        return 2 * self.ncp + HF_PREAMBLE_REPEATS * self.m + 2 * self.nsym

    @property
    def header_samples(self) -> int:
        return HF_HEADER_SYMS * self.nsym


HF_PROFILES: dict[str, HFVideoProfile] = {
    "HF-SC22": HFVideoProfile(
        name="HF-SC22",
        mode_index=10,
        carriers=45,
        carrier0_hz=400,
        tx_bandpass=(300.0, 2700.0),
        syms_per_frame=4,    # 1 pilot + 3 data -> 100 ms pilot cadence (10 Hz)
        frames_per_gop=12,   # 1.200 s / GOP = 3.33 fps
        beacon_per_frame=4,
        cfr_env_db=3.80,
    ),
    "HF-SC24": HFVideoProfile(
        name="HF-SC24",
        mode_index=11,
        carriers=48,
        carrier0_hz=350,
        tx_bandpass=(280.0, 2760.0),
        syms_per_frame=5,    # 1 pilot + 4 data -> 125 ms pilot cadence (8 Hz)
        frames_per_gop=8,    # 1.000 s / GOP = 4.00 fps
        beacon_per_frame=4,
        cfr_env_db=3.80,
    ),
}

HF_PROFILES_BY_MODE: dict[int, HFVideoProfile] = {p.mode_index: p for p in HF_PROFILES.values()}


def get_profile(name: str = "HF-SC22") -> HFVideoProfile:
    if name not in HF_PROFILES:
        raise KeyError(f"Unknown HF video profile {name!r}; expected one of {tuple(HF_PROFILES)}")
    return HF_PROFILES[name]


# ---------------------------------------------------------------------------
# Subcarrier geometries, Zadoff-Chu pilots, transforms, and causal Hilbert FIR
# ---------------------------------------------------------------------------

def carrier_frequencies(profile: HFVideoProfile) -> np.ndarray:
    return profile.carrier0_hz + profile.rs * np.arange(profile.carriers, dtype=np.float64)


def baseband_frequencies(profile: HFVideoProfile) -> np.ndarray:
    return carrier_frequencies(profile) - float(profile.fcenter_hz)


@lru_cache(maxsize=8)
def zc_pilot(carriers: int, root: int = 1) -> np.ndarray:
    """Constant-modulus Zadoff-Chu pilot (root=1 gives ~2.5 dB time-domain PAPR)."""
    k = np.arange(carriers, dtype=np.float64)
    if gcd(root, carriers) != 1:
        raise ValueError(f"Zadoff-Chu root {root} not coprime to {carriers}")
    if carriers % 2 == 1:
        phases = -np.pi * root * k * (k + 1.0) / float(carriers)
    else:
        phases = -np.pi * root * (k ** 2) / float(carriers)
    seq = np.exp(1j * phases).astype(np.complex64)
    seq.setflags(write=False)
    return seq


@lru_cache(maxsize=8)
def _mod_matrix(profile: HFVideoProfile) -> np.ndarray:
    n_sym = (np.arange(profile.nsym, dtype=np.float64) - profile.ncp)[:, None]
    freqs = carrier_frequencies(profile)[None, :]
    mat = np.exp(2j * np.pi * ((n_sym * freqs) % profile.fs) / profile.fs)
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=8)
def _demod_matrix(profile: HFVideoProfile) -> np.ndarray:
    n_use = np.arange(profile.m, dtype=np.float64)[None, :]
    freqs = baseband_frequencies(profile)[:, None]
    mat = np.exp(-2j * np.pi * ((freqs * n_use) % profile.fs) / profile.fs)
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=4)
def _tx_bandpass_taps(bandpass: tuple[float, float], fs: int) -> np.ndarray:
    taps = signal.firwin(201, bandpass, fs=fs, pass_zero=False)
    taps.setflags(write=False)
    return taps


@lru_cache(maxsize=2)
def _hilbert_fir_taps(num_taps: int = 65, beta: float = 6.0) -> np.ndarray:
    """Linear-phase causal Type-III FIR Hilbert filter with group delay (num_taps-1)//2."""
    half = (num_taps - 1) // 2
    n = np.arange(-half, half + 1, dtype=np.float64)
    raw = np.zeros(num_taps, dtype=np.float64)
    odd = (n % 2) != 0
    raw[odd] = 2.0 / (np.pi * n[odd])
    taps = raw * signal.windows.kaiser(num_taps, beta)
    taps.setflags(write=False)
    return taps


def to_baseband(x: np.ndarray, profile: HFVideoProfile) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    g = gcd(profile.fcenter_hz, profile.fs)
    period = profile.fs // g
    step = profile.fcenter_hz // g
    table = np.exp(-2j * np.pi * np.arange(period) / period)
    n = np.arange(len(x))
    return x * table[(step * n) % period]


def freq_correct(z: np.ndarray, f_hz: float, fs: int = HF_FS) -> np.ndarray:
    n = np.arange(len(z), dtype=np.float64)
    cycles = (float(f_hz) * n / float(fs)) % 1.0
    return z * np.exp(-2j * np.pi * cycles)


def modulate_symbols(symbols: np.ndarray, profile: HFVideoProfile) -> np.ndarray:
    """(n_sym, NC) complex symbols -> real passband waveform (n_sym * NSYM,)."""
    mat = _mod_matrix(profile)
    x = np.real(mat @ np.asarray(symbols, dtype=np.complex128).T)
    return x.T.reshape(-1)


def demod_window(
    z: np.ndarray,
    start: int,
    profile: HFVideoProfile,
    backoff: int | None = None,
) -> np.ndarray:
    bo = profile.demod_backoff if backoff is None else int(backoff)
    s = int(start) - bo
    m = profile.m
    if s < 0:
        pad_left = min(m, -s)
        win = np.zeros(m, dtype=np.complex128)
        avail = max(0, min(len(z), m - pad_left))
        if avail > 0:
            win[pad_left : pad_left + avail] = z[:avail]
    else:
        win = z[s : s + m]
        if len(win) < m:
            win = np.pad(win, (0, m - len(win)))
    return (2.0 / m) * (_demod_matrix(profile) @ win)


# ---------------------------------------------------------------------------
# Deterministic GOP slot layout (diversity for globals & priority spatials)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HFSlotLayout:
    """Deterministic mapping between 2,816 H3 latents + beacon chips and real RF slots."""

    slot_is_beacon: np.ndarray       # (real_slots,) bool
    slot_latent_idx: np.ndarray      # (real_slots,) int64 (-1 for beacon slots)
    slot_beacon_idx: np.ndarray      # (real_slots,) int64 (-1 for latent slots)
    data_slot_indices: np.ndarray    # (n_latent_slots,) int64 positions in flat real_slots
    data_latent_targets: np.ndarray  # (n_latent_slots,) int64 latent index 0..2815
    beacon_slot_indices: np.ndarray  # (beacon_chips_per_gop,) int64 positions in flat real_slots


@lru_cache(maxsize=8)
def build_slot_layout(profile: HFVideoProfile) -> HFSlotLayout:
    """Assign 2,816 latents + beacon chips across `(data_syms, 2*carriers)` slots.

    Guarantees:
      - Exact `beacon_per_frame` chips placed evenly per frame across its data symbols.
      - All 44 global anchor latents placed 4x in 4 disjoint temporal quarters.
      - Priority spatial latents `[0 .. n_repeat-1]` placed 2x separated by `frames_per_gop // 2` frames.
      - Remaining spatial latents placed 1x uniformly shuffled across all frames.
    """
    rng = np.random.default_rng(20261217 + profile.mode_index)
    n_slots = profile.real_slots
    slots_per_frame = profile.data_syms_per_frame * profile.carriers * 2
    n_frames = profile.frames_per_gop
    slot_latent_idx = np.full(n_slots, -1, dtype=np.int64)
    slot_beacon_idx = np.full(n_slots, -1, dtype=np.int64)

    # 1. Place beacon chips evenly across every frame
    b_ptr = 0
    for f in range(n_frames):
        f_slots = np.arange(f * slots_per_frame, (f + 1) * slots_per_frame)
        chosen = rng.choice(f_slots, size=profile.beacon_per_frame, replace=False)
        for pos in np.sort(chosen):
            slot_beacon_idx[pos] = b_ptr
            b_ptr += 1

    # 2. Group remaining latent slots by frame and by temporal quarter
    frame_free: list[np.ndarray] = []
    for f in range(n_frames):
        f_start = f * slots_per_frame
        f_end = (f + 1) * slots_per_frame
        free = np.flatnonzero(slot_beacon_idx[f_start:f_end] < 0) + f_start
        rng.shuffle(free)
        frame_free.append(free)

    frame_cursors = [0] * n_frames

    def _take_from_frame(frame_idx: int) -> int:
        pos = frame_free[frame_idx][frame_cursors[frame_idx]]
        frame_cursors[frame_idx] += 1
        return int(pos)

    # 3. Assign 4x global anchors across 4 disjoint temporal quarters
    q_frames = max(1, n_frames // 4)
    for g in range(H3_GLOBAL_VALUES):
        lat_id = H3_SPATIAL_VALUES + g
        for q in range(4):
            f_lo = q * q_frames
            f_hi = min(n_frames, (q + 1) * q_frames) if q < 3 else n_frames
            # Pick least-filled frame in this quarter
            f_pick = min(range(f_lo, f_hi), key=lambda fi: frame_cursors[fi])
            slot_latent_idx[_take_from_frame(f_pick)] = lat_id

    # 4. Assign priority spatial latents 2x (separated by half-GOP frames)
    half_gop = max(1, n_frames // 2)
    n_rep = profile.spatial_repeat_count
    rep_primary_frames = np.arange(n_rep, dtype=np.int64) % n_frames
    rng.shuffle(rep_primary_frames)
    for lat_id in range(n_rep):
        f1 = int(rep_primary_frames[lat_id])
        f2 = (f1 + half_gop) % n_frames
        # Ensure capacity exists on chosen frames
        if frame_cursors[f1] >= len(frame_free[f1]):
            f1 = min(range(n_frames), key=lambda fi: frame_cursors[fi])
            f2 = (f1 + half_gop) % n_frames
        if frame_cursors[f2] >= len(frame_free[f2]):
            f2 = min((fi for fi in range(n_frames) if fi != f1), key=lambda fi: frame_cursors[fi])
        slot_latent_idx[_take_from_frame(f1)] = lat_id
        slot_latent_idx[_take_from_frame(f2)] = lat_id

    # 5. Collect remaining free slots and assign remaining 1x spatial latents
    rest_slots = np.concatenate([frame_free[f][frame_cursors[f] :] for f in range(n_frames)])
    rest_latents = np.arange(n_rep, H3_SPATIAL_VALUES, dtype=np.int64)
    assert len(rest_slots) == len(rest_latents), f"{len(rest_slots)} != {len(rest_latents)}"
    rng.shuffle(rest_slots)
    slot_latent_idx[rest_slots] = rest_latents

    slot_is_beacon = slot_beacon_idx >= 0
    assert np.all(slot_is_beacon | (slot_latent_idx >= 0))
    data_slot_indices = np.flatnonzero(~slot_is_beacon)
    data_latent_targets = slot_latent_idx[data_slot_indices]
    beacon_slot_indices = np.argsort(np.where(slot_is_beacon, slot_beacon_idx, 10**9))[: profile.beacon_chips_per_gop]
    return HFSlotLayout(
        slot_is_beacon=slot_is_beacon,
        slot_latent_idx=slot_latent_idx,
        slot_beacon_idx=slot_beacon_idx,
        data_slot_indices=data_slot_indices,
        data_latent_targets=data_latent_targets,
        beacon_slot_indices=beacon_slot_indices,
    )


def pack_hf_gop_symbols(
    latents: np.ndarray,
    beacon_chips: np.ndarray,
    profile: HFVideoProfile,
) -> np.ndarray:
    """Pack 2,816 H3 latents + beacon chips into `(total_syms_per_gop, carriers)` complex frames."""
    vec = np.asarray(latents, dtype=np.float64).reshape(-1)
    if vec.size != H3_LATENTS:
        raise ValueError(f"Expected {H3_LATENTS} latents, got {vec.size}")
    bchips = np.asarray(beacon_chips, dtype=np.float64).reshape(-1)
    if bchips.size != profile.beacon_chips_per_gop:
        raise ValueError(f"Expected {profile.beacon_chips_per_gop} beacon chips, got {bchips.size}")

    layout = build_slot_layout(profile)
    c_lat = np.tanh(profile.compand * vec)
    real_slots = np.empty(profile.real_slots, dtype=np.float64)
    real_slots[layout.data_slot_indices] = c_lat[layout.data_latent_targets]
    # Place beacon chips at +/- compand_rms so normalized real variance == 1.0 everywhere
    real_slots[layout.beacon_slot_indices] = bchips * profile.compand_rms

    u = real_slots / profile.compand_rms
    u_mat = u.reshape(profile.data_syms_per_gop, profile.carriers * 2)
    t_syms = (u_mat[:, 0::2] + 1j * u_mat[:, 1::2]) / np.sqrt(2.0)
    # Unitary DFT precoding (SC-FDE)
    d_syms = np.fft.fft(t_syms, axis=1) / np.sqrt(profile.carriers)

    pilot = zc_pilot(profile.carriers).astype(np.complex128)
    frame_syms = np.zeros((profile.total_syms_per_gop, profile.carriers), dtype=np.complex128)
    for f in range(profile.frames_per_gop):
        frame_syms[f * profile.syms_per_frame] = pilot
        frame_syms[
            f * profile.syms_per_frame + 1 : (f + 1) * profile.syms_per_frame
        ] = d_syms[f * profile.data_syms_per_frame : (f + 1) * profile.data_syms_per_frame]
    return frame_syms


def unpack_hf_latents_mrc(
    eq_data_time: np.ndarray,
    sym_vars_complex: np.ndarray,
    profile: HFVideoProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert companding and MRC-combine SC-FDE time-domain estimates into `(y_rx, w_rx, beacon_soft)`.

    Args:
        eq_data_time: `(data_syms_per_gop, carriers)` unbiased complex SC-FDE time estimates.
        sym_vars_complex: `(data_syms_per_gop,)` complex post-MMSE error variance per data symbol.
    """
    eq_arr = np.asarray(eq_data_time, dtype=np.complex128).reshape(
        profile.data_syms_per_gop, profile.carriers
    )
    var_sym = np.asarray(sym_vars_complex, dtype=np.float64).reshape(profile.data_syms_per_gop)

    # Real I/Q companded domain: c_hat = u * compand_rms = Re/Im(x) * sqrt(2) * compand_rms
    c_scale = np.sqrt(2.0) * profile.compand_rms
    c_slots = np.empty((profile.data_syms_per_gop, profile.carriers * 2), dtype=np.float64)
    c_slots[:, 0::2] = np.real(eq_arr) * c_scale
    c_slots[:, 1::2] = np.imag(eq_arr) * c_scale
    c_flat = c_slots.reshape(-1)

    # Re/Im noise variance on u is var_sym (since E[|n_c|^2] = 2*sigma_u^2 and I/Q are scaled by sqrt(2))
    var_c_flat = np.repeat(var_sym * (profile.compand_rms ** 2), profile.carriers * 2)

    layout = build_slot_layout(profile)
    # Soft BPSK chips for beacon: normalized around +/- 1.0 in y-equivalent scale
    b_raw = c_flat[layout.beacon_slot_indices] / profile.compand_rms
    b_var = np.maximum(var_sym[layout.beacon_slot_indices // (profile.carriers * 2)], 1e-6)
    beacon_soft = np.clip(b_raw / (1.0 + b_var), -2.0, 2.0)

    # Uncompand latent slots with exact tanh Jacobian weighting
    d_c = c_flat[layout.data_slot_indices]
    d_vc = var_c_flat[layout.data_slot_indices]
    y_slot = np.arctanh(np.clip(d_c, -0.978, 0.978)) / profile.compand
    jac = np.maximum(
        profile.compand * (1.0 - np.tanh(profile.compand * np.clip(y_slot, -4.5, 4.5)) ** 2),
        0.18,
    )
    var_lat = np.maximum(d_vc, 1e-6) / (jac ** 2)
    prec_slot = 1.0 / np.maximum(var_lat, 1e-4)

    sum_prec = np.zeros(H3_LATENTS, dtype=np.float64)
    sum_py = np.zeros(H3_LATENTS, dtype=np.float64)
    np.add.at(sum_prec, layout.data_latent_targets, prec_slot)
    np.add.at(sum_py, layout.data_latent_targets, prec_slot * y_slot)

    y_rx = np.where(sum_prec > 0.0, sum_py / np.maximum(sum_prec, 1e-12), 0.0)
    w_rx = np.clip(sum_prec / (1.0 + sum_prec), 0.0, 1.0)
    return y_rx.astype(np.float32), w_rx.astype(np.float32), beacon_soft.astype(np.float64)


# ---------------------------------------------------------------------------
# Preamble, Mode Header, and Pilot-Protected Causal TX Conditioning
# ---------------------------------------------------------------------------

def preamble_waveform(profile: HFVideoProfile) -> np.ndarray:
    """Real passband preamble: 2*ncp CP + 10*P + (+P with ncp CP) + (-P with ncp CP)."""
    p = zc_pilot(profile.carriers).astype(np.complex128)
    syms = np.empty((HF_PREAMBLE_REPEATS + 2, profile.carriers), dtype=np.complex128)
    syms[: HF_PREAMBLE_REPEATS + 1] = p
    syms[HF_PREAMBLE_REPEATS + 1] = -p

    # Build first repeat block with double CP cleanly
    n_head = (np.arange(2 * profile.ncp + HF_PREAMBLE_REPEATS * profile.m, dtype=np.float64) - 2 * profile.ncp)[:, None]
    freqs = carrier_frequencies(profile)[None, :]
    w_head = np.real(np.exp(2j * np.pi * ((n_head * freqs) % profile.fs) / profile.fs) @ p)
    w_tail = modulate_symbols(syms[HF_PREAMBLE_REPEATS:], profile)
    out = np.concatenate([w_head, w_tail])
    assert len(out) == profile.preamble_samples
    return out


def preamble_template(profile: HFVideoProfile) -> np.ndarray:
    """Complex baseband template corresponding to ``preamble_waveform``."""
    p = zc_pilot(profile.carriers).astype(np.complex128)
    bb_freqs = baseband_frequencies(profile)[None, :]
    n_head = (np.arange(2 * profile.ncp + HF_PREAMBLE_REPEATS * profile.m, dtype=np.float64) - 2 * profile.ncp)[:, None]
    t_head = np.exp(2j * np.pi * ((n_head * bb_freqs) % profile.fs) / profile.fs) @ p

    # +P (with ncp CP) followed by -P (with ncp CP)
    n_sym = (np.arange(profile.nsym, dtype=np.float64) - profile.ncp)[:, None]
    e_sym = np.exp(2j * np.pi * ((n_sym * bb_freqs) % profile.fs) / profile.fs) @ p
    out = np.concatenate([t_head, e_sym, -e_sym])
    assert len(out) == profile.preamble_samples
    return out


def encode_hf_header(mode_index: int, version: int = HF_PROTOCOL_VERSION) -> np.ndarray:
    payload_val = ((version & 0x0F) << 4) | (mode_index & 0x0F)
    coded = golay.codeword_bits(payload_val)
    return 1.0 - 2.0 * coded.astype(np.float64)


def decode_hf_header(soft_symbols: np.ndarray) -> tuple[int, int]:
    decoded_val = golay.decode_soft(soft_symbols[:24])
    return decoded_val & 0x0F, (decoded_val >> 4) & 0x0F


def _header_carriers(profile: HFVideoProfile) -> np.ndarray:
    chips = encode_hf_header(profile.mode_index, HF_PROTOCOL_VERSION)
    # Scramble across carriers with Zadoff-Chu phase so header PAPR matches payload (~3.5 dB)
    return np.resize(chips, profile.carriers).astype(np.complex128) * zc_pilot(profile.carriers).astype(np.complex128)


def header_waveform(profile: HFVideoProfile) -> np.ndarray:
    h_car = _header_carriers(profile)
    syms = np.tile(h_car[None, :], (HF_HEADER_SYMS, 1))
    wave = modulate_symbols(syms, profile)
    assert len(wave) == profile.header_samples
    return wave


def _smooth_data_mask_for_gop(profile: HFVideoProfile, ramp: int = 16) -> np.ndarray:
    """Per-GOP mask: 0 on pilot symbols (sym 0 of every frame), 1 on data symbols."""
    mask = np.zeros(profile.gop_samples, dtype=np.float64)
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / max(ramp, 1))
    for f in range(profile.frames_per_gop):
        f0 = f * profile.frame_samples
        d0 = f0 + profile.nsym
        d1 = (f + 1) * profile.frame_samples
        mask[d0:d1] = 1.0
        # Smooth ramp up into first data symbol (inside its CP) and ramp down at tail of last data symbol
        r = min(ramp, profile.ncp)
        mask[d0 : d0 + r] = w[:r]
        mask[d1 - r : d1] = w[:r][::-1]
    return mask


class _CausalTXConditioner:
    """Stateful pilot-protected CFR + 201-tap SSB bandpass using exact causal FIRs."""

    def __init__(self, profile: HFVideoProfile):
        self.profile = profile
        self.bp_taps = _tx_bandpass_taps(profile.tx_bandpass, profile.fs)
        self.bp_delay = (len(self.bp_taps) - 1) // 2  # 100 samples
        self.hilb_taps = _hilbert_fir_taps(65, 6.0)
        self.hilb_delay = (len(self.hilb_taps) - 1) // 2  # 32 samples
        n_it = HF_CFR_ITERS
        self.hilb_states = [np.zeros(len(self.hilb_taps) - 1, dtype=np.float64) for _ in range(n_it)]
        self.real_delays = [np.zeros(self.hilb_delay, dtype=np.float64) for _ in range(n_it)]
        self.mask_hilb_delays = [np.zeros(self.hilb_delay, dtype=np.float64) for _ in range(n_it)]
        self.mask_bp_delays = [np.zeros(self.bp_delay, dtype=np.float64) for _ in range(n_it)]
        self.bp_states = [np.zeros(len(self.bp_taps) - 1, dtype=np.float64) for _ in range(n_it)]

        # Fixed nominal power (unit-power complex carriers -> 0.5 * NC real power)
        nom_power = 0.5 * float(profile.carriers)
        self.nominal_rms = float(np.sqrt(nom_power))
        self.thresh = float(np.sqrt(2.0 * nom_power) * 10.0 ** (profile.cfr_env_db / 20.0))

    @staticmethod
    def _delay_signal(arr: np.ndarray, buf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cat = np.concatenate([buf, arr])
        return cat[: len(arr)], cat[len(arr) :]

    def process(self, audio: np.ndarray, data_mask: np.ndarray) -> np.ndarray:
        y = np.asarray(audio, dtype=np.float64)
        m = np.asarray(data_mask, dtype=np.float64)
        for i in range(HF_CFR_ITERS):
            # Causal analytic signal with constant delay `hilb_delay`
            imag_part, self.hilb_states[i] = signal.lfilter(self.hilb_taps, [1.0], y, zi=self.hilb_states[i])
            real_part, self.real_delays[i] = self._delay_signal(y, self.real_delays[i])
            m_hilb, self.mask_hilb_delays[i] = self._delay_signal(m, self.mask_hilb_delays[i])

            mag = np.hypot(real_part, imag_part)
            clip_scale = np.minimum(1.0, self.thresh / np.maximum(mag, 1e-12))
            eff_scale = 1.0 - m_hilb * (1.0 - clip_scale)
            y_clipped = real_part * eff_scale
            y, self.bp_states[i] = signal.lfilter(self.bp_taps, [1.0], y_clipped, zi=self.bp_states[i])
            # Align data mask with the linear-phase bandpass FIR group delay (bp_delay)
            m, self.mask_bp_delays[i] = self._delay_signal(m_hilb, self.mask_bp_delays[i])
        return (y / self.nominal_rms).astype(np.float32)


def _apply_batch_cfr(
    raw: np.ndarray,
    data_mask: np.ndarray,
    profile: HFVideoProfile,
) -> np.ndarray:
    """Zero-phase batch pilot-protected CFR + 201-tap bandpass with fixed nominal gain."""
    y = np.asarray(raw, dtype=np.float64).copy()
    m = np.asarray(data_mask, dtype=np.float64)
    nom_power = 0.5 * float(profile.carriers)
    nom_rms = float(np.sqrt(nom_power))
    thresh = float(np.sqrt(2.0 * nom_power) * 10.0 ** (profile.cfr_env_db / 20.0))
    taps = _tx_bandpass_taps(profile.tx_bandpass, profile.fs)
    for _ in range(HF_CFR_ITERS):
        z = signal.hilbert(y)
        mag = np.abs(z)
        clip_scale = np.minimum(1.0, thresh / np.maximum(mag, 1e-12))
        eff_scale = 1.0 - m * (1.0 - clip_scale)
        y = np.real(z) * eff_scale
        y = signal.convolve(y, taps, mode="same")
    return (y / nom_rms).astype(np.float32)


# ---------------------------------------------------------------------------
# Acquisition (QRN-robust normalization + coherent/noncoherent + polarity sync)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HFAcquisition:
    preamble_start: int
    freq_offset: float
    metric: float
    header_score: float


def _impulse_robust_scale(audio: np.ndarray) -> float:
    vals = np.abs(np.asarray(audio, dtype=np.float64).reshape(-1))
    if vals.size == 0:
        return 0.0
    q90 = float(np.percentile(vals, 90))
    # For Gaussian N(0,1), E[|X|] ~ 0.798, q90(|X|) ~ 1.645
    return q90 / 1.6448536


def _preamble_autocorr(z: np.ndarray, m: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    if len(z) < m + w:
        return np.array([]), np.array([])
    prod = z[m:] * np.conj(z[:-m])
    pwr = np.abs(z) ** 2
    ker = np.ones(w, dtype=np.float64)
    a = signal.fftconvolve(prod, ker, mode="valid")
    e1 = signal.fftconvolve(pwr[:-m], ker, mode="valid")
    e2 = signal.fftconvolve(pwr[m:], ker, mode="valid")
    floor = 1e-3 * w * (float(np.mean(pwr)) + 1e-12)
    energy = np.sqrt(np.maximum(e1, floor) * np.maximum(e2, floor)) + 1e-12
    return np.abs(a) / energy, a


def acquire_hf(
    audio: np.ndarray,
    profile: HFVideoProfile,
    *,
    max_bins: int = 4,
    min_score: float = 0.24,
    min_header_score: float = 0.25,
) -> HFAcquisition:
    """Acquire unambiguous polarity-marked preamble & Golay header on HF channels.

    Searches a direct coarse CFO grid across ``[-max_bins*rs, +max_bins*rs]``
    at ``rs/4`` (12.5 Hz) spacing so in-band CW birdies or QRM heterodynes
    cannot hijack the initial CFO estimate. Verifies both the ``(+P, -P)``
    polarity reversal and the MRC-combined Golay ``(mode_index, version)``
    mode header so periodic radar/combs, wrong modes, and mid-broadcast
    payloads cannot trigger false locks.
    """
    vals = np.asarray(audio, dtype=np.float64).reshape(-1)
    scale = _impulse_robust_scale(vals)
    if scale <= 1e-12 or not np.isfinite(scale):
        raise ValueError("No signal energy for HF acquisition")
    vals = vals / scale
    z = to_baseband(vals, profile)

    # Lowpass tightly around passband baseband (-1300..+1300 Hz)
    half_bw = (profile.carriers * profile.rs) / 2.0 + 200.0
    lp_taps = signal.firwin(65, min(0.45 * profile.fs, half_bw), fs=profile.fs)
    z_filt = signal.convolve(z, lp_taps, mode="same")

    m = profile.m
    ncp = profile.ncp
    nsym = profile.nsym
    p_cp = 2 * ncp
    p_samples = profile.preamble_samples
    if len(z_filt) < p_samples + profile.header_samples:
        raise ValueError("Signal too short for HF acquisition")

    tmpl = preamble_template(profile)
    pair_len = 2 * m
    base_p = tmpl[p_cp : p_cp + pair_len]
    pol_offset = p_cp + HF_PREAMBLE_REPEATS * m - m
    pol_tmpl = tmpl[pol_offset:]
    pol_len = len(pol_tmpl)
    nopol_tmpl = pol_tmpl.copy()
    nopol_tmpl[-nsym:] = -nopol_tmpl[-nsym:]

    tmpl_e = float(np.sum(np.abs(tmpl) ** 2))
    base_e = float(np.sum(np.abs(base_p) ** 2))
    pol_e = float(np.sum(np.abs(pol_tmpl) ** 2))

    pwr = np.abs(z_filt) ** 2
    mean_p = float(np.mean(pwr)) + 1e-12
    win_e_full = signal.fftconvolve(pwr, np.ones(len(tmpl)), mode="valid")
    win_e_pair = signal.fftconvolve(pwr, np.ones(pair_len), mode="valid")
    win_e_pol = signal.fftconvolve(pwr, np.ones(pol_len), mode="valid")

    cand_count = max(0, len(z_filt) - p_samples + 1)
    if cand_count <= 0:
        raise ValueError("Signal shorter than preamble")

    denom_pair = np.sqrt(np.maximum(win_e_pair, 1e-3 * pair_len * mean_p) * base_e)
    denom_pol = np.sqrt(np.maximum(win_e_pol, 1e-3 * pol_len * mean_p) * pol_e)
    denom_full = np.sqrt(np.maximum(win_e_full[:cand_count], 1e-3 * len(tmpl) * mean_p) * tmpl_e)
    n_pairs = HF_PREAMBLE_REPEATS // 2
    nc_weight = float(n_pairs) + 2.5

    # Precompute FFTs once using next_fast_len + complex64 for fast coarse CFO scanning.
    # Final CFO refinement and Golay header verification stay in complex128.
    n_fft = int(fft.next_fast_len(len(z_filt) + pol_len))
    z_filt32 = z_filt.astype(np.complex64, copy=False)
    base_ker_f = np.fft.fft(np.conj(base_p[::-1]).astype(np.complex64), n=n_fft)
    pol_ker_f = np.fft.fft(np.conj(pol_tmpl[::-1]).astype(np.complex64), n=n_fft)
    valid_pair_len = len(z_filt) - pair_len + 1
    valid_pol_len = len(z_filt) - pol_len + 1
    pair_off0 = pair_len - 1
    pol_off0 = pol_len - 1

    grid_step = profile.rs / 4.0  # 12.5 Hz step
    n_half = int(round((max_bins * profile.rs) / grid_step))
    cfo_grid = np.arange(-n_half, n_half + 1, dtype=np.float64) * grid_step

    # Keep per-(cfo, offset) score grid so Zadoff-Chu time-frequency ambiguity
    # ridges (same time within +-15 samples, different integer carrier bin) are
    # all evaluated against the Golay header instead of suppressing each other.
    grid_scores = np.empty((len(cfo_grid), cand_count), dtype=np.float64)
    n_idx = np.arange(len(z_filt), dtype=np.float64)
    for g_idx, cfo_cand in enumerate(cfo_grid):
        rot = np.exp(-2j * np.pi * ((cfo_cand * n_idx / profile.fs) % 1.0)).astype(np.complex64)
        z_f = np.fft.fft(z_filt32 * rot, n=n_fft)
        c_pair = np.fft.ifft(z_f * base_ker_f)[pair_off0 : pair_off0 + valid_pair_len]
        s_pair = np.abs(c_pair) / denom_pair
        c_pol = np.fft.ifft(z_f * pol_ker_f)[pol_off0 : pol_off0 + valid_pol_len]
        s_pol = np.abs(c_pol) / denom_pol

        nc_score = np.zeros(cand_count, dtype=np.float64)
        for rep_pair in range(n_pairs):
            beg = p_cp + rep_pair * pair_len
            nc_score += s_pair[beg : beg + cand_count]
        grid_scores[g_idx] = (nc_score + 2.5 * s_pol[pol_offset : pol_offset + cand_count]) / nc_weight

    # Extract up to 5 distinct 2-D (cfo, offset) peaks
    top_peaks: list[tuple[int, float]] = []
    work = grid_scores.copy()
    cfo_supp = max(1, int(round(0.75 * profile.rs / grid_step)))
    for _ in range(5):
        flat_idx = int(np.argmax(work))
        g_idx, off = divmod(flat_idx, cand_count)
        sc = float(work[g_idx, off])
        if sc <= 0.0:
            break
        top_peaks.append((off, float(cfo_grid[g_idx])))
        g_lo = max(0, g_idx - cfo_supp)
        g_hi = min(len(cfo_grid), g_idx + cfo_supp + 1)
        o_lo = max(0, off - nsym)
        o_hi = min(cand_count, off + nsym + 1)
        work[g_lo:g_hi, o_lo:o_hi] = -1.0

    if not top_peaks:
        raise ValueError("HF preamble not detected (no peaks)")

    p = zc_pilot(profile.carriers).astype(np.complex128)
    exp_hdr = _header_carriers(profile)
    exp_norm = float(np.linalg.norm(exp_hdr))
    best_cand: HFAcquisition | None = None
    best_key: float = -1.0

    for off, coarse_cfo in top_peaks:
        u0 = off + p_cp
        u1 = u0 + HF_PREAMBLE_REPEATS * m
        rep_seg = z_filt[u0:u1]
        if len(rep_seg) >= 2 * m:
            adj = rep_seg[m:] * np.conj(rep_seg[:-m])
            refined_frac = float(np.angle(np.sum(adj)) / (2.0 * np.pi * (m / profile.fs)))
            int_bins = int(round((coarse_cfo - refined_frac) / profile.rs))
            total_cfo = refined_frac + int_bins * profile.rs
        else:
            total_cfo = coarse_cfo

        z_cand = freq_correct(z_filt, total_cfo, profile.fs)
        c_full = signal.fftconvolve(z_cand, np.conj(tmpl[::-1]), mode="valid")
        s_full_at = float(np.abs(c_full[off]) / denom_full[off])

        c_pair = signal.fftconvolve(z_cand, np.conj(base_p[::-1]), mode="valid")
        s_pair = np.abs(c_pair) / denom_pair
        c_pol = signal.fftconvolve(z_cand, np.conj(pol_tmpl[::-1]), mode="valid")
        s_pol = np.abs(c_pol) / denom_pol
        nc_at = sum(float(s_pair[off + p_cp + rp * pair_len]) for rp in range(n_pairs))
        nc_at = (nc_at + 2.5 * float(s_pol[off + pol_offset])) / nc_weight
        combined = max(s_full_at, nc_at)
        if combined < min_score:
            continue

        # Enforce genuine (+P, -P) polarity reversal against non-reversing (+P, +P)
        seg_pol = z_cand[off + pol_offset : off + pol_offset + pol_len]
        seg_e = max(float(np.sum(np.abs(seg_pol) ** 2)), 1e-12)
        s_pol_local = float(np.abs(np.vdot(pol_tmpl, seg_pol)) / np.sqrt(seg_e * pol_e))
        s_nopol_local = float(np.abs(np.vdot(nopol_tmpl, seg_pol)) / np.sqrt(seg_e * pol_e))
        if s_pol_local < 0.20 or s_pol_local < 1.25 * s_nopol_local:
            continue

        # Verify Golay mode header using local preamble end (+P, -P) channel
        z_cfo = freq_correct(z, total_cfo, profile.fs)
        data_start = off + p_samples
        h_p = demod_window(z_cfo, off + p_cp + (HF_PREAMBLE_REPEATS - 2) * m, profile) / p
        h_p = 0.5 * (h_p + demod_window(z_cfo, off + p_cp + (HF_PREAMBLE_REPEATS - 1) * m, profile) / p)
        h_p = 0.5 * h_p + 0.25 * (
            demod_window(z_cfo, off + p_cp + HF_PREAMBLE_REPEATS * m + ncp, profile) / p
            - demod_window(z_cfo, off + p_cp + HF_PREAMBLE_REPEATS * m + ncp + nsym, profile) / p
        )
        h_scale = max(float(np.median(np.abs(h_p))), 1e-9)
        h_denom = np.abs(h_p) ** 2 + 1e-3 * h_scale**2
        w_cap = np.minimum(np.abs(h_p) ** 2, 4.0 * h_scale**2) / np.maximum(np.abs(h_p) ** 2, 1e-12)
        soft_24 = np.zeros(24, dtype=np.float64)
        hdr_scores = []
        for s in range(HF_HEADER_SYMS):
            r_hdr = demod_window(z_cfo, data_start + s * nsym + ncp, profile)
            eq_hdr = r_hdr * np.conj(h_p) / h_denom
            hdr_scores.append(
                float(np.real(np.vdot(exp_hdr, eq_hdr)) / max(exp_norm * float(np.linalg.norm(eq_hdr)), 1e-12))
            )
            mrc_chip = np.real(r_hdr * np.conj(h_p) * np.conj(p)) * w_cap
            for k in range(profile.carriers):
                soft_24[k % 24] += mrc_chip[k]
        header_score = float(np.mean(hdr_scores))
        dec_mode, dec_ver = decode_hf_header(soft_24)
        if dec_mode != profile.mode_index or dec_ver != HF_PROTOCOL_VERSION or header_score < min_header_score:
            continue
        key = combined + 0.5 * header_score
        if key > best_key:
            best_key = key
            best_cand = HFAcquisition(
                preamble_start=off,
                freq_offset=total_cfo,
                metric=combined,
                header_score=header_score,
            )

    if best_cand is None:
        max_sc = float(np.max(grid_scores))
        raise ValueError(f"HF preamble/header not detected (score={max_sc:.3f})")
    return best_cand


@dataclass(frozen=True)
class HFBlindAcquisition:
    payload_start: int
    freq_offset: float
    timing_metric: float
    pilot_score: float
    gop_phase: int
    beacon: beacon.AETVBeaconResult


def _estimate_continuous_frame_channels(
    pilots: np.ndarray,
    profile: HFVideoProfile,
) -> tuple[np.ndarray, float]:
    """Estimate `(L, ds, nc)` data channels and noise variance over `L` continuous frames."""
    nf_in, nc = pilots.shape
    ds = profile.data_syms_per_frame
    spf = profile.syms_per_frame
    stats = HFChannelStats(profile)
    stats.update_profile(pilots, window_shift=0)
    sup = stats.support(4.0)
    if sup is None or stats.profile_weight < 8.0 or sup[2] < 3.5:
        est, n0 = _fallback_linear_estimate(pilots, None, profile)
        return est, n0

    projector, rank = _delay_projection(stats, sup, 0)
    hs = pilots @ projector.T
    residual_scale = float(nc) / max(nc - rank, 1)
    n0 = float(np.mean(np.abs(pilots - hs) ** 2)) * residual_scale
    pwr = float(np.mean(np.abs(pilots) ** 2))
    n0 = max(n0, pwr * 1e-7)
    out = np.empty((nf_in, ds, nc), dtype=np.complex128)
    for f in range(nf_in):
        before = hs[f]
        after = hs[f + 1] if (f + 1) < nf_in else before
        common = float(np.angle(np.vdot(before, after)))
        al_after = after * np.exp(-1j * common)
        for s in range(ds):
            frac = (s + 1) / float(spf)
            out[f, s] = ((1.0 - frac) * before + frac * al_after) * np.exp(1j * frac * common)
    return out, n0


def _blind_frequency_drift(
    analytic: np.ndarray,
    starts: np.ndarray,
    m: int,
    ncp: int,
    fs: int,
) -> float:
    """Estimate linear frequency drift (Hz/s) from analytic CP phase across the blind window."""
    if len(starts) < 40:
        return 0.0
    cp_idx = starts[:, None] + np.arange(ncp, dtype=np.int64)[None, :]
    c_sym = np.sum(analytic[cp_idx + m] * np.conj(analytic[cp_idx]), axis=1)
    blk = 40
    n_blk = len(c_sym) // blk
    if n_blk < 3:
        return 0.0
    c_blk = c_sym[: n_blk * blk].reshape(n_blk, blk).sum(axis=1)
    t_blk = starts[: n_blk * blk].reshape(n_blk, blk).mean(axis=1) / float(fs)
    f_blk = np.unwrap(np.angle(c_blk)) * float(fs) / (2.0 * np.pi * float(m))
    w_blk = np.abs(c_blk)
    w_sum = float(np.sum(w_blk))
    if w_sum <= 1e-12:
        return 0.0
    t_mean = float(np.sum(w_blk * t_blk) / w_sum)
    f_mean = float(np.sum(w_blk * f_blk) / w_sum)
    denom = float(np.sum(w_blk * (t_blk - t_mean) ** 2))
    if denom <= 1e-9:
        return 0.0
    slope = float(np.sum(w_blk * (t_blk - t_mean) * (f_blk - f_mean)) / denom)
    if abs(slope) < 0.06 or abs(slope) > 4.0:
        return 0.0
    return slope


def blind_acquire_hf(
    audio: np.ndarray,
    profile: HFVideoProfile,
    *,
    max_bins: int = 4,
) -> HFBlindAcquisition:
    """Acquire a mid-broadcast HF SC-FDE stream using CP, pilots, and beacon phase."""
    vals = np.asarray(audio, dtype=np.float64).reshape(-1)
    fs = profile.fs
    if len(vals) < 6 * fs:
        raise ValueError("HF blind acquisition needs at least 6 seconds of signal")
    scale = _impulse_robust_scale(vals)
    if scale <= 1e-12 or not np.isfinite(scale):
        raise ValueError("No signal energy for HF blind acquisition")
    vals = vals / scale

    m = profile.m
    ncp = profile.ncp
    nsym = profile.nsym
    spf = profile.syms_per_frame
    ds = profile.data_syms_per_frame
    nc = profile.carriers
    n_fg = profile.frames_per_gop
    bpf = profile.beacon_per_frame
    min_frames = (beacon.SUPERFRAME_LEN + bpf - 1) // bpf

    # 1. Tight passband filter around active carriers (+-max_bins*rs CFO headroom)
    # before analytic CP timing so hum and adjacent-channel QRM cannot corrupt CP/CFO.
    lo_hz = max(120.0, float(profile.carrier0_hz - max_bins * profile.rs))
    hi_hz = min(0.47 * fs, float(profile.carrier0_hz + (nc - 1) * profile.rs + max_bins * profile.rs))
    bp = signal.firwin(161, [lo_hz, hi_hz], fs=fs, pass_zero=False)
    vals_bp = signal.fftconvolve(vals, bp, mode="same")

    analytic = signal.hilbert(vals_bp)
    prod = analytic[m:] * np.conj(analytic[:-m])
    ker = np.ones(ncp, dtype=np.float64)
    corr = signal.fftconvolve(prod, ker, mode="valid")
    pwr = np.abs(analytic) ** 2
    e1 = signal.fftconvolve(pwr[:-m], ker, mode="valid")
    e2 = signal.fftconvolve(pwr[m:], ker, mode="valid")
    floor = 1e-3 * ncp * (float(np.mean(pwr)) + 1e-12)
    cp_metric = np.abs(corr) / np.sqrt(np.maximum(e1, floor) * np.maximum(e2, floor))
    phase_scores = np.array([float(np.mean(cp_metric[off::nsym])) for off in range(nsym)])
    sym_off = int(np.argmax(phase_scores))
    timing_metric = float(phase_scores[sym_off])
    if timing_metric < 0.16:
        raise ValueError(f"HF blind CP timing too weak ({timing_metric:.2f})")

    starts = np.arange(sym_off, len(vals) - nsym + 1, nsym, dtype=np.int64)
    if len(starts) < min_frames * spf + 1:
        raise ValueError("Too few symbols for HF blind acquisition")

    # 2. Linear frequency drift compensation (Doppler / oscillator drift)
    drift = _blind_frequency_drift(analytic, starts, m, ncp, fs)
    midpoint = len(vals) / (2.0 * fs)
    z = to_baseband(vals_bp, profile)
    if drift != 0.0:
        times = np.arange(len(vals), dtype=np.float64) / float(fs) - midpoint
        rot = np.exp(-1j * np.pi * drift * (times ** 2))
        z = z * rot
        analytic = analytic * rot

    # 3. Fractional CFO from all symbol CPs on analytic signal
    cp_idx = starts[:, None] + np.arange(ncp, dtype=np.int64)[None, :]
    frac_cfo = float(
        np.angle(np.sum(analytic[cp_idx + m] * np.conj(analytic[cp_idx]))) * fs / (2.0 * np.pi * m)
    )

    z_frac = freq_correct(z, frac_cfo, fs)
    useful = starts + ncp - profile.demod_backoff
    bin0 = int(round((profile.carrier0_hz - profile.fcenter_hz) / profile.rs))
    car_bins = bin0 + np.arange(nc, dtype=np.int64)
    win_idx = np.clip(useful[:, None] + np.arange(m, dtype=np.int64)[None, :], 0, len(z_frac) - 1)
    spectra = (2.0 / m) * np.fft.fft(z_frac[win_idx], axis=1)

    # Ambiguity-free integer bin & pilot phase ranking: weight ZC pilot coherence
    # by CW-capped active-band energy so shifted integer bins cannot tie on f_coh.
    search_bins = np.unique(np.concatenate([(car_bins + k) % m for k in range(-max_bins, max_bins + 1)]))
    bin_pwr = np.median(np.abs(spectra) ** 2, axis=0)
    top_med = float(np.median(np.sort(bin_pwr[search_bins])[-nc:]))
    bin_pwr_cap = np.minimum(bin_pwr, 2.5 * max(top_med, 1e-18))

    pilot = zc_pilot(nc).astype(np.complex128)
    cand_list: list[tuple[float, float, float, int, int]] = []
    for k_bin in range(-max_bins, max_bins + 1):
        bins_k = (car_bins + k_bin) % m
        band_e = float(np.sum(bin_pwr_cap[bins_k]))
        cand_syms = spectra[:, bins_k]
        cpwr = np.mean(np.abs(cand_syms) ** 2, axis=0)
        cmed = max(float(np.median(cpwr)), 1e-18)
        cw_w = np.minimum(1.0, (3.0 * cmed) / np.maximum(cpwr, 1e-18))
        best_ph_sc = -1.0
        best_ph_fcoh = 0.0
        best_ph = 0
        for phase in range(spf):
            est = cand_syms[phase::spf] / pilot[None, :]
            epwr = float(np.mean((np.abs(est) ** 2) * cw_w[None, :]))
            if epwr <= 1e-18:
                continue
            t_coh = float(np.abs(np.mean((est[:-1] * np.conj(est[1:])) * cw_w[None, :])) / epwr) if len(est) > 1 else 0.0
            f_w = np.minimum(cw_w[:-1], cw_w[1:])
            f_coh = float(np.abs(np.mean((est[:, :-1] * np.conj(est[:, 1:])) * f_w[None, :])) / epwr) if nc > 1 else 0.0
            sc = 0.70 * f_coh + 0.30 * t_coh
            if sc > best_ph_sc:
                best_ph_sc = sc
                best_ph_fcoh = f_coh
                best_ph = phase
        cand_list.append((band_e, best_ph_sc, best_ph_fcoh, k_bin, best_ph))

    max_band_e = max((c[0] for c in cand_list), default=1e-18)
    ranked = sorted(
        ((c[1] * (c[0] / max(max_band_e, 1e-18)) ** 2, c[1], c[2], c[3], c[4]) for c in cand_list),
        reverse=True,
    )
    if ranked[0][2] < 0.14 or ranked[0][1] < 0.14:
        raise ValueError(f"HF blind pilot confidence too low ({ranked[0][1]:.2f}, f_coh={ranked[0][2]:.2f})")

    layout = build_slot_layout(profile)
    slots_per_frame = ds * nc * 2
    rel_beacon_slots = [
        layout.beacon_slot_indices[fg * bpf : (fg + 1) * bpf] - fg * slots_per_frame
        for fg in range(n_fg)
    ]
    sqrt2 = float(np.sqrt(2.0))
    la_need = nsym

    # 4. Evaluate top-2 integer-bin candidates with delay centering, CW notch, 2-D LMMSE,
    # and all-frame 12-phase beacon search.
    for rank_idx, (_comb, best_p_score, best_f_coh, best_bin, best_phase) in enumerate(ranked[:2]):
        if rank_idx > 0 and (best_p_score < 0.5 * ranked[0][1] or best_f_coh < 0.14):
            break
        freq_offset = frac_cfo + best_bin * profile.rs
        z_cfo = freq_correct(z, freq_offset, fs)
        syms_all = (2.0 / m) * np.fft.fft(z_cfo[win_idx], axis=1)[:, car_bins % m]
        n_frames = (len(syms_all) - best_phase) // spf
        if n_frames < min_frames:
            continue
        pilots = syms_all[best_phase : best_phase + n_frames * spf : spf] / pilot[None, :]
        freq_offset += _pilot_residual_cfo_hz(pilots, profile.pilot_interval_s)

        z_cfo = freq_correct(z, freq_offset, fs)
        syms_all = (2.0 / m) * np.fft.fft(z_cfo[win_idx], axis=1)[:, car_bins % m]
        pilots = syms_all[best_phase : best_phase + n_frames * spf : spf] / pilot[None, :]

        # Interpolate CW-spike carriers from clean neighbors for delay-profile estimation
        p_car_pwr = np.mean(np.abs(pilots) ** 2, axis=0)
        p_med = max(float(np.median(p_car_pwr)), 1e-18)
        cw_mask = p_car_pwr > 5.0 * p_med
        pilots_clean = pilots.copy()
        if np.any(cw_mask):
            for k in np.flatnonzero(cw_mask):
                nbrs = [j for j in (k - 1, k + 1) if 0 <= j < nc and not cw_mask[j]]
                pilots_clean[:, k] = np.mean(pilots[:, nbrs], axis=1) if nbrs else 0.0

        # Center delay support cleanly inside [2, ncp - 2] (absorbs multipath CP shift
        # and moderate sample-clock drift without peak-jumping ISI errors).
        stats_init = HFChannelStats(profile)
        stats_init.update_profile(pilots_clean)
        sup = stats_init.support(4.0)
        bulk_shift = 0
        if sup is not None and sup[2] >= 3.5:
            d0, d1, _ = sup
            spread = d1 - d0
            desired_d0 = max(2, (ncp - spread) // 2) if spread <= ncp - 4 else (ncp - spread) // 2
            bulk_shift = int(np.clip(d0 - desired_d0, -ncp // 2, ncp // 2))
            if abs(bulk_shift) < 2:
                bulk_shift = 0

        cur_starts = starts.copy()
        cur_phase = best_phase
        if bulk_shift != 0:
            cur_starts = cur_starts + bulk_shift
            while len(cur_starts) > 0 and cur_starts[0] < 0:
                cur_starts = cur_starts[1:]
                cur_phase = (cur_phase - 1) % spf
            cur_starts = cur_starts[cur_starts + nsym <= len(vals)]
            n_frames = (len(cur_starts) - cur_phase) // spf
            if n_frames < min_frames:
                continue
            cur_useful = cur_starts + ncp - profile.demod_backoff
            cur_win = np.clip(cur_useful[:, None] + np.arange(m, dtype=np.int64)[None, :], 0, len(z_cfo) - 1)
            syms_all = (2.0 / m) * np.fft.fft(z_cfo[cur_win], axis=1)[:, car_bins % m]

        frame_starts = cur_starts[cur_phase : cur_phase + n_frames * spf : spf]
        sym_grid = syms_all[cur_phase : cur_phase + n_frames * spf].reshape(n_frames, spf, nc)
        pilots = sym_grid[:, 0, :] / pilot[None, :]

        p_car_pwr = np.mean(np.abs(pilots) ** 2, axis=0)
        p_med = max(float(np.median(p_car_pwr)), 1e-18)
        cw_mask = p_car_pwr > 5.0 * p_med
        pilots_est = pilots.copy()
        if np.any(cw_mask):
            for k in np.flatnonzero(cw_mask):
                nbrs = [j for j in (k - 1, k + 1) if 0 <= j < nc and not cw_mask[j]]
                pilots_est[:, k] = np.mean(pilots[:, nbrs], axis=1) if nbrs else 0.0

        # 2-D LMMSE channel estimation per GOP chunk (handles QSB fading & Doppler)
        stats_lmmse = HFChannelStats(profile)
        stats_lmmse.update_profile(pilots_est)
        n_full_gops = n_frames // n_fg
        rem_tail = n_frames - n_full_gops * n_fg
        h_frames = np.empty((n_frames, ds, nc), dtype=np.complex128)
        n0_frames = np.empty(n_frames, dtype=np.float64)
        if n_full_gops >= 1:
            h_g, n0_g = estimate_hf_gop_channels(pilots_est, n_full_gops, stats_lmmse)
            for g in range(n_full_gops):
                h_frames[g * n_fg : (g + 1) * n_fg] = h_g[g]
                n0_frames[g * n_fg : (g + 1) * n_fg] = n0_g[g]
        if rem_tail > 0:
            h_tail, n0_tail = _estimate_continuous_frame_channels(pilots_est[n_full_gops * n_fg :], profile)
            h_frames[n_full_gops * n_fg :] = h_tail
            n0_frames[n_full_gops * n_fg :] = n0_tail

        # Per-carrier excess narrowband interference (Wiener notch for CW birdies)
        excess_n0 = np.where(cw_mask, np.maximum(p_car_pwr - p_med, 0.0) * 4.0, 0.0)
        r_data = sym_grid[:, 1:, :]
        ph2 = np.abs(h_frames) ** 2
        n0_tot = n0_frames[:, None, None] + excess_n0[None, None, :]
        denom = np.maximum(ph2 + n0_tot, 1e-18)
        g_mean = np.clip(np.mean(ph2 / denom, axis=2), 1e-4, 1.0)
        y_t = (np.fft.ifft(r_data * np.conj(h_frames) / denom, axis=2) * np.sqrt(nc)) / g_mean[:, :, None]
        u_frames = np.empty((n_frames, ds, nc * 2), dtype=np.float64)
        u_frames[:, :, 0::2] = np.real(y_t) * sqrt2
        u_frames[:, :, 1::2] = np.imag(y_t) * sqrt2
        u_frames = u_frames.reshape(n_frames, slots_per_frame)
        var_frames = np.maximum((1.0 - g_mean) / g_mean, 1e-6)

        # Test all GOP phases using ALL n_frames (do not discard leading p_phase frames)
        for p_phase in range(n_fg):
            b_list = []
            for f in range(n_frames):
                fg = (f - p_phase) % n_fg
                rslots = rel_beacon_slots[fg]
                b_raw = u_frames[f, rslots]
                b_var = var_frames[f, rslots // (nc * 2)]
                b_list.append(np.clip(b_raw / (1.0 + b_var), -2.0, 2.0))
            b_stream = np.concatenate(b_list)
            found = beacon.find_beacon_superframe(b_stream, threshold=0.30, expected_mode=profile.mode_index)
            if found is not None and found.mode_index == profile.mode_index:
                gop_boundary_frames = [
                    f for f in range(p_phase, n_frames, n_fg)
                    if int(frame_starts[f]) + profile.gop_samples + la_need <= len(vals)
                ]
                if not gop_boundary_frames:
                    continue
                pick_f = gop_boundary_frames[-1]
                payload_start = int(frame_starts[pick_f])
                end_cfo = float(freq_offset + drift * (payload_start / float(fs) + 0.5 * profile.gop_duration_s - midpoint))
                return HFBlindAcquisition(
                    payload_start=payload_start,
                    freq_offset=end_cfo,
                    timing_metric=timing_metric,
                    pilot_score=best_p_score,
                    gop_phase=p_phase,
                    beacon=found,
                )

    raise ValueError("HF blind acquisition has not decoded a matching beacon yet")


# ---------------------------------------------------------------------------
# Fixed 2-D LMMSE Channel Estimator (delay-orthogonal n0, CFO-invariant lag)
# ---------------------------------------------------------------------------

class HFChannelStats:
    """Delay profile and CFO-derotated Doppler correlation accumulated across GOPs."""

    def __init__(self, profile: HFVideoProfile, memory_gops: float = 16.0):
        self.profile = profile
        self.nc = profile.carriers
        self.frequencies = baseband_frequencies(profile)
        self.delays = np.arange(-2 * profile.ncp, 2 * profile.ncp + 1, dtype=np.int64)
        self.taper = np.hanning(self.nc + 2)[1:-1]
        self.margin = int(np.ceil(profile.fs / (self.nc * profile.rs)))
        self.decay_per_pilot = float(np.exp(-1.0 / (memory_gops * profile.frames_per_gop)))
        self.window_shift = 0
        self.last_snr_db = float("nan")
        self.reset()

    def reset(self) -> None:
        self.profile_acc = np.zeros(len(self.delays), dtype=np.float64)
        self.profile_weight = 0.0
        self.lag_mag_acc = 0.0
        self.lag_power_acc = 0.0
        self.lag_weight = 0.0
        self.window_shift = 0

    def steering(self, delays: np.ndarray) -> np.ndarray:
        return np.exp(-2j * np.pi * np.outer(self.frequencies, delays) / self.profile.fs)

    def update_profile(self, pilots: np.ndarray, window_shift: int = 0, weight: float | None = None) -> None:
        h = np.atleast_2d(np.asarray(pilots, dtype=np.complex128))
        scale = float(np.mean(np.abs(h) ** 2))
        if scale <= 1e-18 or not np.isfinite(scale):
            return
        steer = self.steering(self.delays - int(window_shift))
        power = np.abs((h * self.taper) @ np.conj(steer)) ** 2
        count = float(len(h) if weight is None else weight)
        decay = self.decay_per_pilot ** count
        self.profile_acc = decay * self.profile_acc + count * np.mean(power, axis=0) / scale
        self.profile_weight = decay * self.profile_weight + count

    def support(self, floor: float = 4.0) -> tuple[int, int, float] | None:
        if self.profile_weight <= 0.0:
            return None
        prof = self.profile_acc / self.profile_weight
        median = float(np.median(prof))
        peak = float(prof.max())
        if median <= 0.0:
            return None
        threshold = max(peak * (10.0 ** (-1.5)), floor * median)
        interior = prof[1:-1]
        is_peak = (interior >= threshold) & (interior >= prof[:-2]) & (interior >= prof[2:])
        idx = np.flatnonzero(is_peak) + 1
        if idx.size == 0:
            idx = np.array([int(np.argmax(prof))])
        return int(self.delays[idx[0]]), int(self.delays[idx[-1]]), peak / median

    def update_correlation(self, mag_lag: float, sig_power: float, pairs: float) -> None:
        """Accumulate CFO-invariant |lag| correlation across adjacent pilots."""
        decay = self.decay_per_pilot ** pairs
        self.lag_mag_acc = decay * self.lag_mag_acc + float(mag_lag)
        self.lag_power_acc = decay * self.lag_power_acc + float(sig_power)
        self.lag_weight = decay * self.lag_weight + float(pairs)

    def doppler_spread(self) -> float | None:
        if self.lag_weight < 4.0 or self.lag_power_acc <= 0.0:
            return None
        rho = float(np.clip(abs(self.lag_mag_acc) / self.lag_power_acc, 1e-3, 0.9999))
        frame_s = self.profile.pilot_interval_s
        spread = 2.0 * np.sqrt(-np.log(rho) / 2.0) / (np.pi * frame_s)
        return float(np.clip(spread, 0.02, 4.0))


def _placement_shift(stats: HFChannelStats, current: int = 0) -> int:
    low = -(stats.profile.ncp - stats.profile.demod_backoff)
    high = stats.profile.demod_backoff
    if stats.profile_weight < 8.0:
        return current
    sup = stats.support(4.0)
    if sup is None or sup[2] < 3.5:
        return current
    d0, d1, _ = sup
    ncp = stats.profile.ncp
    if d0 - current >= 0 and d1 - current <= ncp:
        return current
    margin = 2
    if d1 - d0 > ncp - 2 * margin:
        shift = int(round((d0 + d1 - ncp) / 2.0))
    elif d0 - current < 0:
        shift = d0 - margin
    else:
        shift = d1 - ncp + margin
    return int(np.clip(shift, low, high))


def _delay_projection(stats: HFChannelStats, sup: tuple[int, int, float], window_shift: int) -> tuple[np.ndarray, int]:
    first = sup[0] - window_shift - stats.margin
    last = sup[1] - window_shift + stats.margin
    basis = stats.steering(np.arange(first, last + 1, dtype=np.int64))
    lam, vecs = np.linalg.eigh(basis @ basis.conj().T)
    u = vecs[:, lam > lam[-1] * 1e-4]
    return u @ u.conj().T, int(u.shape[1])


def _gaussian_corr(dt_frames: np.ndarray, spread_hz: float, frame_s: float) -> np.ndarray:
    return np.exp(-2.0 * (np.pi * (spread_hz / 2.0) * dt_frames * frame_s) ** 2)


def _fallback_linear_estimate(
    h_gop: np.ndarray,
    h_lookahead: np.ndarray | None,
    profile: HFVideoProfile,
) -> tuple[np.ndarray, float]:
    """Phase-aligned linear interpolation across pilots with frequency-smoothed n0 estimate."""
    nf, nc = h_gop.shape
    ds = profile.data_syms_per_frame
    spf = profile.syms_per_frame
    # Frequency smooth (3-tap binomial after bulk slope removal) for residual n0
    slopes = np.angle(np.sum(h_gop[:, 1:] * np.conj(h_gop[:, :-1]), axis=1))
    rot = np.exp(1j * slopes[:, None] * np.arange(nc))
    al = h_gop / rot
    ker = np.array([0.25, 0.5, 0.25])
    sm = np.apply_along_axis(lambda row: np.convolve(np.pad(row, 1, mode="edge"), ker, mode="valid"), 1, al)
    resid = float(np.mean(np.abs(al - sm) ** 2)) / (1.0 - 0.5)
    pwr = float(np.mean(np.abs(h_gop) ** 2))
    n0 = max(resid, pwr * 1e-7)

    out = np.empty((nf, ds, nc), dtype=np.complex128)
    for f in range(nf):
        before = h_gop[f]
        if f + 1 < nf:
            after = h_gop[f + 1]
        elif h_lookahead is not None:
            after = h_lookahead
        else:
            after = before
        common = float(np.angle(np.vdot(before, after)))
        al_after = after * np.exp(-1j * common)
        for s in range(ds):
            frac = (s + 1) / float(spf)
            out[f, s] = ((1.0 - frac) * before + frac * al_after) * np.exp(1j * frac * common)
    return out, n0


def estimate_hf_gop_channels(
    pilots_with_lookahead: np.ndarray,
    n_gops: int,
    stats: HFChannelStats,
    window_shift: int = 0,
    context: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate `(n_gops, nf, ds, nc)` data channels AND per-GOP delay-orthogonal `n0`."""
    p_all = np.asarray(pilots_with_lookahead, dtype=np.complex128)
    profile = stats.profile
    nf = profile.frames_per_gop
    ds = profile.data_syms_per_frame
    spf = profile.syms_per_frame
    nc = profile.carriers
    sup = stats.support(4.0)

    out_h = np.empty((n_gops, nf, ds, nc), dtype=np.complex128)
    out_n0 = np.empty(n_gops, dtype=np.float64)

    offsets = np.arange(1, spf, dtype=np.float64) / float(spf)
    frame_s = profile.pilot_interval_s

    if sup is None or stats.profile_weight < 8.0 or sup[2] < 3.5:
        for g in range(n_gops):
            g_p = p_all[g * nf : (g + 1) * nf]
            la = p_all[(g + 1) * nf] if (g + 1) * nf < len(p_all) else None
            out_h[g], out_n0[g] = _fallback_linear_estimate(g_p, la, profile)
        return out_h, out_n0

    projector, rank = _delay_projection(stats, sup, window_shift)
    hs_all = p_all @ projector.T
    residual_scale = float(nc) / max(nc - rank, 1)

    blocks = []
    for g in range(n_gops):
        lo = max(0, g * nf - context)
        hi = min(len(p_all), (g + 1) * nf + context)
        hs = hs_all[lo:hi]
        n0 = float(np.mean(np.abs(p_all[lo:hi] - hs) ** 2)) * residual_scale
        pwr = float(np.mean(np.abs(p_all[lo:hi]) ** 2))
        n0 = max(n0, pwr * 1e-7)
        n0_proj = n0 * rank / float(nc)
        p_sig = max(float(np.mean(np.abs(hs) ** 2)) - n0_proj, 0.0)
        lag = complex(np.mean(hs[1:] * np.conj(hs[:-1])))

        own = hs_all[g * nf : (g + 1) * nf]
        own_pwr = float(np.mean(np.abs(own) ** 2))
        if own_pwr > 1e-18:
            own_lag = complex(np.mean(own[1:] * np.conj(own[:-1])))
            pairs = float(nf - 1)
            # Strip common rotation before tracking Doppler spread across GOPs
            stats.update_correlation(
                abs(own_lag) * pairs / own_pwr,
                max(own_pwr - n0_proj, 0.0) * pairs / own_pwr,
                pairs,
            )
        blocks.append((lo, hi, hs, n0, n0_proj, p_sig, lag))

    spread = stats.doppler_spread()
    for g, (lo, hi, hs, n0, n0_proj, p_sig, lag) in enumerate(blocks):
        if spread is None or n0 <= float(np.mean(np.abs(p_all[lo:hi]) ** 2)) * 1e-6 or p_sig <= 0.25 * n0:
            g_p = p_all[g * nf : (g + 1) * nf]
            la = p_all[(g + 1) * nf] if (g + 1) * nf < len(p_all) else None
            est, fb_n0 = _fallback_linear_estimate(g_p, la, profile)
            out_h[g] = est
            out_n0[g] = n0 if n0 > 0 else fb_n0
            continue
        rotation = float(np.angle(lag)) / (2.0 * np.pi)
        times = np.arange(lo, hi, dtype=np.float64)
        derotated = hs * np.exp(-2j * np.pi * rotation * times)[:, None]
        rpp = p_sig * _gaussian_corr(times[:, None] - times[None, :], spread, frame_s)
        rpp += n0_proj * np.eye(len(times))
        frames = np.arange(g * nf, (g + 1) * nf, dtype=np.float64)
        targets = (frames[:, None] + offsets[None, :]).reshape(-1)
        rdp = p_sig * _gaussian_corr(targets[:, None] - times[None, :], spread, frame_s)
        w = np.linalg.solve(rpp, rdp.T).T
        est = (w @ derotated) * np.exp(2j * np.pi * rotation * targets)[:, None]
        out_h[g] = est.reshape(nf, ds, nc)
        out_n0[g] = n0
    return out_h, out_n0


def _pilot_residual_cfo_hz(pilots: np.ndarray, pilot_interval_s: float) -> float:
    if pilots.ndim != 2 or len(pilots) < 2:
        return 0.0
    # Cap per-carrier power at 3x median so a narrowband CW birdie cannot hijack CFO
    car_pwr = np.mean(np.abs(pilots) ** 2, axis=0)
    med = max(float(np.median(car_pwr)), 1e-18)
    w = np.minimum(1.0, (3.0 * med) / np.maximum(car_pwr, 1e-18))
    cross = np.sum((pilots[1:] * np.conj(pilots[:-1])) * w[None, :])
    if abs(cross) <= 1e-18:
        return 0.0
    return float(np.angle(cross)) / (2.0 * np.pi * float(pilot_interval_s))


def _estimate_snr_2500_db(h_pilots: np.ndarray, n0: float, profile: HFVideoProfile) -> float:
    total_var = float(np.mean(np.abs(h_pilots) ** 2))
    sig_var = max(total_var - n0, 0.0)
    if n0 <= 0.0 or total_var <= 0.0:
        return float("nan")
    snr_carrier = sig_var / n0
    snr_ref = snr_carrier * (profile.carriers * profile.rs / HF_SNR_REF_BW_HZ)
    return float(10.0 * np.log10(max(snr_ref, 1e-6)))


# ---------------------------------------------------------------------------
# Batch & Streaming Modulator / Demodulator API
# ---------------------------------------------------------------------------

@dataclass
class HFDemodResult:
    gops_latents: list[np.ndarray]
    gops_weights: list[np.ndarray]
    profile: HFVideoProfile
    freq_offset_hz: float
    sync_metric: float
    header_score: float
    snr_db: float
    beacon_chips: np.ndarray
    beacon: beacon.AETVBeaconResult | None
    callsign: str
    pilot_evm_pct: float = float("nan")
    pilot_timing_ppm: float = 0.0
    fresh_acquisition: bool = False

    @property
    def freq_offset(self) -> float:
        return self.freq_offset_hz


def modulate_hf_video_chunks(
    encoded_gops: Iterable[np.ndarray],
    profile: HFVideoProfile | str = "HF-SC22",
    callsign: str = "N0CALL",
    start_frame: int = 0,
    leadin_s: float = 0.1,
    total_gops: int | None = None,
) -> Iterable[np.ndarray]:
    """Stream encoded GOP latent vectors into continuous float32 passband audio chunks."""
    tx = HFVideoTransmitter(
        profile=profile,
        callsign=callsign,
        start_frame=start_frame,
        leadin_s=leadin_s,
    )
    iterator = iter(encoded_gops)
    cur = next(iterator, None)
    idx = 0
    while cur is not None:
        wav = tx.gop(cur)
        is_last = total_gops is not None and (idx + 1) >= int(total_gops)
        nxt = None if is_last else next(iterator, None)
        if nxt is None:
            wav = np.concatenate([wav, tx.finish(tail_s=0.20)])
        yield wav.astype(np.float32, copy=False)
        cur = nxt
        idx += 1


def modulate_hf_gops(
    gops: Iterable[np.ndarray],
    profile: HFVideoProfile | str = "HF-SC22",
    callsign: str = "N0CALL",
    start_frame: int = 0,
    leadin_s: float = 0.1,
    leadout_s: float = 0.1,
) -> np.ndarray:
    """Modulate one continuous transmission of 1..N GOPs with preamble + Golay header."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    gop_list = [np.asarray(g, dtype=np.float64).reshape(H3_LATENTS) for g in gops]
    if not gop_list:
        return np.zeros(0, dtype=np.float32)

    n_gops = len(gop_list)
    total_chips = n_gops * prof.beacon_chips_per_gop
    # Generate continuous beacon stream (reuse encode_superframe from aetv.beacon cleanly)
    n_frames_beacon = (total_chips + beacon.BEACON_CHIPS_PER_FRAME - 1) // beacon.BEACON_CHIPS_PER_FRAME
    bchips = beacon.generate_beacon_chips(
        n_frames=n_frames_beacon,
        start_frame=start_frame,
        callsign=callsign,
        mode_index=prof.mode_index,
    )[:total_chips]

    leadin = np.zeros(int(round(leadin_s * prof.fs)), dtype=np.float64)
    leadout = np.zeros(int(round(leadout_s * prof.fs)), dtype=np.float64)
    pre = preamble_waveform(prof)
    hdr = header_waveform(prof)

    gop_waves = []
    gop_mask = _smooth_data_mask_for_gop(prof)
    masks = [
        np.zeros(len(leadin) + len(pre), dtype=np.float64),
        np.ones(len(hdr), dtype=np.float64),
    ]
    for idx, y_lat in enumerate(gop_list):
        c_slice = bchips[idx * prof.beacon_chips_per_gop : (idx + 1) * prof.beacon_chips_per_gop]
        frame_syms = pack_hf_gop_symbols(y_lat, c_slice, prof)
        gop_waves.append(modulate_symbols(frame_syms, prof))
        masks.append(gop_mask)
    masks.append(np.zeros(len(leadout), dtype=np.float64))

    raw = np.concatenate([leadin, pre, hdr, *gop_waves, leadout])
    full_mask = np.concatenate(masks)
    return _apply_batch_cfr(raw, full_mask, prof)


def _equalize_gop_scfde(
    rx_gop_syms: np.ndarray,
    h_data: np.ndarray,
    n0: float,
    profile: HFVideoProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SC-FDE MMSE equalize one GOP `(nf, spf, nc)` and unpack `(y_rx, w_rx, bchips)`."""
    nf, ds, nc = profile.frames_per_gop, profile.data_syms_per_frame, profile.carriers
    eq_time = np.empty((nf * ds, nc), dtype=np.complex128)
    sym_vars = np.empty(nf * ds, dtype=np.float64)

    for f in range(nf):
        for s in range(ds):
            idx = f * ds + s
            r = rx_gop_syms[f, 1 + s]
            h = h_data[f, s]
            ph = np.abs(h) ** 2
            gk = ph / np.maximum(ph + n0, 1e-18)
            g_mean = float(np.clip(np.mean(gk), 1e-4, 1.0))
            y_freq = r * np.conj(h) / np.maximum(ph + n0, 1e-18)
            y_t = np.fft.ifft(y_freq) * np.sqrt(nc)
            eq_time[idx] = y_t / g_mean
            sym_vars[idx] = max((1.0 - g_mean) / g_mean, 1e-6)

    return unpack_hf_latents_mrc(eq_time, sym_vars, profile)


def demodulate_hf_gops(
    audio: np.ndarray,
    profile: HFVideoProfile | str = "HF-SC22",
    *,
    acquisition: HFAcquisition | None = None,
) -> HFDemodResult:
    """Acquire and demodulate all complete GOPs in a recorded passband waveform."""
    prof = get_profile(profile) if isinstance(profile, str) else profile
    vals = np.asarray(audio, dtype=np.float64).reshape(-1)
    scale = _impulse_robust_scale(vals)
    if scale <= 1e-12:
        raise ValueError("No signal energy")
    vals = vals / scale
    z = to_baseband(vals, prof)

    acq = acquire_hf(audio, prof) if acquisition is None else acquisition
    z_cfo = freq_correct(z, acq.freq_offset, prof.fs)
    frames_start = acq.preamble_start + prof.preamble_samples + prof.header_samples
    n_avail_frames = max(0, (len(z_cfo) - frames_start) // prof.frame_samples)
    n_gops = n_avail_frames // prof.frames_per_gop
    if n_gops == 0:
        raise ValueError("Insufficient audio length for a complete HF GOP")

    total_frames = n_gops * prof.frames_per_gop
    pilot_seq = zc_pilot(prof.carriers).astype(np.complex128)
    raw_pilots = np.asarray(
        [
            demod_window(z_cfo, frames_start + f * prof.frame_samples + prof.ncp, prof) / pilot_seq
            for f in range(total_frames)
        ],
        dtype=np.complex128,
    )

    refined_cfo = float(acq.freq_offset)
    res_cfo = _pilot_residual_cfo_hz(raw_pilots, prof.pilot_interval_s)
    if abs(res_cfo) > 1e-5:
        refined_cfo += res_cfo
        z_cfo = freq_correct(z, refined_cfo, prof.fs)
        raw_pilots = np.asarray(
            [
                demod_window(z_cfo, frames_start + f * prof.frame_samples + prof.ncp, prof) / pilot_seq
                for f in range(total_frames)
            ],
            dtype=np.complex128,
        )

    stats = HFChannelStats(prof)
    stats.update_profile(raw_pilots, window_shift=0)
    wshift = _placement_shift(stats, 0)
    backoff = prof.demod_backoff - wshift
    if wshift != 0:
        raw_pilots = np.asarray(
            [
                demod_window(z_cfo, frames_start + f * prof.frame_samples + prof.ncp, prof, backoff=backoff) / pilot_seq
                for f in range(total_frames)
            ],
            dtype=np.complex128,
        )
        stats.window_shift = wshift

    h_data_all, n0_all = estimate_hf_gop_channels(raw_pilots, n_gops, stats, window_shift=wshift)

    gops_latents: list[np.ndarray] = []
    gops_weights: list[np.ndarray] = []
    b_chips_all: list[np.ndarray] = []
    snr_vals: list[float] = []

    for g in range(n_gops):
        g_syms = np.empty((prof.frames_per_gop, prof.syms_per_frame, prof.carriers), dtype=np.complex128)
        for f in range(prof.frames_per_gop):
            f_idx = g * prof.frames_per_gop + f
            f_start = frames_start + f_idx * prof.frame_samples
            for s in range(prof.syms_per_frame):
                g_syms[f, s] = demod_window(z_cfo, f_start + s * prof.nsym + prof.ncp, prof, backoff=backoff)
        y_rx, w_rx, b_soft = _equalize_gop_scfde(g_syms, h_data_all[g], float(n0_all[g]), prof)
        gops_latents.append(y_rx)
        gops_weights.append(w_rx)
        b_chips_all.append(b_soft)
        snr_vals.append(_estimate_snr_2500_db(raw_pilots[g * prof.frames_per_gop : (g + 1) * prof.frames_per_gop], float(n0_all[g]), prof))

    beacon_cat = np.concatenate(b_chips_all) if b_chips_all else np.zeros(0, dtype=np.float64)
    beacon_res = beacon.find_beacon_superframe(beacon_cat, expected_mode=prof.mode_index)
    mean_snr = float(np.nanmean(snr_vals)) if snr_vals else float("nan")
    return HFDemodResult(
        gops_latents=gops_latents,
        gops_weights=gops_weights,
        profile=prof,
        freq_offset_hz=refined_cfo,
        sync_metric=acq.metric,
        header_score=acq.header_score,
        snr_db=mean_snr,
        beacon_chips=beacon_cat,
        beacon=beacon_res,
        callsign=beacon_res.callsign if beacon_res else "",
    )


class HFVideoTransmitter:
    """Streaming live HF SC-FDE transmitter using causal Hilbert & FIR filters."""

    def __init__(
        self,
        profile: HFVideoProfile | str = "HF-SC22",
        callsign: str = "N0CALL",
        start_frame: int = 0,
        leadin_s: float = 0.1,
    ):
        self.profile = get_profile(profile) if isinstance(profile, str) else profile
        self.callsign = callsign
        self.start_frame = int(start_frame)
        self.leadin_samples = int(round(leadin_s * self.profile.fs))
        self.conditioner = _CausalTXConditioner(self.profile)
        self._gop_mask = _smooth_data_mask_for_gop(self.profile)
        self._gop_count = 0
        self._chip_buffer = np.zeros(0, dtype=np.float64)
        self._chips_emitted = 0

    def _next_beacon_chips(self, count: int) -> np.ndarray:
        while len(self._chip_buffer) < count:
            frame_idx = (
                self.start_frame + self._chips_emitted // beacon.BEACON_CHIPS_PER_FRAME
            ) % (beacon.MAX_FRAME_COUNTER + 1)
            sf = beacon.encode_superframe(
                frame_idx,
                self.callsign,
                self.profile.mode_index,
            )
            self._chip_buffer = np.concatenate([self._chip_buffer, sf])
            self._chips_emitted += len(sf)
        out = self._chip_buffer[:count].copy()
        self._chip_buffer = self._chip_buffer[count:]
        return out

    def gop(self, latents: np.ndarray) -> np.ndarray:
        prof = self.profile
        chunks = []
        masks = []
        if self._gop_count == 0:
            lead = np.zeros(self.leadin_samples, dtype=np.float64)
            pre = preamble_waveform(prof)
            hdr = header_waveform(prof)
            acq_pre = np.concatenate([lead, pre])
            chunks.extend([acq_pre, hdr])
            masks.extend([np.zeros(len(acq_pre), dtype=np.float64), np.ones(len(hdr), dtype=np.float64)])

        bchips = self._next_beacon_chips(prof.beacon_chips_per_gop)
        psyms = pack_hf_gop_symbols(latents, bchips, prof)
        pwave = modulate_symbols(psyms, prof)
        chunks.append(pwave)
        masks.append(self._gop_mask)
        self._gop_count += 1
        return self.conditioner.process(np.concatenate(chunks), np.concatenate(masks))

    def finish(self, tail_s: float = 0.15) -> np.ndarray:
        n_tail = max(int(round(tail_s * self.profile.fs)), 200)
        z = np.zeros(n_tail, dtype=np.float64)
        return self.conditioner.process(z, z)


class _CarrierLostError(ValueError):
    """Raised when an active streaming HF lock loses the carrier / reaches EOF."""


class HFVideoReceiver:
    """Streaming HF SC-FDE receiver with 1-pilot lookahead LMMSE channel tracking."""

    def __init__(
        self,
        profile: HFVideoProfile | str = "HF-SC22",
        *,
        on_debug: Callable[[dict], None] | None = None,
    ):
        self.profile = get_profile(profile) if isinstance(profile, str) else profile
        self._on_debug = on_debug
        self.buffer = np.zeros(0, dtype=np.float64)
        self._locked = False
        self._fresh_acq = False
        self._cfo_hz = 0.0
        self._stats = HFChannelStats(self.profile)
        self._beacon_hist = np.zeros(0, dtype=np.float64)
        self.last_beacon: beacon.AETVBeaconResult | None = None
        self._lost_gops = 0
        self._samples_consumed = 0
        self._last_blind_attempt_end = 0
        self._pending_advance_adj = 0

    def reset(self) -> None:
        self.buffer = np.zeros(0, dtype=np.float64)
        self._locked = False
        self._fresh_acq = False
        self._cfo_hz = 0.0
        self._stats.reset()
        self._beacon_hist = np.zeros(0, dtype=np.float64)
        self.last_beacon = None
        self._lost_gops = 0
        self._samples_consumed = 0
        self._last_blind_attempt_end = 0
        self._pending_advance_adj = 0

    def _emit_debug(self, event: dict) -> None:
        if self._on_debug is not None:
            try:
                self._on_debug(event)
            except Exception:
                pass

    def _shift_profile_acc(self, shift_samples: int) -> None:
        if shift_samples == 0:
            return
        acc = self._stats.profile_acc
        shifted = np.roll(acc, -shift_samples)
        if shift_samples > 0:
            shifted[-shift_samples:] = 0.0
        else:
            shifted[:-shift_samples] = 0.0
        self._stats.profile_acc = shifted
        self._stats.window_shift = 0

    def _decode_one_gop(self, seg: np.ndarray, has_lookahead_pilot: bool) -> HFDemodResult:
        prof = self.profile
        self._pending_advance_adj = 0
        scale = _impulse_robust_scale(seg)
        if scale <= 1e-12:
            raise _CarrierLostError("Silent tracking segment")
        z = to_baseband(seg / scale, prof)
        z_cfo = freq_correct(z, self._cfo_hz, prof.fs)
        pilot_seq = zc_pilot(prof.carriers).astype(np.complex128)

        n_pilots = prof.frames_per_gop + (1 if has_lookahead_pilot else 0)
        wshift = _placement_shift(self._stats, self._stats.window_shift)
        backoff = prof.demod_backoff - wshift

        raw_pilots = np.asarray(
            [demod_window(z_cfo, f * prof.frame_samples + prof.ncp, prof, backoff=backoff) / pilot_seq for f in range(n_pilots)],
            dtype=np.complex128,
        )
        p_init = raw_pilots[: prof.frames_per_gop]
        init_pwr = float(np.mean(np.abs(p_init) ** 2))
        if init_pwr <= 1e-18:
            raise _CarrierLostError("Zero pilot power")
        t_coh = float(np.abs(np.mean(p_init[:-1] * np.conj(p_init[1:]))) / init_pwr) if len(p_init) > 1 else 0.0
        f_coh = float(np.abs(np.mean(p_init[:, :-1] * np.conj(p_init[:, 1:]))) / init_pwr) if p_init.shape[1] > 1 else 0.0

        # Bail out before mutating _cfo_hz or channel stats during a deep fade
        # Enforce ZC pilot frequency coherence so periodic interferers cannot hold lock
        if f_coh < 0.13 or max(t_coh, f_coh) < 0.16:
            raise _CarrierLostError(f"Lost HF carrier (f_coh {f_coh:.2f}, t_coh {t_coh:.2f})")

        # Guarded damped CFO update only when temporal pilot coherence is reliable
        if t_coh >= 0.25:
            res_cfo = _pilot_residual_cfo_hz(p_init, prof.pilot_interval_s)
            if abs(res_cfo) > 1e-5:
                step_cfo = float(np.clip(0.85 * res_cfo, -4.0, 4.0))
                self._cfo_hz += step_cfo
                z_cfo = freq_correct(z, self._cfo_hz, prof.fs)
                raw_pilots = np.asarray(
                    [demod_window(z_cfo, f * prof.frame_samples + prof.ncp, prof, backoff=backoff) / pilot_seq for f in range(n_pilots)],
                    dtype=np.complex128,
                )

        p_gop = raw_pilots[: prof.frames_per_gop]
        gop_pwr = float(np.mean(np.abs(p_gop) ** 2))
        if gop_pwr <= 1e-18:
            raise _CarrierLostError("Zero pilot power")
        t_coh = float(np.abs(np.mean(p_gop[:-1] * np.conj(p_gop[1:]))) / gop_pwr) if len(p_gop) > 1 else 0.0
        f_coh = float(np.abs(np.mean(p_gop[:, :-1] * np.conj(p_gop[:, 1:]))) / gop_pwr) if p_gop.shape[1] > 1 else 0.0

        # Ignore lookahead pilot if the transmission ended (silent leadout) or dropped out
        if has_lookahead_pilot and len(raw_pilots) > prof.frames_per_gop:
            la_pwr = float(np.mean(np.abs(raw_pilots[-1]) ** 2))
            if la_pwr < 0.25 * gop_pwr:
                raw_pilots = raw_pilots[: prof.frames_per_gop]

        self._stats.update_profile(p_gop, window_shift=wshift)
        self._stats.window_shift = wshift
        h_data, n0 = estimate_hf_gop_channels(raw_pilots, 1, self._stats, window_shift=wshift)
        snr_db = _estimate_snr_2500_db(p_gop, float(n0[0]), prof)
        if f_coh < 0.13 or (snr_db < -6.0 and max(t_coh, f_coh) < 0.20):
            raise _CarrierLostError(f"Lost HF carrier (SNR {snr_db:.1f} dB, f_coh {f_coh:.2f}, t_coh {t_coh:.2f})")

        # Continuous sample-clock drift tracking: keep full delay support inside [2, ncp-2]
        sup = self._stats.support(4.0)
        if sup is not None and sup[2] >= 3.5:
            d0, d1, _ = sup
            raw_adj = 0
            if d0 < 2 and d1 <= prof.ncp - 2:
                raw_adj = d0 - prof.demod_backoff
            elif d1 > prof.ncp - 2 and d0 >= 2:
                raw_adj = d1 - (prof.ncp - prof.demod_backoff)
            elif d0 < 2 or d1 > prof.ncp - 2:
                raw_adj = int(round(0.5 * (d0 + d1) - prof.ncp * 0.5))
            if abs(raw_adj) >= 2:
                self._pending_advance_adj = int(np.clip(raw_adj, -10, 10))

        g_syms = np.empty((prof.frames_per_gop, prof.syms_per_frame, prof.carriers), dtype=np.complex128)
        for f in range(prof.frames_per_gop):
            f_start = f * prof.frame_samples
            for s in range(prof.syms_per_frame):
                g_syms[f, s] = demod_window(z_cfo, f_start + s * prof.nsym + prof.ncp, prof, backoff=backoff)
        y_rx, w_rx, b_soft = _equalize_gop_scfde(g_syms, h_data[0], float(n0[0]), prof)

        self._beacon_hist = np.concatenate([self._beacon_hist, b_soft])[-(3 * beacon.SUPERFRAME_LEN) :]
        b_res = beacon.find_beacon_superframe(self._beacon_hist, expected_mode=prof.mode_index)
        if b_res is not None:
            self.last_beacon = b_res
        evm_pct = float(100.0 * np.sqrt(max(float(n0[0]), 0.0) / gop_pwr))
        fresh = self._fresh_acq
        self._fresh_acq = False
        return HFDemodResult(
            gops_latents=[y_rx],
            gops_weights=[w_rx],
            profile=prof,
            freq_offset_hz=self._cfo_hz,
            sync_metric=1.0,
            header_score=1.0,
            snr_db=snr_db,
            beacon_chips=b_soft,
            beacon=self.last_beacon,
            callsign=self.last_beacon.callsign if self.last_beacon else "",
            pilot_evm_pct=evm_pct,
            pilot_timing_ppm=0.0,
            fresh_acquisition=fresh,
        )

    def _unlock_reset(self, reason: str) -> None:
        self._locked = False
        self._fresh_acq = False
        self._cfo_hz = 0.0
        self._lost_gops = 0
        self._pending_advance_adj = 0
        self._stats.reset()
        self._beacon_hist = np.zeros(0, dtype=np.float64)
        self.last_beacon = None
        self._emit_debug({"event": "candidate_rejected", "reason": reason})

    def feed(self, audio: np.ndarray) -> list[HFDemodResult]:
        chunk = np.asarray(audio, dtype=np.float64).reshape(-1)
        if chunk.size:
            self.buffer = np.concatenate([self.buffer, chunk])
        prof = self.profile
        out: list[HFDemodResult] = []
        min_acq = prof.preamble_samples + prof.header_samples + prof.gop_samples
        blind_min = 6 * prof.fs
        blind_max = 15 * prof.fs
        # Reserve 1 lookahead symbol+CP for boundary-free demod & next-GOP pilot LMMSE
        la_need = prof.nsym

        while True:
            if not self._locked:
                # 1. Fast preamble path on the newest buffered window
                locked_now = False
                if len(self.buffer) >= min_acq:
                    pre_win = min(len(self.buffer), min_acq + prof.fs // 2)
                    pre_start = len(self.buffer) - pre_win
                    try:
                        acq = acquire_hf(self.buffer[pre_start:], prof)
                    except ValueError:
                        acq = None
                    if acq is not None and acq.header_score >= 0.25:
                        payload_start = pre_start + acq.preamble_start + prof.preamble_samples + prof.header_samples
                        # Lock immediately at payload_start even if the first GOP
                        # has not completely arrived yet; otherwise subsequent
                        # chunks would slide pre_start past the preamble.
                        self._cfo_hz = acq.freq_offset
                        self._locked = True
                        self._fresh_acq = True
                        self._lost_gops = 0
                        self._pending_advance_adj = 0
                        self._stats.reset()
                        self._beacon_hist = np.zeros(0, dtype=np.float64)
                        self.last_beacon = None
                        self._emit_debug(
                            {
                                "event": "gop_accepted",
                                "sync_metric": acq.metric,
                                "header_score": acq.header_score,
                                "freq_offset": acq.freq_offset,
                            }
                        )
                        self._samples_consumed += payload_start
                        self.buffer = self.buffer[payload_start:]
                        locked_now = True

                if locked_now:
                    continue

                # 2. Blind mid-broadcast fallback once >= 6 s are buffered
                stream_end = self._samples_consumed + len(self.buffer)
                if len(self.buffer) >= blind_min and (stream_end - self._last_blind_attempt_end) >= prof.fs // 2:
                    self._last_blind_attempt_end = stream_end
                    self._emit_debug({"event": "blind_search_started", "stream_sample": int(stream_end)})
                    win_len = min(len(self.buffer), blind_max)
                    win_start = len(self.buffer) - win_len
                    try:
                        blind = blind_acquire_hf(self.buffer[win_start:], prof)
                    except ValueError as exc:
                        self._emit_debug({"event": "blind_candidate_rejected", "reason": str(exc)})
                    else:
                        payload_start = win_start + blind.payload_start
                        self._cfo_hz = blind.freq_offset
                        self._locked = True
                        self._fresh_acq = True
                        self._lost_gops = 0
                        self._pending_advance_adj = 0
                        self._stats.reset()
                        self._beacon_hist = np.zeros(0, dtype=np.float64)
                        self.last_beacon = blind.beacon
                        self._emit_debug(
                            {
                                "event": "gop_accepted",
                                "sync_metric": blind.timing_metric,
                                "header_score": blind.pilot_score,
                                "freq_offset": blind.freq_offset,
                                "blind": True,
                            }
                        )
                        self._samples_consumed += payload_start
                        self.buffer = self.buffer[payload_start:]
                        continue

                # Retain up to 15 s of history for blind mid-broadcast acquisition
                if len(self.buffer) > blind_max:
                    drop = len(self.buffer) - blind_max
                    self._samples_consumed += drop
                    self.buffer = self.buffer[drop:]
                elif len(self.buffer) >= min_acq:
                    self._emit_debug({"event": "candidate_rejected"})
                break
            else:
                if len(self.buffer) < prof.gop_samples + la_need:
                    break
                seg = self.buffer[: prof.gop_samples + la_need]
                try:
                    res = self._decode_one_gop(seg, has_lookahead_pilot=True)
                except _CarrierLostError as exc:
                    self._lost_gops += 1
                    if not self._fresh_acq and self._lost_gops < 3:
                        # Coast through brief 1-2 GOP QSB fades without losing lock
                        self._samples_consumed += prof.gop_samples
                        self.buffer = self.buffer[prof.gop_samples :]
                        continue
                    self._unlock_reset(str(exc))
                    self._samples_consumed += prof.fs // 4
                    self.buffer = self.buffer[prof.fs // 4 :]
                    continue
                self._lost_gops = 0
                out.append(res)
                adv = max(0, prof.gop_samples + self._pending_advance_adj)
                if self._pending_advance_adj:
                    self._shift_profile_acc(self._pending_advance_adj)
                    self._pending_advance_adj = 0
                self._samples_consumed += adv
                self.buffer = self.buffer[adv:]
        return out

    def flush(self) -> list[HFDemodResult]:
        """Flush final buffered GOP without waiting for a lookahead pilot, then unlock."""
        prof = self.profile
        out: list[HFDemodResult] = []
        if self._locked and len(self.buffer) >= prof.gop_samples:
            seg = self.buffer[: prof.gop_samples]
            try:
                out.append(self._decode_one_gop(seg, has_lookahead_pilot=False))
            except _CarrierLostError:
                self.reset()
                return out
            self._samples_consumed += prof.gop_samples
            self.buffer = self.buffer[prof.gop_samples :]
        self._locked = False
        self._fresh_acq = False
        self._cfo_hz = 0.0
        self._lost_gops = 0
        self._pending_advance_adj = 0
        self._stats.reset()
        self._beacon_hist = np.zeros(0, dtype=np.float64)
        self.last_beacon = None
        return out
