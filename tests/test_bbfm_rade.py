from types import SimpleNamespace

import numpy as np

from aetv import bbfm_rade_sync
from aetv.bbfm_rade_sync import PcmFrameTracker


PILOT = np.array([1, 1, 1, 1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1, -1, -1], np.float32)


def make_tracker(monkeypatch):
    monkeypatch.setattr(bbfm_rade_sync, "StreamResampler", lambda *_: lambda x: x)
    modem = SimpleNamespace(rrc=np.ones(1, np.float32), p25_frame_sync=PILOT,
                            Nsync_syms=len(PILOT), Nframe_syms=96)
    return PcmFrameTracker(modem)


def pcm_frames(signs):
    clock = np.zeros((len(signs), 384), np.int8)
    for frame, sign in zip(clock, signs):
        if sign:
            frame[:64:4] = 64 * PILOT * sign
            frame[64::4] = 16 * sign
    return np.r_[np.zeros(180, np.int8), clock.ravel(), np.zeros(900, np.int8)]


def feed(tracker, pcm, chunk_size):
    return [part for start in range(0, len(pcm), chunk_size)
            for part in tracker.push(pcm[start:start+chunk_size].tobytes())]


def test_pcm_requires_matching_pilots_a_frame_apart(monkeypatch):
    for signs in ([1, 0, 0, 0], [1, -1, 0, 0]):
        assert feed(make_tracker(monkeypatch), pcm_frames(signs), 800) == []


def test_pcm_holds_through_eight_missing_pilots(monkeypatch):
    pcm = pcm_frames([1, 1, *([0] * 8), 1, 1])
    frames = feed(make_tracker(monkeypatch), pcm, 800)
    assert all(frame is not None for frame in frames[:12])
    np.testing.assert_allclose(frames[0], .25, atol=1e-6)
    np.testing.assert_allclose(frames[10], .25, atol=1e-6)


def test_pcm_reacquires_after_holdover_expires(monkeypatch):
    pcm = pcm_frames([1, 1, *([0] * 10), -1, -1])
    frames = feed(make_tracker(monkeypatch), pcm, 800)
    assert frames[10] is None
    np.testing.assert_allclose(frames[11], .25, atol=1e-6)


def test_pcm_tracking_is_independent_of_chunk_boundaries(monkeypatch):
    pcm = pcm_frames([1, 1, 0, 0, 1, 1, 0, 1, 1])
    a = feed(make_tracker(monkeypatch), pcm, 800)
    b = feed(make_tracker(monkeypatch), pcm, 37)
    assert len(a) == len(b)
    for left, right in zip(a, b):
        if left is None:
            assert right is None
        else:
            np.testing.assert_allclose(left, right)
