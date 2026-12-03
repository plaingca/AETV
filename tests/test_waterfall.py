import numpy as np

from aetv.gui.waterfall import automatic_levels, spectrum_dbfs


def test_spectrum_dbfs_is_fft_size_independent_for_a_tone():
    peaks = []
    for size in (512, 1024, 2048):
        phase = np.arange(size) * (2.0 * np.pi * 32.0 / size)
        dbfs, _ = spectrum_dbfs(np.sin(phase).astype(np.float32))
        peaks.append(float(dbfs.max()))
    assert max(abs(peak) for peak in peaks) < 0.05
    assert max(peaks) - min(peaks) < 0.01


def test_automatic_levels_keeps_flat_noise_out_of_highlights():
    rng = np.random.default_rng(7)
    noise = rng.normal(-57.0, 2.0, 512)
    floor, ceiling = automatic_levels(noise)
    normalized_noise = np.clip((noise - floor) / (ceiling - floor), 0.0, 1.0)
    assert ceiling - floor >= 32.0
    assert np.percentile(normalized_noise, 95) < 0.25


def test_automatic_levels_preserves_strong_carrier_contrast():
    values = np.full(512, -70.0, dtype=np.float32)
    values[200:208] = -28.0
    floor, ceiling = automatic_levels(values)
    assert floor <= -69.0
    assert ceiling >= -29.0


def test_q250_rf_waterfall_draws_both_offset_channel_edges():
    from PySide6.QtWidgets import QApplication
    from aetv.config import AETV_MODES
    from aetv.gui.waterfall import Waterfall
    from aetv.q250_live import RX_IF, RX_RATE
    from aetv.sdr import IQPreview

    app = QApplication.instance() or QApplication([])
    waterfall = Waterfall()
    waterfall.resize(640, 100)
    ring = IQPreview(RX_RATE, 5.8e9, AETV_MODES["Q250"])
    ring.lo_hz = ring.frequency_hz - RX_IF
    offsets = [-220000, 110000, 235000]
    t = np.arange(32768) / RX_RATE
    tones = sum(0.15 * np.exp(2j * np.pi * (RX_IF + f) * t) for f in offsets)
    # Two opposite-phase antenna inputs carry the signal. Lane zero is faded.
    ring.write(np.stack((np.zeros_like(tones), tones, -tones, np.zeros_like(tones))))
    waterfall.set_ring(ring)
    waterfall.tick()
    image = waterfall._image
    width = image.width() - round(12 * waterfall.devicePixelRatio())
    for freq in offsets:
        x = round((0.5 + freq / 500000) * width)
        assert max(image.pixelColor(i, 0).value() for i in range(x-1, x+2)) >= 200
    waterfall.close()
