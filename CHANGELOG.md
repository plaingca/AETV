# Changelog

All notable changes to AETV are documented in this file.

## [v0.1.33] - 2026-12-18

### KiwiSDR Map Picker
- Replaced CartoDB Dark Matter tiles (which now require an API key and render watermarked images) with no-API-key **Esri World Dark Gray Base + Reference** label tiles, keeping OpenStreetMap as a fallback.
- Bumped the disk tile cache directory to `map_tiles_v2` so previously cached CartoDB watermarked PNGs are bypassed automatically.
- Composited base + reference overlays off the GUI thread using `QImage` and converted to `QPixmap` on the GUI thread.

## [v0.1.32] - 2026-12-18

PR: [#52](https://github.com/plaingca/AETV/pull/52)

### KiwiSDR Reception & Map Picker
- Switched narrowband HF modes (`HF-SC22`, `V8`, `V9`, `V0–V5`) on KiwiSDR to Upper Sideband (`SET mod=usb`) capture with `AudioToPassband` fractional clock resampling.
- Requested uncompressed 16-bit PCM audio (`SET compression=0` sent before and after `SET mod=`), surfaced `USB (PCM)` vs `USB (ADPCM)` telemetry in status, and added gentle startup manual-gain leveling with `SET agc=0`.
- Added `ImaAdpcmDecoder` fallback and full `SND_FLAG_*` bitmask decoding, plus port-80, HTTPS/WSS, proxy URL, `Origin`/`SET auth`/`/kiwi/<token>/SND`, `badp`/`down`/`too_busy`/`redirect` handling, redirect cache, proxy backoff, and handshake/stall watchdogs.
- Retained legacy pre-`v1.837` receiver compatibility (`ext_api=None`) while strictly respecting explicit `ext_api=0` access restrictions.
- Added an interactive KiwiSDR map picker (`Pick on map…` / **Receive → Pick Kiwi on map…**) with CartoDB Dark Matter / OSM cached tiles and an offline vector world map fallback, TX QTH range rings, great-circle paths, Direct vs. Proxy pins, **Direct only** filter, and single-shot **Test connection** checks.
- Disabled intrusive receiver auto-selection by default (`kiwi_auto_select = False`) so manually entered/selected KiwiSDR hosts are never overridden.

### HF-SC22 Sync, False-Lock Rejection & Blind Acquisition
- Replaced single-peak CFO estimation in `acquire_hf()` with a fast 33-point coarse CFO grid (`±200 Hz`, `12.5 Hz` spacing, `scipy.fft.next_fast_len` + `complex64`) and 2-D `(cfo, offset)` NMS so in-band CW birdies cannot hijack CFO.
- Added a `(+P, -P)` polarity-reversal check against non-reversing `(+P, +P)` and replaced unsigned header correlation with signed `Re(vdot)` plus CW-capped MRC Golay decoding verifying `(mode_index, version)` — eliminating false locks on 50 Hz OTH radar chirps, SMPS combs, multi-tone FT8-like QRM, wrong-mode (`HF-SC24`) broadcasts, and mid-broadcast payload.
- Enforced Zadoff-Chu pilot frequency coherence (`f_coh >= 0.13`) during tracking and stopped coasting on an unconfirmed first GOP.
- Added CW-robust residual CFO estimation (3× median power cap), continuous sample-clock drift tracking, and 1–2 GOP QSB fade coasting.
- Overhauled mid-broadcast blind acquisition (`blind_acquire_hf()`): tight passband prefilter before analytic CP timing, linear frequency-drift estimation and compensation (`_blind_frequency_drift()`), ambiguity-free integer-bin disambiguation, multipath delay-support centering inside the cyclic prefix, per-carrier CW Wiener notching, per-GOP 2-D LMMSE channel estimation, all-frame 12-phase beacon search (`threshold=0.30`), and a 15 s blind history buffer.

### Windows GUI Polish
- Suppressed flashing `AETV-Audio.exe` (and `rigctl`, `ffmpeg`, `ITURHFProp`, FT8) console windows on Windows via `creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)`.
- Fixed delayed / low-FPS webcam preview during transmit by adding non-blocking `CameraFrameBuffer.latest_frame()` and polling it from a 50 ms `QTimer` in `TransmitPanel` so the preview stays real-time even while the Windows audio worker blocks per GOP; kept 4-D GOP previews paced at `mode.fps` for screen/clip/file sources.
- Added two-way sync between the Kiwi **TX dial** field and the top **HF operating frequency** control (`RadioPanel.set_hf_frequency()`, `ReceivePanel.dialFrequencyChanged`, and `ReceivePanel.set_kiwi_dial()`).

## [v0.1.31] - 2026-12-10

- Added **HF-SC22** (`H3-V2 Sharp + TFlow-RX HR`, 384×216 receive / 192×108 transmit at 3.33 fps over 2.25 kHz SSB SC-FDE) to the AETV GUI and Model Manager.
- Upgraded H3 Video to H3-V2 Sharp + TFlow-RX V3-HR (384×216) and enabled on-demand Hugging Face model downloads in BBFM-Station.
- Included standalone Windows BBFM Station and DM32 duplex radio updates ([#49](https://github.com/plaingca/AETV/pull/49), [#50](https://github.com/plaingca/AETV/pull/50), [#51](https://github.com/plaingca/AETV/pull/51)) and Q250 A/V Windows DirectML fixes ([#46](https://github.com/plaingca/AETV/pull/46)).
