<p align="center">
  <img src="aetv/assets/aetv-logo.png" alt="AETV logo" width="280">
</p>

<h1 align="center">AETV</h1>

<p align="center"><strong>Live video that keeps going when the radio channel gets ugly.</strong></p>

<p align="center">
  <a href="https://github.com/plaingca/AETV/actions/workflows/ci.yml"><img src="https://github.com/plaingca/AETV/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/plaingca/AETV/actions/workflows/release-packages.yml"><img src="https://github.com/plaingca/AETV/actions/workflows/release-packages.yml/badge.svg" alt="Release packages"></a>
</p>

AETV sends moving color video over amateur-radio audio paths and direct SDR
links. It uses a learned video codec and OFDM/SC-FDE waveforms designed to fade
gracefully as noise and multipath increase—more like analog television than
an all-or-nothing video call. **Q250 A/V** adds learned stereo audio to the
direct-SDR picture link.

The station app handles camera or file playback, reception, soundcards,
FlexRadio network audio, CAT/PTT, public KiwiSDR monitoring, and local channel
simulation from one window.

## Release modes

| Mode | Best for | Picture | Radio path |
|---|---|---:|---:|
| **Standard channel** | Typical HF/VHF SSB paths and CPU-only stations | 192×108 at 6 fps | Fits a standard transmit channel |
| **HF-SC22** | 100 W HF SSB transceiver and dipole paths | 384×216 at 3.33 fps | 2.25 kHz SSB audio path (400–2600 Hz SC-FDE) |
| **Wide 4 kHz** | Radios with a 4 kHz audio path | 192×108 at 6 fps | 4 kHz audio channel |
| **Wide 8 kHz** | Higher-detail links through FlexRadio or other wide audio paths | 256×144 at 12 fps | 8 kHz occupied bandwidth, 24 kHz audio |
| **AC16** | Wider video or audio/video SDR links | 256×144 at 10 fps | 16 kHz video or 20 kHz A/V |
| **Q250 (H3)** | Live video over direct SDR | 512×288 at 16 fps | 250 kHz I/Q channel |
| **Q250 A/V** | Live video with 48 kHz stereo JSCC audio | 512×288 at 16 fps | 250 kHz I/Q channel with 50 kHz split-edge audio |

Select the same mode at both stations.

### Get on air with QuadRF and the H3 model

Q250 uses the **QuadRF H3** video model. You can link two QuadRFs or stream
between a QuadRF and a PlutoSDR in either direction. The QuadRF receiver
combines four antenna channels. RTL-SDR is also supported for receive.

1. Open **File > Model Manager**, select **Q250**, and click **Download selected**.
   The checksum-verified FP16 ONNX bundle is about 5.6 GB.
   [H3 model manifest](https://huggingface.co/AETV/AETV/blob/24f14c11a5917eb2bb72600220bdb81ed72f92da/quadrf-h3-250k.runtime.json)
2. Select **Q250** in the station window and choose **QuadRF**, **PlutoSDR**,
   or **RTL-SDR** under **Receive**. In **RF details**, enter the QuadRF
   address (usually `quadrf.local:55132`), the Pluto URI (usually
   `ip:192.168.2.1`), or the RTL-SDR serial. With two QuadRFs, enter distinct
   TX and RX addresses.
3. Set the same **RF center** on both ends, leave **Auto frequency correction**
   enabled and click **Listen**. The waterfall covers 500 kHz and the receive
   status shows the measured offset after lock.
4. On the transmitter, select **Radio** and your device under **Transmit via**.
   Select **Webcam** or **Screen** and press **Send** to stream new frames
   while capture continues. **Length** sets the number of four-frame groups.
   Select **Stream until cancelled** for an open-ended transmission, then
   press **Cancel** to release the radio.

On Windows, use the GPU package for DirectML inference. To check your GPU,
run `.\AETV-Benchmark.exe --mode Q250 --device dml --warmup 2 --repeats 12`
from the extracted folder. Four frames take 250 ms on air. The setup guide
covers gains, receiver frequency correction, and decoding a saved capture.
[QuadRF and PlutoSDR guide](docs/quadrf-receive.md#live-receive-and-transmit-in-the-gui)

### Q250 stereo audio

Starting with v0.1.29, **Q250 A/V** carries 48 kHz stereo audio alongside
the 512×288, 16 fps picture. The KVAE/JSCC audio codec uses 50 kHz of RF
bandwidth split across both edges of the picture carriers. The complete
A/V signal fits in the 250 kHz Q250 I/Q channel.

1. In **File > Model Manager**, install **Q250** and **Q250 stereo audio**.
   The [audio ONNX bundle](https://huggingface.co/AETV/Q250-Audio) is a separate
   checksum-verified download of about 911 MiB.
2. Select **Q250 A/V** at both stations. Transmit with PlutoSDR or QuadRF and
   receive with PlutoSDR, QuadRF, or RTL-SDR.
3. Media files send their stereo program track. Webcam and screen sources use
   the selected microphone and send the mono input to both channels. Choose a
   program-audio output on the receive side. Saved MP4s retain stereo.

In a 36-second Pluto-to-RTL-SDR antenna test on an RTX 4090, the live pipeline
presented all 576 frames and all 36 seconds of stereo with zero capture
discontinuities, queue drops, or gaps between audio blocks.
[Q250 A/V setup](docs/quadrf-receive.md#q250-av) · [Validation notes](https://github.com/plaingca/AETV/pull/45)

### HF-SC22 and KiwiSDR monitoring

**HF-SC22** pairs the H3-V2 Sharp video encoder and TFlow-RX HR decoder
(192×108 transmit, 384×216 receive at 3.33 fps) with a 2.25 kHz SC-FDE waveform
built for 100 W HF SSB stations and dipole paths. It includes a Golay-verified
polarity-marked preamble, Zadoff-Chu pilot tracking, QSB fade coasting, and
mid-broadcast blind synchronization (with linear frequency-drift compensation,
multipath delay centering, and CW birdie rejection).

When monitoring over public **KiwiSDR** receivers:
- AETV captures Upper Sideband (**USB**) audio using uncompressed 16-bit PCM
  (`compression=0`) with automatic IMA-ADPCM fallback, fractional clock
  resampling, HTTPS/WSS and port-80 support, and proxy/redirect handling.
- Open **Pick on map…** (or **Receive → Pick Kiwi on map…**) to browse public
  receivers on an interactive map with TX QTH range rings, Direct vs. Proxy
  pins, a **Direct only** filter, and a single-shot **Test connection** button.
- Setting the Kiwi **TX dial** stays synchronized both ways with the **HF
  operating frequency** control at the top of the window. Auto-selection is
  disabled by default so manually chosen receivers are not overridden.

## See it over the channel

These one-second, held-out evaluation grids come from the checksum-pinned
release checkpoints. They loop automatically on GitHub; click one to play the
higher-quality MP4.

### Standard channel

The `v8-hf3k-face-gan` grids show the source, clean loopback, 18/12/6/0 dB
paths, good and poor multipath, and a measured 40 m-like path at 192×108 and
6 fps.

| Interview motion | Presenter tracking | Canopy detail |
|---|---|---|
| [![Standard-channel interview evaluation](docs/demos/standard-interview-motion.gif)](docs/demos/standard-interview-motion.mp4) | [![Standard-channel presenter evaluation](docs/demos/standard-presenter-motion.gif)](docs/demos/standard-presenter-motion.mp4) | [![Standard-channel canopy evaluation](docs/demos/standard-canopy-motion.gif)](docs/demos/standard-canopy-motion.mp4) |

### Wide 8 kHz

The `v8-flex8k-ota-rxfix` grids show the source, clean loopback, 18/12/6/0 dB
paths, and two multipath fading profiles at 256×144 and 12 fps.

| Moving water | Forest tracking | Fine detail |
|---|---|---|
| [![Wide-channel ocean evaluation](docs/demos/ocean-motion.gif)](docs/demos/ocean-motion.mp4) | [![Wide-channel forest evaluation](docs/demos/forest-motion.gif)](docs/demos/forest-motion.mp4) | [![Wide-channel flower evaluation](docs/demos/flower-motion.gif)](docs/demos/flower-motion.mp4) |

The Wide 8 kHz model was also exercised over a 40 m FlexRadio path. A 71-GOP
off-air receiver-validation sweep and the full measurement notes are in
[the performance report](docs/performance.md).

## Download and run on Windows

1. Download the current Windows zip from
   [Releases](https://github.com/plaingca/AETV/releases).
2. Extract it anywhere.
3. Run `AETV.exe`.

The portable builds include Python and the app libraries, but no model weights
or PyTorch. When no release mode has a valid model, the first launch opens
**Model Manager** and asks which checksum-pinned ONNX bundles to download from
[AETV/AETV on Hugging Face](https://huggingface.co/AETV/AETV). Download sizes
vary by mode. Open **File > Model Manager** later to install or verify another
model, including the separate **Q250 stereo audio** bundle. Models are cached in
`%LOCALAPPDATA%\AETV\models` on Windows and `$XDG_CACHE_HOME/aetv/models` (or
`~/.cache/aetv/models`) on Linux. `AETV_MODEL_DIR` overrides that location.
Windows may show a SmartScreen prompt until release binaries are code-signed.
FFmpeg is included in the portable packages, so opening source videos and
saving received MP4 files do not require a separate system installation.

FlexRadio control, serial PTT, VOX/manual PTT, soundcards, and Hamlib direct rig
control are self-contained. Windows packages include the official dynamically
loaded Hamlib 4.7.2 runtime under LGPL-2.1-or-later, its licence, and an exact
source link. The DLL remains replaceable with an ABI-compatible Hamlib build.

Choose the CPU build for the Standard channel mode. Choose the GPU build for
Wide 8 kHz, Q250, or extra processing headroom. It uses Windows DirectML, so it can
run on current NVIDIA, AMD, and Intel GPUs without bundling the multi-gigabyte
CUDA/cuDNN training stack, and it still has a CPU fallback.

Linux, Windows CPU, and Windows GPU packages are built and smoke-tested on
GitHub Actions workers. Run the **Release packages** workflow manually for
short-lived downloadable artifacts; version tags such as `v0.1.2` publish the
files to GitHub Releases.

## What hardware works?

For the Standard channel and Wide 8 kHz measurements below, one group of
pictures (GOP) represents one second on air. Q250 has a 250 ms GOP budget.

Measured on a Ryzen 7 5800X (8 cores/16 threads):

| Release mode | Encode | Decode | Result |
|---|---:|---:|---|
| Standard channel, CPU | 414 ms | 629 ms | Real-time half-duplex transmit and receive |
| Wide 8 kHz, CPU | 1,182 ms | 1,962 ms | Not real time |

Measured on an RTX 4080 with the native CUDA development backend:

| Release mode | Encode | Decode |
|---|---:|---:|
| Standard channel, CUDA | 13 ms | 19 ms |
| Wide 8 kHz, CUDA | 34 ms | 71 ms |

The redistributable GPU package uses DirectML rather than the CUDA development
backend, so timings vary by Windows driver and GPU. Run its included benchmark
to measure the deployed backend directly.

For CPU-only use, a recent 8-core/16-thread desktop is a practical baseline for
Standard channel mode. Slower machines can still decode recordings, but may not
keep up live. Wide 8 kHz should be treated as a GPU mode for now. Run the
included benchmark on another rig for a direct answer:

```powershell
AETV-Benchmark.exe --mode V8 --device cpu
```

Detailed methodology and current machine results live in
[docs/performance.md](docs/performance.md).

## First contact

- Enter your callsign in **Settings**.
- For a standard SSB audio path select **Standard channel**. For a QuadRF link
  select **Q250** and follow the setup steps above.
- Select the radio input/output devices and configure CAT/PTT if desired.
- Audio settings can optionally emit or receive an analytic stereo I/Q signal
  with independent I/Q↔L/R or I/Q↔R/L mappings. Mono remains the default in
  both directions. Matching TX and RX modes support a direct stereo audio
  loopback test without RF hardware.
- Use **Local loopback** first. It exercises the complete modem without keying a radio.
- Confirm your licence, regional band plan, occupied bandwidth, frequency, and power before transmitting.

AETV identifies transmissions, but it cannot decide whether a frequency or
bandwidth is legal at your station.

The window adapts from 1366×768 laptops through 4K desktops. **Send**, **Cancel**,
and receive controls stay below the previews; transmit setup is grouped into
**Source**, **Clips**, **Audio**, and **Route** tabs. **RF details** opens tuning
and gain controls, and **View → Log** shows or hides the station log. Larger
windows give more space to video and arrange the eight clips in a single row.

### V8 audio/video transport

The station application's **V8 A/V** transport keeps the V8 video codec while
placing analog voice below a frequency-shifted V8 waveform. Select the
microphone and received program-audio output in the transmit and receive
panes. The audio/video power and clip-audio/microphone faders remain active
during transmission and are sampled for each GOP. Prepared clips use their
edited media-file audio; webcam and screen sends use microphone audio only.
Voice is delayed by one GOP so it plays alongside decoded video.

V8 A/V uses 12 kHz audio and requires an approximately 5 kHz transmit and
receive passband. A normal 2.7 kHz SSB filter will remove the video branch.

### Prepared clips

Clip-bank slots, trim points, and framing choices are saved as you edit them.
Prepared clips return after restarting AETV once the selected model loads.
Unchanged clips reuse cached encoding and previews; changes to the source file,
edit, or model trigger preparation again. Keep the original media files available,
including for program audio. Clearing the per-user cache rebuilds preparation
without removing the saved clip bank.

## Run from source

Source installs are for development; most operators should use the Windows
release.

```powershell
git clone https://github.com/plaingca/AETV.git
cd AETV
uv sync --extra gui --extra train
uv run aetv-gui
```

Source development keeps PyTorch available for native checkpoints and training.
The GUI prefers the same ONNX runtime bundles as the portable packages and
verifies every component's size and SHA-256 before treating a mode as installed.
Set `AETV_OFFLINE=1` to disable Model Manager downloads or `AETV_MODEL_DIR` to
choose the cache location. Command-line tools retain automatic default-model
download behavior unless offline mode is enabled.

The release builders use two isolated environments: a temporary CPU-only Torch
environment exports each checkpoint to fixed-shape ONNX encoder/decoder graphs,
then a clean ONNX Runtime environment freezes the GUI. PyTorch remains in the
`train` extra and is never copied into an operator package.

## Build, test, and contribute

```powershell
uv sync --extra gui --extra train --extra dev
uv run pytest -q
uv run python scripts/benchmark_inference.py --mode V8 --device cpu
./scripts/build_windows.ps1 -Runtime cpu
./scripts/build_linux.sh
```

The build fetches and verifies both pinned training checkpoints, exports the
runtime graphs for an offline packaged smoke test, then removes all model files
before producing the archive. The Linux release CI also installs
`appimagetool`, and the Linux builder emits both a portable `.tar.gz` and an
executable `.AppImage`; local Linux builds must provide `appimagetool` on
`PATH` or through `APPIMAGETOOL`. Use `-Runtime gpu` for the DirectML build
(`-Runtime cuda` remains a compatibility alias).

Training can capture and publish a final runtime bundle directly:

```powershell
uv run python scripts/train.py ... --export-onnx --runtime-name my-model
uv run python scripts/train.py ... --push-onnx-to-hub `
  --runtime-name my-model --runtime-repo AETV/AETV
```

Hub publication is opt-in and uses the normal `HF_TOKEN`/Hugging Face login.
The exporter writes a `.release.json` containing the exact byte counts and
SHA-256 values needed to pin a newly promoted release model.

The modem contract, model experiments, OTA notes, training commands, and
hardware integrations are kept in [docs](docs/) so the main page can stay
focused on operating the software. Start with the
[ham operator guide](docs/ham-guide.md), [model index](models/README.md),
[propagation planner](docs/propagation-planner.md), and
[CHANGELOG.md](CHANGELOG.md).

## Licence

AETV is released under the [Artistic License 2.0](LICENSE). Third-party notices
are collected in [NOTICE](NOTICE).

## AC16 and direct SDR trial

AC16 (256×144 at 10 fps) is available through Model Manager. **AC16 A/V** adds
mono audio in the first 3.3 kHz of a 20 kHz waveform using the same checkpoint.
Direct SDR support includes Pluto transmit
and Pluto/RTL-SDR receive, plus experimental HackRF transmit/receive, an RF IQ
waterfall, frequency dial, and separate gain
controls. See [AC16 and SDR operation](docs/ac16-gui-and-sdr.md) for setup and
portable-runtime details.

## BBFM speech station

Use the Windows/Linux [BBFM Station](docs/bbfm-station.md) to operate KVAE-Audio
and optional RADE LMR60 through a DM32 programming cable or receive on an RTL-SDR.
