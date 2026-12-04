# QuadRF Q250 receive

The portable AETV package can turn a bounded four-antenna ScaleRF QuadRF capture
into a 512×288, 16 fps MP4. Use a Q250 transmission with the QRF beacon enabled
(`--beacon-sync --beacon-diversity` in the OTA harness). The receiver verifies
Q250 beacon counters before decoding. This workflow captures first and decodes
afterward from the console.

## Capture on the QuadRF

Copy `drivers/sources/quadrf_rx_cap.cpp` from the portable package to the
QuadRF's Raspberry Pi. The source checkout has the same file under `scripts/`.
Build it on the radio with the C++ compiler and the SoapySDR development package.
It uses the QuadRF image's SoapySDR `mipi` driver and its four native RX lanes.
Make sure the radio is available for capture before running the helper.

```sh
g++ -O3 -mcpu=cortex-a76 -std=c++17 -pthread quadrf_rx_cap.cpp -lSoapySDR -o quadrf_rx_cap
./quadrf_rx_cap --out q250.cs16 --sec 8 --freq-hz 5800000000 --if-hz 350000 --gain 45
```

The example tunes 5.800 GHz and centers the recorded passband at +350 kHz
relative to that tune. Set the RF/IF, gain and polarization to match your setup.
Start the capture ahead of the burst. Copy both `q250.cs16` and
`q250.cs16.json` to the AETV computer. The sidecar provides the nominal sample
rate and capture health. The IQ file contains little-endian signed 16-bit
`I0,Q0,I1,Q1,I2,Q2,I3,Q3` pairs for each sample time.

## Decode in the package

From the extracted package directory, run the following command. On Windows,
use `./AETV-Benchmark.exe`. When using an AppImage, pass `quadrf-receive` and
its arguments directly to the AppImage. With the Python distribution, use
`aetv quadrf-receive`.

```sh
./AETV-Benchmark quadrf-receive q250.cs16 --start 1 --seconds 5 --gops 8 --out q250.mp4
```

Select a window containing the burst and at least three complete GOPs. If
needed, use `--cfo-hz` for the approximate signed Q250 carrier offset **in the
recorded capture**, after the radio's digital IF has been removed. For raw
captures without metadata, supply `--sample-rate` in Hz.

The first decode downloads the checksum-pinned Q250 ONNX bundle (about 5.6 GB)
into the AETV model cache. Use `--checkpoint /path/to/quadrf-h3-250k.runtime.json`
for an existing bundle. Keep the external decoder data alongside the graphs.
The default `--device auto` uses the package's available provider. CPU decoding
is supported for offline playback. The Linux GPU package can use CUDA with a
compatible NVIDIA driver.

See the [ScaleRF QuadRF documentation](https://scalerf.com/docs/) for the radio
and SoapySDR setup.

## Live receive and transmit in the GUI

1. Load the **Q250** model. A GPU is needed to keep up with continuous
   16 fps inference. Select **QuadRF**, **PlutoSDR**, or **RTL-SDR** under **Receive**.
2. In **RF details**, enter the QuadRF RX address and gain if using QuadRF.
   For RTL-SDR, enter the dongle's serial and the RX gain. Set **RF center**
   to the Q250 signal's on-air center, then apply the RF settings. Keep the
   QuadRF wired to the workstation's network when using it.
3. Click **Listen** to receive. The waterfall shows the tuned baseband and
   video appears after Q250 timing and the transmitted callsign are verified.
4. For transmit, select the **Radio** route and choose **QuadRF** or
   **PlutoSDR** under **Transmit via**. Enter the QuadRF TX address and gain
   or the Pluto URI and gain, then apply. Press **Send** to start. Webcam
   and screen video is encoded and sent four frames at a time. A short lead-in
   using the first group gives the receiver time to acquire the signal.
   Select **Stream until cancelled** for continuous webcam or screen video,
   or set a **Length** in GOPs for a timed transmission.

The two QuadRF address fields are independent. A QuadRF and a Pluto can be
selected in either direction, or you can enter two different QuadRF addresses.
With distinct radios, the GUI leaves receive running during transmit. For a
70 cm setup, select **PlutoSDR** to transmit and **RTL-SDR** to receive and
enter the locally coordinated ATV center. Q250 uses the selected radios'
tuning ranges. For QuadRF use the radio's existing SoapySDRServer, usually at
`quadrf.local:55132`. Close any app that is using the same radio stream before
opening it in AETV. When using a Pluto for 5.8 GHz, its hardware and firmware
must support that frequency.

With **Auto frequency correction** on, Q250 searches ±125 kHz around the
selected RF center, verifies the callsign and counters, and tracks the pilot
as the radios drift. The receive status shows the measured offset in kHz.
The 500 kHz waterfall averages spectral power from all four QuadRF inputs and
stays centered on the selected RF frequency, so you can see the signal shift
when you swap radios. The hardware tunes about 256 kHz below that frequency to keep
its DC notch clear of the video carriers. The transmitter places its oscillator
about 350 kHz below the video center to keep transmit LO leakage out of the
occupied channel as well. Turn automatic correction off to
center the search on a manual offset. I/Q capture runs
independently of demodulation. All receivers sample at 1.024 MS/s.
QuadRF sends the four antenna channels in larger TCP records, and Pluto uses
buffered IIO transfers over USB. RTL-SDR supplies a single I/Q channel via `rtl_sdr`.

Live receive keeps up to sixteen verified GOPs waiting for inference and discards
older queued GOPs if decoding falls behind. Decoder state restarts when the
counter sequence breaks. Q250 transmission through QuadRF uses its first TX
antenna.

The Windows GPU build runs the published FP16 model through DirectML. For
Q250 it uses frame-wise 2D convolutions and fused normalization and attention.
The first model load prepares the GPU graphs before
opening a radio. To measure the local card, run
`AETV-Benchmark.exe --mode Q250 --device dml --warmup 2 --repeats 12`.
One Q250 GOP is 250 ms. Full-duplex codec headroom is 250 ms divided by
encode-plus-decode time. The radio, demodulator and display take additional time.

## Q250 A/V

Select **Q250 A/V** to send the Q250 picture with 48 kHz stereo program audio.
Both stations must select Q250 A/V. It uses its own beacon mode and a 250 kHz
RF allocation, including the tracking pilot. The audio occupies 25 carriers
split across the two edges of the 192 kHz picture. Video GOPs remain 250 ms.

Use the Q250 video model and install **Q250 stereo audio** in **File →
Model Manager**. Model Manager downloads and verifies the separate
[Q250 audio bundle](https://huggingface.co/AETV/Q250-Audio). For manual
installation, keep all four ONNX files next to `q250-audio.json` and select
that manifest in **Settings → Station → Q250 audio model**. Audio inference
uses the video runtime's compute device.

Video files use their program track. Webcam and screen sources use the
selected microphone and send the mono input to both stereo channels. The
receiver plays audio and presents its corresponding picture in one-second
blocks. Saved MP4s retain stereo. The decoder uses one audio word of
lookahead and a short playout buffer to absorb inference and reception jitter.

To export the bundle from the stereo JSCC training checkpoints, run
`python -m scripts.export_q250_audio --help` from a source checkout with
the training dependencies and `diffusers` with KVAE Audio support.
