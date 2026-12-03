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
