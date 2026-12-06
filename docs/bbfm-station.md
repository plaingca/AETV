# AETV BBFM Station

A half-duplex speech station for Windows and Linux. Send and receive with one
Baofeng DM-32UV and its programming cable, or listen from a separate RTL-SDR.
The receiver runs on the computer and plays speech on its selected output device.

## Set up the radio

For cable RX or TX, install the [BBFM RadioFoundry preview](https://github.com/plaingca/RadioFoundry/releases/tag/bbfm-station-preview).
Follow the [codec-preserving DM32 install steps](https://github.com/plaingca/RadioFoundry/blob/codex/dm32-bbfm/BBFM-DM32.md).
Updating from RadioFoundry uses the RAM stub and verifies the installed AMBE
codec before and after. A first install from factory firmware uses the supported
manufacturer image and RadioFoundry's normal codec merge. The station app
connects to a running radio and contains no firmware writer.

Select a 25 kHz wide analog FM simplex channel. Set the lowest power level for
station TX. For RTL-SDR receive alone, the DM32 setup is optional.

## Install the station

Get the appropriate operator kit and the `kvae-bbfm-onnx.zip` bundle from the
preview release. Extract the kit, then extract the model bundle inside the kit folder.

- **Windows x64** requires 64-bit Python 3.12 with the Python Launcher.
  Run **Install-BBFM.cmd** once, then open **Start-BBFM.cmd**. This installs
  ONNX Runtime DirectML in the station's local environment. For RTL-SDR, the
  kit includes the receive utility. Install WinUSB on the RTL-SDR interface
  following AETV's [Windows driver instructions](sdr-portable-setup.md). The DM32's
  programming cable uses its normal serial driver and appears as a COM port.
- **Linux x64** requires Python 3.10 or newer, its venv module, and PortAudio.
  On Debian or Ubuntu install `python3-venv libportaudio2 libegl1 libgl1 libxcb-cursor0 libxkbcommon-x11-0`.
  For RTL-SDR receive add `rtl-sdr`. Open a terminal in the kit folder and
  run `bash install-bbfm.sh --cuda` for NVIDIA CUDA, or
  `bash install-bbfm.sh` for CPU. Run `bash start-bbfm.sh` to open the app.
  Give your user access to the serial port through the distribution's serial
  access group. If the CH340 device appears in USB listings and has no
  `/dev/ttyUSB*` port, check the kernel log for an existing USB driver claim.
- **Optional RADE mode** uses `rade-lmr60-<platform>-x64.zip` from the same
  release. Extract it and run **Install-RADE.cmd** or
  `bash install-rade.sh` once. Select **RADE BBFM · LMR60** on the Station
  tab, then select its extracted model folder in Setup.

In **Setup**, verify the detected model folder or browse to it, then press **Test inference**.
The app displays the active backend. KVAE includes the encoder, decoder, and
noise-aware refiner in ONNX form. Automatic selection prefers DirectML on
Windows and CUDA when available. If GPU initialization fails, select **CPU**
for compatibility testing. RADE uses the upstream CPU analysis/synthesis and
model. Both ends must use the same over-the-air mode.

## Operate

1. Choose a mode and receive source and enter the frequency in MHz. For DM32
   cable RX or TX, the station reads the handheld's frequency, tunes its VFO
   when needed, and verifies the frequency before opening the stream. TX
   also requires the handheld's transmit frequency to match. For RTL-SDR,
   enter the dongle's index or serial.
2. Choose **Start listening**. Decoded speech plays on the selected speakers.
3. Enter the radio's exact simplex frequency and select its programming cable
   to transmit. Choose **Start talking**, speak after the buffering status
   appears, then choose **Finish over**. The station drains the buffered speech
   and resumes listening if it was receiving before the over. The radio
   automatically releases PTT at the end of the over or host timeout.
4. Use **Stop** to abort a session. A call sign in Setup adds Morse identification
   before and after an over. The DM32 TX peak and RTL tuner gain can be adjusted
   in Setup.

The **KVAE-Audio** mode uses AETV spectral-tight framing at 4,800 real symbols/s.
The **RADE** option uses the upstream LMR60 checkpoint, LPCNet features, FARGAN
synthesis, and the published 2,400-symbol/s real single-carrier modem at
zero-Hz center. This is the public `dr-bbfm` reference modem geometry, distinct
from the 4,800-symbol/s radio demonstration described in the RADE paper.
The radio accepts 8 kHz PCM for either mode.

On a supported BK4819-equipped DM32, the station automatically enables the
upstream RX audio filter bypass for both BBFM modes. This requires the classic
DM32 hardware variant, idle 25 kHz wide analog FM, and RadioFoundry built with
`FM_SAMPLE_STREAM` and `FM_RX_FILTER_BYPASS`. The station status shows
**BK4819 filter bypass active** after readback. The receive session restores the
filters before a station over and reapplies the bypass when listening resumes.
If the radio is retuned or changes modes during the session, the station
reacquires when idle wide FM is available again.
[RadioFoundry firmware dependency](https://github.com/plaingca/RadioFoundry/pull/1)

With legacy firmware or hardware, the status shows **Legacy RX**. For KVAE on
that route, **Setup → DM32 RX equalizer → Use pilot-based MMSE for KVAE**
enables an experimental correction for the DM32's receive audio response.
A first-order compensation helps acquire the signal.
The receiver then estimates the remaining distortion from each frame's sync
word and uses the separate pilot symbols to decide whether to apply the MMSE
correction. This uses the existing waveform and transmitter. The setting is
off by default and is skipped while the BK4819 bypass is active.

On two saved DM32 recordings of the same RF test fixture, this option
recovered all 120 frames and 4.8 seconds of speech in each recording. The
uncorrected runs recovered 13 and 26 frames, respectively. A fresh over-the-air
burst with a different 4.8-second utterance and the standard embedded pilots
also recovered 120 frames with the option enabled, versus 13 frames with it off.
The corrected speech scored 0.711 STOI, compared with 0.968 from the matching
RTL-SDR capture. These tests cover one physical DM32.

## Validation

The firmware preserve-codec install and discriminator streaming were exercised
on one physical DM32. A six-second passive capture delivered 47,200 samples
with no discontinuities and returned the radio to idle. An RTX 4090 decoded all 750 frames from the saved 30-second
DM32-to-RTL OTA capture with the station's I/Q and ONNX receiver. The RX RAM route
has not yet had a passband sweep or a two-handheld over-the-air test. Windows
DirectML performance requires testing on a Windows machine with a compatible GPU.

Developers can install the station from this branch with `pip install -e '.[station]'`
plus one ONNX Runtime package, then run `aetv-bbfm-station`. Use
`scripts/export_bbfm_station.py` with PyTorch, Diffusers 0.42 or newer, and ONNX
to export the KVAE graphs. The [mode architecture and evidence](bbfm-dm32.md)
describe the transmitter, receiver, and RF comparisons.
