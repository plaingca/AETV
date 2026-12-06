# 4,800-baud KVAE BBFM for the DM32-UV

BBFM sends mono KVAE-Audio over a tethered pair of DM32-UVs on a 25 kHz
analog FM channel. The host sends pulse-shaped real amplitudes as instantaneous
FM deviation and reads demodulated PCM back over the programming cable.
The 4,800-symbol/s framing and direct modulation path are based on
[RADE's BBFM design](https://arxiv.org/html/2509.17286v1#S6).
AETV uses its own sync, soft symbols and interleaver.

Each 20 ms KVAE frame gives 64 source coordinates. A full-rank transform
whitens them before transmission. A 40 ms wire frame contains 128 systematic
amplitudes, 32 analog parity amplitudes, 24 sync symbols and 8 indexed
pilots. Ten codec frames are interleaved over five wire frames. Each
five-value code group carries four source coordinates and half their sum.
The interleaver places one value from each code group in each wire frame.
Once synchronized, the receiver can recover coordinates when any one
40 ms frame is erased in the 200 ms block. It weights surviving symbols
by the sync and pilot error. Companding and PCM quantization make transport
lossy even with a clean signal.

The nominal one-sided audio baseband extends from DC to 2.88 kHz, with
root-raised-cosine roll-off 0.20. The receiver acquires frame phase from
consecutive syncs and indexed pilots, tracks the sample clock, and restarts
acquisition after an extended loss or a reported cable gap. It emits a
200 ms audio block while the following block provides decoder context.
Receive WAVs concatenate recovered blocks. A short source is padded to the
next 200 ms boundary.

The receiver compares a flat audio path with bounded first-order
high-pass corrections using the existing sync and pilot symbols in the
first decoded block. It reports the selected model as `audio_corner_hz`
and estimates it again after a detected end marker or a cable gap. With noisy
pilots, the decoder also uses the amplitude compander and the uncertainty
of each source estimate when applying parity. Both changes use the same
wire format and firmware. On `decode` and `receive`, `--rx-flat` bypasses
the audio-path correction and the noise-aware latent estimator for comparison.
The end marker must occur on a block boundary with payload energy
consistent with an empty frame.

Receive synthesis runs the original KVAE weights in FP32. The bundled
256-wide, eight-layer transformer uses the pilot residuals and the adjacent latent
groups to refine the center group before synthesis. The correction
ramps in with the measured error, and its context fits the existing
200 ms decoder lookahead. The original 64 coordinates, parity and pilot
layout are used on the wire.

## Host

Install PyTorch for the host's device, Diffusers with
`AutoencoderKLKVAEAudio` support (tested with 0.43.0), and PySerial.
Install sounddevice for a live microphone or speaker. Both stations use the
same [mono KVAE model](https://huggingface.co/kandinskylab/KVAE-Audio)
and bundled transform. The default device is CUDA. Use `--vae` for
a cached model root containing `diffusers/`.

```sh
python -m pip install -e . 'diffusers>=0.43' 'pyserial>=3.5' 'sounddevice>=0.4.6'
aetv bbfm encode speech.wav burst.s8
aetv bbfm decode burst.s8 decoded.wav
```

The signed-byte file is headerless mono at 8,000 samples/s. It starts
with 100 ms of lead-in and ends with a marker and 100 ms of guard.
`decode` and `receive` accept `--no-refiner` for an FP32-only comparison.
Use `--precision bf16 --no-refiner` on CUDA to reproduce the previous
adaptive receiver. The bundled transformer uses the default latent
transform. To use a custom transform with a transformer trained for it,
pass the matching checkpoint with `--refiner`.

For the experimental spectral-protection preset, add
`--protection spectral` to both stations. It uses the bundled PCA
transform and inverted pilot words to identify its framing. The
ordinary `equal` preset is the default.

```sh
aetv bbfm encode speech.wav burst.s8 --protection spectral
aetv bbfm decode burst.s8 decoded.wav --protection spectral
```

## DM32 firmware

The [BBFM RadioFoundry fork](https://github.com/plaingca/RadioFoundry/tree/codex/dm32-bbfm)
contains the cable PCM transport, the TX RAM path, and the experimental RX RAM
discriminator tap. Use its [codec-preserving install instructions](https://github.com/plaingca/RadioFoundry/blob/codex/dm32-bbfm/BBFM-DM32.md).
See [BBFM Station](bbfm-station.md) for the Windows and Linux station GUI.

## Bench setup

Select the same 25 kHz analog FM simplex channel on both radios. Use the
serial device for each programming cable. The probe and cable timing test
run without keying. Both directions must sustain at least 8,000 samples/s.

```sh
aetv bbfm probe --port /dev/ttyUSB0
aetv bbfm cable-test --port /dev/ttyUSB0 --seconds 30
```

The DM32 transmits BBFM through the HR_C7000's FM TX RAM with its FM
voice filter and pre-emphasis disabled. The RX path uses the 8 kHz
modem RX RAM fed by the FD6818. Measure
linearity and peak deviation with a 1 kHz test signal into a dummy load
and a calibrated monitor. Sweep across the rest of the BBFM audio band and
check RX response with a known modulated signal through attenuation.
`play-pcm` and `capture-pcm` take the same signed-byte format as the
offline commands. The TX peak sets the normalized full-scale value
before the board's TX RAM modulation scaling. Calibrate the resulting
deviation in hertz for the installed firmware.
RX gain (1–32) scales the RX sample before quantization. Choose it from
measurements of both signal and clipping. See the [RadioFoundry modem measurements](https://github.com/RadioFoundry/RadioFoundry/blob/03b18806fc9fea69d942cee21bf6f3451e4cf408/docs/spec/modem-hrc7000.md#85-fm-receive-audio-to-the-cpu).

Start RX first. On the transmitter, hold **SK1**, below PTT, after the
sender prompts you, then release it at completion. The main PTT shorts
the UART input on the DM32. The firmware requires a fresh SK1 press and
stops transmission on key release, a stop request, or host inactivity.

```sh
aetv bbfm receive --port /dev/ttyUSB0 --gain "$RX_GAIN" --seconds 40 --out received.wav --play
aetv bbfm send --port /dev/ttyUSB1 --tx-peak "$TX_PEAK" --mic --seconds 30 --allow-rf
```

Set `RX_GAIN` and `TX_PEAK` to the measured values. Use `--input
speech.wav` in place of `--mic --seconds 30` to send a WAV. Audio
device selection is supported through `--audio-device`.

For a bounded unattended burst, add `--auto-key-hz` with the exact
wide-FM simplex frequency already selected on the DM32. Cable keying
requires the lowest power setting. The firmware unkeys on stop, after a
second without cable activity, or when the absolute burst deadline
expires. The command allows up to 40 seconds including the transmit lead
and drain. Live microphone transmission primes a short software queue
before keying and encodes speech concurrently with cable writes.

```sh
aetv bbfm send --port /dev/ttyUSB0 --input speech.wav --tx-peak "$TX_PEAK" \
    --auto-key-hz "$TX_HZ" --allow-rf
```

## Validation

On 432.750 MHz at the DM32's lowest power setting, timed cable keying
sent three paired 3.2-second BBFM and analog FM utterances. The RTL-SDR
measured less than 0.13 dB difference between the received carrier powers.
The 4,800-baud `spectral-tight` mode recovered 240 of 240 frames with
zero erasures. Mean wideband PESQ was 3.92 for BBFM and 2.69 for analog
FM on the original captures. The analog reference used the same TX RAM
path with 300–3,000 Hz voice shaping and software pre-emphasis and
de-emphasis.

The same captured I/Q, replayed with paired Gaussian noise in a 16.6 kHz
IF bandwidth, gave BBFM mean PESQ of 3.60 at 9 dB C/N and 2.89 at 6 dB.
Analog FM scored 1.48 and 1.21. BBFM delivered all nine replay bursts
at 3 dB C/N and fell to 32% mean output duration at 0 dB. Analog FM
continued to emit audio and noise at 0 dB. The replay measures the
additive-noise response of the captured path. The listener in this test
was the RTL-SDR.

A continuous 30-second speech run used the same station settings. Six
speech clips were fed in 100 ms chunks at audio rate, and an RTX 4090
encoded and decoded while the DM32 was transmitting. The transmitter
reported zero FIFO underruns. The RTL receiver recovered all 750 frames
and emitted all 150 speech blocks before unkeying. The 95th-percentile
I/Q backlog was 128 ms. The station identification and framing brought
total carrier time to 36.51 seconds.

### Software cable bench

The 115,200-baud 8N1 link leaves 28.65 ms TX and 28.82 ms RX per
100 ms sample block after serialization of a full request and reply.
The FIFO holds 256 ms and primes TX at 200 ms. A 30-second test with
the production Python codec, two instances of the patched C parser and
sample FIFOs, and a paced speech source recovered all 750 wire frames
and 30 seconds of audio. Both emulated links added 20 ms turnaround and
30 ms more on every twentieth reply. There were zero cable gaps and zero
TX underruns during payload. First decoded audio took about 1.19 s
from first capture. This time includes codec lookahead and cable pacing.
Speaker playback and physical radio, USB, and RF timing were outside
this test. The DM32 build and firmware host checks passed.

```sh
python scripts/bench_bbfm_dm32.py /path/to/RadioFoundry speech.wav bench.wav \
    --vae /path/to/cached/kv-audio
```

A matched equal-carrier-power simulation of the original receiver on
12 EARS utterances used a 25 kHz FM profile, a common 8.3 kHz IF cutoff
and paired RF noise. The BBFM model assumed a flat direct path,
1.8 kHz deviation per full-scale
cable byte and signed-byte transport in both directions. The conventional
FM model used its voice bandpass, emphasis and ±5 kHz peak limiter.

| RF C/N | BBFM PESQ-WB | Voice FM PESQ-WB | BBFM eSTOI | Voice FM eSTOI |
| --- | ---: | ---: | ---: | ---: |
| Clean | 3.00 | 2.36 | 0.895 | 0.772 |
| 21 dB | 2.90 | 2.02 | 0.867 | 0.690 |
| 15 dB | 2.54 | 1.87 | 0.817 | 0.643 |
| 9 dB | 1.79 | 1.66 | 0.707 | 0.578 |

All BBFM frames acquired in this simulation. Mean 99% occupied bandwidth
was 4.44 kHz for BBFM and 12.14 kHz for voice FM under these settings.

### Updated receiver

The same 12 test utterances were decoded from identical captures with
both receivers. The high-pass cases put a first-order filter after the
FM discriminator and before RX cable quantization.

| Audio path | RF C/N | Original PESQ-WB | Updated PESQ-WB | Original eSTOI | Updated eSTOI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | Clean | 3.00 | 3.00 | 0.895 | 0.895 |
| Flat | 9 dB | 1.79 | 1.89 | 0.707 | 0.746 |
| 100 Hz high-pass | 15 dB | 1.93 | 2.55 | 0.743 | 0.817 |
| 300 Hz high-pass | 15 dB | 1.57 | 2.44 | 0.658 | 0.808 |

At 6 dB C/N on the flat path, eSTOI rose from 0.562 to 0.618.
The updated receiver averaged 121.5 of 125 frames and missed the final
marker in two of the 12 clips.

Repeating the paced 30-second software bench with a 100 Hz high-pass
selected the 110 Hz correction and recovered all 750 frames with zero
cable gaps and zero TX underruns. Use `--highpass-hz 100` to model this
filter in the bench script.

### FP32 synthesis and the first trained receiver

With the original weights loaded separately at each precision and
exact streamed coordinates, changing receive synthesis from BF16 to
FP32 raised mean wideband PESQ from 2.79 to 3.29 on eight development
clips with the same encoder. The smaller refiner trained on 2,416
paired latent windows from the simulated BBFM RF link, then through
the frozen FP32 decoder. A wider four-layer transformer also trained
on the same windows. The smaller waveform-trained model scored higher
on the 9 dB development clips and was the first default refiner.

| Same captured bytes, 12 held-out EARS clips | Previous receiver | FP32 only | FP32 and trained refiner |
| --- | ---: | ---: | ---: |
| Clean | 3.00 | 3.80 | 3.80 |
| 100 Hz high-pass, 15 dB C/N | 2.55 | 2.93 | 2.98 |
| 100 Hz high-pass, 9 dB C/N | 1.86 | 1.98 | 2.18 |

The values are mean wideband PESQ. At 9 dB with the high-pass, eSTOI
rose from 0.743 to 0.787 and the error RMS in the quietest fifth of
20 ms speech windows fell by 14%. Twelve additional held-out LibriSpeech
clips under the same condition improved from 1.86 to 2.18 PESQ and from
0.772 to 0.795 eSTOI. The trained receiver had slightly higher long-term
spectrum error at 9 dB on both sets.

The paced bench with a 100 Hz
high-pass and 75 PCM units of added noise refined all 150 speech
blocks, recovered all 750 frames, and produced its first decoded
audio after 1.15 s. It recorded zero cable gaps and TX underruns.

Physical BBFM deviation, frequency response, sustained transfer and
equal-power speech quality are awaiting a DM32 bench measurement.

### Larger transformer comparison

The matched training run compared widths of 128, 256 and 384 and
depths of 3, 8 and 10 layers. It used 2,416 captures, 1,200 latent updates
and 240 waveform updates. The expanded run used 11,274 simulated
captures from 3,813 source windows. It trained for 2,400 latent updates
and used a 360-update waveform schedule. The deployed 256 × 8 checkpoint
contains 5.39 million parameters and was selected at waveform update 240.

The table shows mean wideband PESQ across four matched noisy conditions
and 24 new held-out clips, split evenly between EARS and LibriSpeech.

| Receiver | Parameters | Mean PESQ-WB | Mean eSTOI |
| --- | ---: | ---: | ---: |
| Previous 128 × 3 | 0.56M | 2.529 | 0.8398 |
| Expanded-data 128 × 3 | 0.56M | 2.569 | 0.8423 |
| Expanded-data 256 × 8 | 5.39M | 2.598 | 0.8441 |
| Expanded-data 384 × 10 | 14.98M | 2.593 | 0.8434 |
| Expanded-data 256 × 8 with 600 ms history | 5.40M | 2.602 | 0.8433 |

At 9 dB C/N with the modeled 100 Hz high-pass, the deployed checkpoint
improved PESQ from 2.22 to 2.30 on EARS and from 2.07 to 2.19 on
LibriSpeech. Long-term spectral error fell by 15% and 8%, respectively.
High-frequency error in the quietest fifth of the speech windows
increased by 2% and 6%. A 160-update continuation targeting that specific
error selected its starting checkpoint on the development loss. The
600 ms history variant uses the same 200 ms future lookahead and can be
loaded with `--refiner` for comparison.

On the RTX 4090 software bench with a 100 Hz high-pass and 75 PCM units
of additive noise, the larger default refined all 150 blocks and
decoded 750 of 750 wire frames. It delivered first audio in 1.15 s
with zero cable gaps or TX underruns.

### Whitening and spectral protection

The stereo Audio JSCC model centers and scales each native latent
channel. Applying the same recipe with statistics fitted on the mono
training latents left a covariance condition number of 23.6. BBFM's
full-rank PCA rotation and scaling gave 1.0005 on the same fit data.
At 9 dB C/N with the modeled 100 Hz high-pass, mono channel-wise
scaling scored 2.24 PESQ on EARS and 2.02 on LibriSpeech. PCA scored
2.30 and 2.19. Both variants used the same refiner in the PCA basis,
with the channel-wise estimates and their uncertainties mapped back
into that basis.

The spectral preset maps each set of four systematic coefficients
to consecutive real symbols using an orthonormal cosine transform.
The larger latent coordinates go into the lower-frequency
coefficients, where the modeled FM discriminator yields lower noise
variance. The preset carries all 64 coordinates and the same parity
at 4,800 baud. The transform preserves the energy of each group of
four symbols. Calibration matched the transmitted RMS deviation
over 96 training utterance windows. Held-out modulation RMS differed
by less than 0.05 Hz on the averages below.

| 100 Hz high-pass, matched RF carrier power | EARS PESQ-WB, equal / spectral | LibriSpeech PESQ-WB, equal / spectral |
| --- | ---: | ---: |
| 15 dB C/N | 2.946 / 3.012 | 2.923 / 2.994 |
| 9 dB C/N | 2.300 / 2.348 | 2.186 / 2.321 |
| 15 dB with periodic 40 ms mutes | 2.600 / 2.652 | 2.519 / 2.585 |

Mean measured 99% occupied bandwidth in the simulated RF rose from
about 4.42 to 4.45 kHz. At 9 dB the high-frequency error in quiet
speech windows increased by about 5% on each panel. In the clean
LibriSpeech case, PESQ moved from 3.99 to 3.94. These tradeoffs make
spectral protection an opt-in preset. Its radio response and RF
performance still need a physical DM32 measurement.

### Higher TX drive

At 9 dB C/N, increasing modulation drive improved wideband PESQ with
the same RF carrier power, 4,800-baud rate, 64 KVAE coordinates and
parity. This simulation used a common receiver IF filter, a 100 Hz
high-pass and signed-byte RX PCM. Each mean covers 12 held-out clips
and three matched noise realizations per clip. The peak caps in the
table apply to the reconstructed deviation before FM modulation.

| Spectral protection | EARS PESQ-WB | LibriSpeech PESQ-WB | Mean 99% occupied bandwidth |
| --- | ---: | ---: | ---: |
| Drive 0.62, 1.8 kHz nominal full scale | 2.35 | 2.29 | 4.45 kHz |
| Drive 0.90, 3.0 kHz nominal full scale | 3.02 | 2.99 | 8.00 kHz |
| Drive 0.90, strict ±3.0 kHz peak cap | 3.02 | 2.96 | 7.89 kHz |
| Drive 0.90, strict ±3.6 kHz peak cap | 3.09 | 3.06 | 8.84 kHz |
| `spectral-tight`, drive 0.90, strict ±3.0 kHz peak cap | 3.22 | 3.01 | 7.81 kHz |

Drive 0.90 clipped about 2.9% of the TX cable samples. A soft limiter
gave similar average PESQ at the 3.0 kHz nominal scale. The 30-second
software bench at drive 0.90 recovered 750 of 750 wire frames with
zero cable gaps or TX underruns.

Use `--drive .90` on `encode` or `send` with `--protection spectral`.
Select `--protection spectral` on the receiver as well. `--drive`
controls the host waveform before 8-bit quantization. For live use,
calibrate `--tx-peak` and the resulting RF deviation as described in
the bench setup. The nominal APRS scale comes from a Bell 202 test.
The wider BBFM waveform can have higher reconstructed peaks at the
same sample scale. The ±3.6 kHz result still needs physical DM32 RF
validation.

### Spectral protection at a tighter deviation limit

`spectral-tight` uses the same PCA mapping and analog parity with a
shallower amplitude compander (0.54) and FP32 KVAE encoding. The
receiver uses the matching inverse and noise-aware estimate. A distinct
sync word identifies the profile. At a simulated ±3.0 kHz peak cap,
each of three noise realizations produced mean PESQ above 3 on each
panel. The EARS panel contains two speakers and the LibriSpeech panel
contains seven. Select the profile on both stations.

A second evaluation used one utterance each from 16 new speakers in
[LibriSpeech test-other](https://www.openslr.org/12) and three new noise
realizations. At 9 dB C/N, mean PESQ rose from 2.38 with the 1.8 kHz
baseline to 3.26 with `spectral-tight` at the strict ±3.0 kHz cap.
Mean 99% occupied bandwidth was 4.47 and 7.88 kHz, respectively.
At ±3.6 kHz with `spectral-tight`, PESQ was 3.31 and occupied bandwidth
was 8.83 kHz.

```sh
aetv bbfm encode speech.wav burst.s8 --protection spectral-tight --drive .90
aetv bbfm decode burst.s8 decoded.wav --protection spectral-tight
```

For the cable bench, use `--protection spectral-tight --drive .90` on
`send` and `--protection spectral-tight` on `receive`. Use the measured
TX peak and RX gain from the bench setup above.

The 30-second `spectral-tight` software bench with the patched parser,
100 Hz high-pass and 100 PCM units of receive noise decoded all 750
wire frames and refined all 150 speech blocks. First audio arrived
after 1.15 s, with zero cable gaps or TX underruns. Physical DM32
deviation, occupied bandwidth and RF quality still need measurement.

### Receive speech equalization

Add `--voice-eq` to `decode` or `receive` to reduce excess bass in KVAE
speech. It applies a linear-phase low shelf below 450 Hz after synthesis.
The filter uses 10 ms of speech lookahead and drains its tail at burst
boundaries so the decoded duration stays exact. It works on previously
recorded BBFM PCM with the matching protection preset.

```sh
aetv bbfm decode burst.s8 decoded.wav --protection spectral-tight --voice-eq
```

In the 9 dB C/N simulation with `spectral-tight` and a strict ±3.0 kHz
peak-deviation limit, the shelf improved mean wideband PESQ on the same
captures. Each mean uses three matched noise realizations.

| Speech panel | PESQ-WB, bypass / EQ | eSTOI, bypass / EQ |
| --- | ---: | ---: |
| EARS, 12 clips | 3.222 / 3.393 | 0.865 / 0.861 |
| LibriSpeech, 12 clips | 3.010 / 3.201 | 0.900 / 0.894 |
| LibriSpeech, 16 additional speakers | 3.264 / 3.330 | 0.911 / 0.905 |

At 12 dB C/N, the shelf scored 3.542, 3.355 and 3.505 on those panels.
At 18 dB it scored 3.688, 3.503 and 3.682. Those evaluations used two
matched noise realizations per clip and the same ±3.0 kHz peak cap.

A 1.6× speech input gain improved EARS with the shelf to 3.46 and reduced
PESQ on both LibriSpeech panels. A channel-matched transformer continuation
reduced development spectral loss while lowering held-out PESQ. The
speech EQ can be selected independently of the input gain and checkpoint.

The 30-second software bench sustained all 750 frames with the EQ, zero
cable gaps or TX underruns, and first audio in 1.15 s. The CLI decode of a
recorded burst produced the same sample count with the EQ enabled.

### Discriminator passband

The 4,800-baud mode sends a real, pulse-shaped deviation command to the
radio. The RF modulator integrates that command into continuous phase.
RadioFoundry returns real 8 kHz discriminator audio on the serial link.
The earlier [audio-subcarrier CPM mode](ht-kvae-speech.md#constant-envelope-cpm-experiment)
was designed for the filtered voice path. Its 1,600-baud full-latent
parity variant uses 60 ms of payload airtime per 20 ms source frame.

`--rx-edge-eq` on `decode` or `receive` compares bypass with two bounded
upper-band corrections during acquisition. It chooses by sync and pilot
fit, then runs the selected branch for the rest of the burst. The
reported `passband_corner_hz` identifies the inverse filter template.
A value of zero means bypass. The setting is a template label and
should be interpreted alongside a measured radio transfer response.

```sh
aetv bbfm decode burst.s8 decoded.wav --protection spectral-tight --rx-edge-eq --voice-eq
```

Paired signed-byte replays used 9 dB C/N, a ±3 kHz peak-deviation cap,
12 clips per panel and two noise realizations per clip. Both arms used
`spectral-tight` with the receive speech EQ.

| Modeled discriminator response | EARS PESQ-WB, bypass / edge EQ | LibriSpeech PESQ-WB, bypass / edge EQ |
| --- | ---: | ---: |
| 100 Hz high-pass | 3.37 / 3.37 | 3.20 / 3.20 |
| 100 Hz high-pass and 2.6 kHz low-pass | 3.26 / 3.37 | 3.05 / 3.26 |
| 300 Hz high-pass and 2.2 kHz low-pass | 3.10 / 3.18 | 2.83 / 3.02 |

The restricted-path 30-second software bench recovered all 750 frames
with zero cable gaps or TX underruns and first decoded audio in 1.18 s.
Two Gaussian frequency pulses tested at the same symbol rate, carrier
power and modulation RMS lowered weighted latent error and worsened
held-out PESQ. Exact latent delivery scored 3.78 on EARS and 4.07 on
LibriSpeech with the same speech synthesis and EQ.

The next hardware measurement is the complex transfer response through
the complete sample path at several levels, across roughly 80–3,200 Hz.
Use the calibration route above and record TX deviation with the RF
monitor and the RX sample levels with `capture-pcm`. A strong capture
characterizes passband, group delay, clipping and clock offset. Weaker
captures characterize discriminator noise and fades. Record cable gaps
and TX underruns alongside each capture. Keep the strong and weak
captures so candidate receivers can replay identical PCM.

A channel-aware neural receiver should work before the analog parity
solve. Use the fractional-timing sample neighborhoods, sync/pilot fit,
sample rate estimate and gap flags to estimate each continuous symbol
and its uncertainty. Feed that uncertainty through the DCT and parity
solve to the temporal latent refiner. Use the measured radio responses,
clipping and noise in training, and rank candidates by paired speech
quality, lock, erasures, latency and occupied bandwidth. The DM32 TX RAM
path measured within ±0.5 dB from 50 to 2,900 Hz through the RTL receiver.
The DM32's HR_C7000 receive copy still needs its own BBFM sweep.

### Pilot-conditioned symbol detector

RadioFoundry's DM32 APRS receiver test saw 2,200 Hz come through 6–8 dB
below 1,200 Hz with a nearly flat sender. It also saw 320–400 Hz energy
below the two tones. The published points constrain the relative response
at those frequencies. The simulator uses two responses that reproduce the
two-tone slope, and separately tests an added narrow interferer near
361 Hz. The interferer is an approximation of the reported low-band
energy. [DM32 APRS bench notes](https://github.com/RadioFoundry/RadioFoundry/blob/main/docs/testing/dm32-bringup.md#13-aprs)

`--rx-pilot-eq` enables an experimental detector for `spectral-tight`.
It takes timing-aligned samples and pilot-derived channel features for
each 40 ms wire frame. It uses the estimated intersymbol interference
and pilot error to decide how much correction to apply. The detector
preserves the payload amplitude scale and passes bounded uncertainty
ratios into the analog parity solve. It runs in NumPy on the host.

```sh
aetv bbfm decode burst.s8 decoded.wav --protection spectral-tight \
    --rx-edge-eq --rx-pilot-eq --voice-eq
```

The detector was trained on 960 simulated speech captures with randomized
response, deviation drive, timing, gain and RF noise. On a separate
192-capture symbol development set, the full-strength network reduced
mean squared symbol error from 0.0151 to 0.0073. It also reduced speech
PESQ on the nominal path. The receiver option uses the gated correction
and calibrated variance blend selected in speech tests.

Paired speech replays used `spectral-tight` with edge and speech EQ in
both arms. The 9 dB C/N cases used two noise realizations for each of
12 EARS and 12 LibriSpeech clips, all at the same ±3 kHz peak cap.

| Simulated path | EARS PESQ-WB, bypass / pilot EQ | LibriSpeech PESQ-WB, bypass / pilot EQ |
| --- | ---: | ---: |
| Nominal, 100 Hz high-pass | 3.37 / 3.38 | 3.20 / 3.21 |
| Two-pole low-pass matching the two-tone slope | 2.87 / 3.09 | 2.61 / 2.91 |
| Same low-pass with a 361 Hz interferer | 1.87 / 1.94 | 1.66 / 1.74 |
| Shelf matching the same slope | 2.57 / 2.84 | 2.37 / 2.69 |

The 30-second software bench with the two-pole low-pass recovered all
750 frames with zero cable gaps or TX underruns and first audio in
1.18 s. The HR_C7000 documentation still lists receive-copy calibration
and band edges as open, so these results describe the modeled links.
[RadioFoundry receiver calibration notes](https://github.com/RadioFoundry/RadioFoundry/blob/main/docs/spec/modem-hrc7000.md#104-checked-on-a-radio-and-open)
