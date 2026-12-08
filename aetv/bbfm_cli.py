"""AETV BBFM over the RadioFoundry FM sample cable."""

import argparse
from contextlib import ExitStack
from itertools import chain
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np
from scipy import signal

from . import bbfm
from .audio_io import read_wav, resample_audio
from .bbfm_serial import BLOCK, TIMED_TX_MAX_MS, Cable, buffered_tx

VOICE_RATE = 48000
PROTECTION_PRESETS = {
    "equal": bbfm.EQUAL_PROTECTION,
    "spectral": bbfm.SPECTRAL_PROTECTION,
    "spectral-tight": bbfm.SPECTRAL_TIGHT_PROTECTION,
}


def _seconds(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("use a finite positive duration")
    return value


def _drive(text):
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("waveform drive must be greater than 0 and at most 1")
    return value


def _waveform_drive(parser):
    parser.add_argument("--drive", type=_drive, default=.62,
                        help="Waveform gain before 8-bit PCM clipping (default: %(default)s)")


def _device(parser):
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vae", default="kandinskylab/KVAE-Audio")
    parser.add_argument("--transform", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"),
                        help="KVAE arithmetic precision (default FP32 on receive)")
    parser.add_argument("--protection", choices=PROTECTION_PRESETS, default="equal",
                        help="Systematic symbol mapping. Select the same preset at both ends.")


def _port(parser):
    parser.add_argument("--port", required=True)


def _rx_audio(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--rx-flat", action="store_true", help="Bypass radio-path correction and latent refinement")
    options.add_argument("--no-refiner", action="store_true", help="Bypass the trained temporal refiner")
    options.add_argument("--refiner", type=Path, help="Override the receiver refiner checkpoint")
    parser.add_argument("--rx-edge-eq", action="store_true", help="Estimate an upper-edge correction from burst pilots")
    parser.add_argument("--rx-pilot-eq", action="store_true", help="Apply the experimental spectral-tight symbol detector")
    parser.add_argument("--voice-eq", action="store_true", help="Reduce excess bass in decoded speech")


def _tx(parser):
    _port(parser)
    parser.add_argument("--tx-peak", type=int, required=True, help="Calibrated peak before DM32 board scaling")
    parser.add_argument("--wait", type=_seconds, default=30, help="Seconds to wait for SK1")
    parser.add_argument("--auto-key-hz", type=int,
                        help="Key over the cable on this exact simplex frequency at lowest power")
    parser.add_argument("--allow-rf", action="store_true", required=True)


def add_parser(sub):
    parser = sub.add_parser("bbfm", help="4,800-baud full-latent speech for RadioFoundry flat FM audio")
    modes = parser.add_subparsers(dest="bbfm_mode", required=True)
    for name in ("probe", "cable-test"):
        command = modes.add_parser(name)
        _port(command)
        command.add_argument("--seconds", type=_seconds, default=8)
    for name in ("encode", "decode"):
        command = modes.add_parser(name)
        command.add_argument("input", type=Path)
        command.add_argument("output", type=Path)
        _device(command)
        if name == "decode":
            _rx_audio(command)
        else:
            _waveform_drive(command)
    command = modes.add_parser("send")
    choice = command.add_mutually_exclusive_group(required=True)
    choice.add_argument("--input", type=Path, help="Speech WAV")
    choice.add_argument("--mic", action="store_true")
    command.add_argument("--audio-device")
    command.add_argument("--seconds", type=_seconds, default=30, help="Microphone duration")
    _waveform_drive(command)
    _device(command)
    _tx(command)
    command = modes.add_parser("play-pcm", help="Play an 8 kHz signed-byte calibration capture")
    command.add_argument("input", type=Path)
    _tx(command)
    for name in ("receive", "capture-pcm"):
        command = modes.add_parser(name)
        _port(command)
        command.add_argument("--seconds", type=_seconds, default=30)
        command.add_argument("--gain", type=int, default=1)
        command.add_argument("--out", type=Path, required=True)
        if name == "receive":
            command.add_argument("--play", action="store_true")
            command.add_argument("--audio-device")
            _device(command)
            _rx_audio(command)
    _add_video_parser(modes)
    parser.set_defaults(func=run)


def _add_video_device(parser):
    parser.add_argument("--checkpoint", type=Path, help="H3 BBFM adapter checkpoint (.pt)")
    parser.add_argument("--vae-dir", type=Path, help="MiniMax H3-VisualVAE directory")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))


def _add_video_rx(parser):
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--rx-flat", action="store_true", help="Use flat BBFM receiver without passband EQ")
    mode_group.add_argument("--rx-edge-eq", action="store_true", help="Estimate upper-edge correction (default)")
    parser.add_argument("--rx-pilot-mmse", action="store_true", help="Enable pilot-based MMSE EQ for legacy DM32 RX")


def _add_video_parser(modes):
    video = modes.add_parser("video", help="4,800-baud H3-VisualVAE 192x108 @ 4 fps video over FM PCM")
    sub = video.add_subparsers(dest="bbfm_video_mode", required=True)

    enc = sub.add_parser("encode", help="Encode a video file to an 8 kHz signed-byte BBFM stream")
    enc.add_argument("input", type=Path)
    enc.add_argument("output", type=Path)
    enc.add_argument("--drive", type=_drive, default=0.90)
    enc.add_argument("--max-seconds", type=_seconds)
    _add_video_device(enc)

    dec = sub.add_parser("decode", help="Decode an 8 kHz signed-byte BBFM video stream to MP4")
    dec.add_argument("input", type=Path)
    dec.add_argument("output", type=Path)
    _add_video_device(dec)
    _add_video_rx(dec)

    snd = sub.add_parser("send", help="Transmit H3 BBFM video via DM32 cable or PlutoSDR")
    src = snd.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Video file")
    src.add_argument("--camera", nargs="?", const=0, type=int, help="OpenCV camera index (default: 0)")
    snd.add_argument("--seconds", type=_seconds, default=30, help="Capture or max stream duration")
    snd.add_argument("--drive", type=_drive, default=0.90)
    snd.add_argument("--tx-source", choices=("dm32", "pluto"), default="dm32")
    snd.add_argument("--port", help="DM32 serial port")
    snd.add_argument("--tx-peak", type=int, default=25000)
    snd.add_argument("--wait", type=_seconds, default=30)
    snd.add_argument("--auto-key-hz", type=int, help="Exact simplex frequency in Hz for DM32 auto-keying")
    snd.add_argument("--frequency-hz", type=int, default=0, help="Transmit frequency in Hz (Pluto/DM32)")
    snd.add_argument("--pluto-uri", default="ip:192.168.2.1")
    snd.add_argument("--pluto-tx-gain", type=float, default=-65.0)
    snd.add_argument("--pluto-tx-correction", type=int, default=0)
    snd.add_argument("--allow-rf", action="store_true", required=True)
    _add_video_device(snd)

    rcv = sub.add_parser("receive", help="Receive H3 BBFM video via DM32, RTL-SDR, or PlutoSDR")
    rcv.add_argument("--out", type=Path, required=True)
    rcv.add_argument("--seconds", type=_seconds, default=30)
    rcv.add_argument("--save-pcm", type=Path, help="Optional raw 8 kHz signed-byte capture output")
    rcv.add_argument("--rx-source", choices=("dm32", "rtl", "pluto"), default="dm32")
    rcv.add_argument("--port", help="DM32 serial port")
    rcv.add_argument("--gain", type=int, default=1)
    rcv.add_argument("--frequency-hz", type=int, default=0)
    rcv.add_argument("--rtl-serial", default="0")
    rcv.add_argument("--rtl-gain", type=float, default=20.0)
    rcv.add_argument("--rtl-ppm", type=float, default=0.0)
    rcv.add_argument("--pluto-uri", default="ip:192.168.2.1")
    rcv.add_argument("--pluto-rx-gain", type=float, default=40.0)
    _add_video_device(rcv)
    _add_video_rx(rcv)


def codec_for(args, *, receive=False):
    from .bbfm_audio import KVAEStream

    use_fp32 = receive or getattr(args, "protection", "equal") == "spectral-tight"
    precision = getattr(args, "precision", None) or ("fp32" if use_fp32 else None)
    refiner = getattr(args, "refiner", None) if receive else None
    if (receive and refiner is None and args.transform is None
            and not getattr(args, "no_refiner", False) and not getattr(args, "rx_flat", False)):
        from .bbfm_refine import DEFAULT_CHECKPOINT

        refiner = DEFAULT_CHECKPOINT
    return KVAEStream(args.device, args.vae, args.transform, precision=precision, refiner=refiner)


def protection_for(args):
    preset = getattr(args, "protection", "equal")
    if preset != "equal" and args.transform is not None:
        raise ValueError("Spectral protection expects the bundled power-ordered PCA transform")
    return PROTECTION_PRESETS[preset]


def receiver_for(args, protection):
    flat = getattr(args, "rx_flat", False)
    pilot_equalizer = None
    if getattr(args, "rx_pilot_eq", False):
        if flat or protection is not bbfm.SPECTRAL_TIGHT_PROTECTION:
            raise ValueError("--rx-pilot-eq requires adaptive reception and --protection spectral-tight")
        from .bbfm_pilot_eq import PilotEqualizer

        pilot_equalizer = PilotEqualizer()
    if getattr(args, "rx_edge_eq", False):
        if flat:
            raise ValueError("--rx-edge-eq requires adaptive reception")
        return bbfm.PassbandReceiver(protection=protection, pilot_equalizer=pilot_equalizer)
    if flat:
        return bbfm.Receiver(protection=protection)
    return bbfm.AdaptiveReceiver(protection=protection, pilot_equalizer=pilot_equalizer)


def _report_rx(receiver):
    details = [f"audio_corner_hz={receiver.audio_corner_hz}"]
    if isinstance(receiver, bbfm.PassbandReceiver):
        details.append(f"passband_corner_hz={receiver.passband_corner_hz}")
    print(receiver.stats, *details)


def _speech_file(path):
    rate, pcm = read_wav(path)
    pcm = resample_audio(pcm, rate, VOICE_RATE)
    if not pcm.size or not np.isfinite(pcm).all():
        raise ValueError("input WAV must contain finite audio")
    return pcm


def _mic_chunks(seconds, device):
    import sounddevice as sd

    maximum = round(seconds * VOICE_RATE)
    streamed = 0
    with sd.InputStream(device=device, samplerate=VOICE_RATE, channels=1, dtype="float32") as stream:
        while streamed < maximum:
            chunk, overflow = stream.read(min(4800, maximum - streamed))
            if overflow:
                raise OSError("microphone overran while streaming")
            streamed += len(chunk)
            yield chunk[:, 0]


def encode_stream(codec, chunks, drive=.62, *, protection=bbfm.EQUAL_PROTECTION):
    from .bbfm_stream import pcm_blocks

    tx = bbfm.Transmitter(drive, protection=protection)
    yield bytes(BLOCK)
    for coords in codec.encode(pcm_blocks(chunks)):
        yield tx.block(coords)
    yield tx.finish() + bytes(BLOCK)
    print(f"BBFM TX samples={tx.samples} clipped={tx.clipped}", file=sys.stderr)


def _decoded_speech(codec, chunks, receiver):
    for chunk in chunks:
        if chunk is None:
            receiver.gap()
            pcm = codec.finish()
            if pcm is not None:
                yield pcm
            yield None
            continue
        ends = receiver.stats.ends
        for block in receiver.push_blocks(chunk):
            pcm = codec.push(block.coordinates, block.noise)
            if pcm is not None:
                yield pcm
        if receiver.stats.ends != ends:
            pcm = codec.finish()
            if pcm is not None:
                yield pcm
            yield None
    pcm = codec.finish()
    if pcm is not None:
        yield pcm


def _voice_shelf(chunks, on_burst_end=None):
    delay = VOICE_RATE // 100
    # Linear phase gives the low shelf a fixed 10 ms delay. Drop the initial
    # filter delay and drain the corresponding tail at each burst boundary.
    taps = signal.firwin2(2 * delay + 1, [0, 165, 450, VOICE_RATE / 2],
                          [.25, .25, 1., 1.], fs=VOICE_RATE).astype(np.float32)
    denominator = np.ones(1, np.float32)
    state = np.zeros(2 * delay, dtype=np.float32)
    skip = delay
    for pcm in chain(chunks, (None,)):
        if pcm is None:
            if skip < delay:
                tail, _ = signal.lfilter(taps, denominator, np.zeros(delay, np.float32), zi=state)
                yield tail[skip:]
                if on_burst_end is not None:
                    on_burst_end()
            state.fill(0)
            skip = delay
            continue
        filtered, state = signal.lfilter(taps, denominator, pcm, zi=state)
        drop = min(len(filtered), skip)
        skip -= drop
        if drop < len(filtered):
            yield filtered[drop:]


def decode_stream(codec, chunks, receiver, *, voice_eq=False, on_burst_end=None):
    speech = _decoded_speech(codec, chunks, receiver)
    return _voice_shelf(speech, on_burst_end) if voice_eq else (pcm for pcm in speech if pcm is not None)


def _write_speech(path, stream, play=None):
    count = 0
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, VOICE_RATE, 0, "NONE", "no compression"))
        for chunk in stream:
            samples = np.rint(np.clip(chunk, -1, 1) * 32767).astype("<i2")
            wav.writeframesraw(samples.tobytes())
            count += len(samples)
            if play is not None:
                play.write(chunk)
    return count


def file_chunks(path):
    with path.open("rb") as f:
        while chunk := f.read(BLOCK):
            yield chunk


def _attached(args):
    import serial

    return serial.Serial(args.port, 115200, timeout=.65, write_timeout=.65)


def _arm():
    print("Hold the radio's SK1 side key until the stream finishes.", file=sys.stderr, flush=True)


def _video_codec_for(args):
    from .bbfm_video import load_video_codec

    return load_video_codec(
        checkpoint=getattr(args, "checkpoint", None),
        vae_dir=getattr(args, "vae_dir", None),
        device=getattr(args, "device", "auto"),
    )


def _video_receiver_for(args):
    from .bbfm_video import VideoReceiver

    rx_mode = "flat" if getattr(args, "rx_flat", False) else "edge"
    return VideoReceiver(mode=rx_mode, pilot_mmse=getattr(args, "rx_pilot_mmse", False))


def _run_video(args):
    import time
    from .bbfm_video import (
        decode_video_stream,
        encode_video_stream,
        iter_camera_gops,
        iter_video_file_gops,
        write_video_file,
    )

    sub = args.bbfm_video_mode
    if sub == "encode":
        codec = _video_codec_for(args)
        gops = iter_video_file_gops(args.input, max_seconds=args.max_seconds)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with args.output.open("wb") as f:
            for chunk in encode_video_stream(codec, gops, drive=args.drive):
                f.write(chunk)
                total += len(chunk)
        print(f"Encoded BBFM H3 video stream -> {args.output} ({total} samples @ {bbfm.RATE} Hz)")
        return 0

    if sub == "decode":
        codec = _video_codec_for(args)
        receiver = _video_receiver_for(args)
        frames = write_video_file(
            args.output,
            decode_video_stream(codec, file_chunks(args.input), receiver),
        )
        print(f"Decoded {frames} frames -> {args.output} ({receiver.stats})")
        return 0

    if sub == "send":
        freq_hz = args.auto_key_hz or args.frequency_hz
        codec = _video_codec_for(args)
        if args.camera is not None:
            gops = iter_camera_gops(args.camera, max_seconds=args.seconds)
        else:
            gops = iter_video_file_gops(args.input, max_seconds=args.seconds)
        wire = encode_video_stream(codec, gops, drive=args.drive)

        if args.tx_source == "pluto":
            if not freq_hz:
                raise ValueError("Pluto transmit requires --frequency-hz")
            from .bbfm_station import StationSettings, _pluto_tx

            settings = StationSettings(
                model_dir="",
                tx_source="pluto",
                frequency_hz=freq_hz,
                pluto_uri=args.pluto_uri,
                pluto_tx_gain=args.pluto_tx_gain,
                pluto_tx_correction=args.pluto_tx_correction,
            )
            with buffered_tx(wire) as q:
                sent = _pluto_tx(q, settings, lambda: False, lambda msg: print(msg, file=sys.stderr))
            print(f"Sent {sent} BBFM H3 video samples via PlutoSDR")
            return 0

        if not args.port:
            raise ValueError("DM32 transmit requires --port")
        with _attached(args) as port:
            cable = Cable(port)
            if not cable.tx_ram_supported():
                raise OSError("Install the RadioFoundry BBFM TX RAM firmware before transmitting.")
            if freq_hz:
                cable.tune(freq_hz, transmit=True)
            automatic = args.auto_key_hz is not None
            duration_ms = min(TIMED_TX_MAX_MS, math.ceil(1000 * args.seconds) + 2000) if automatic else None
            with ExitStack() as stack:
                if automatic:
                    wire = stack.enter_context(buffered_tx(wire))
                stack.enter_context(
                    cable.session(
                        tx_peak=args.tx_peak,
                        wait=args.wait,
                        armed=None if automatic else _arm,
                        auto_hz=args.auto_key_hz,
                        duration_ms=duration_ms,
                    )
                )
                if not automatic:
                    wire = stack.enter_context(buffered_tx(wire, prime=False))
                sent = cable.send(wire)
        print(f"Sent {sent} BBFM H3 video samples via DM32")
        return 0

    if sub == "receive":
        from .bbfm_station import StationSettings, _dm32_pcm, _pluto_pcm, _rtl_pcm

        codec = _video_codec_for(args)
        receiver = _video_receiver_for(args)
        deadline = time.monotonic() + float(args.seconds)
        stopped = lambda: time.monotonic() >= deadline
        notify = lambda msg: print(msg, file=sys.stderr)

        if args.rx_source == "dm32":
            if not args.port:
                raise ValueError("DM32 receive requires --port")
            settings = StationSettings(
                model_dir="",
                rx_source="dm32",
                port=args.port,
                frequency_hz=args.frequency_hz,
                radio_gain=args.gain,
            )
            raw_chunks = _dm32_pcm(settings, stopped, notify)
        elif args.rx_source == "rtl":
            if args.frequency_hz < 24_000_000:
                raise ValueError("RTL-SDR receive requires --frequency-hz >= 24000000")
            settings = StationSettings(
                model_dir="",
                rx_source="rtl",
                frequency_hz=args.frequency_hz,
                rtl_serial=args.rtl_serial,
                rtl_gain=args.rtl_gain,
                rtl_ppm=args.rtl_ppm,
            )
            raw_chunks = _rtl_pcm(settings, stopped, notify)
        else:
            if not args.frequency_hz:
                raise ValueError("Pluto receive requires --frequency-hz")
            settings = StationSettings(
                model_dir="",
                rx_source="pluto",
                frequency_hz=args.frequency_hz,
                pluto_uri=args.pluto_uri,
                pluto_rx_gain=args.pluto_rx_gain,
            )
            raw_chunks = _pluto_pcm(settings, stopped, notify, None)

        def tee_pcm():
            if args.save_pcm:
                args.save_pcm.parent.mkdir(parents=True, exist_ok=True)
                with args.save_pcm.open("wb") as f:
                    for chunk in raw_chunks:
                        if chunk is not None:
                            f.write(chunk)
                        yield chunk
            else:
                yield from raw_chunks

        decoded_gops = list(decode_video_stream(codec, tee_pcm(), receiver))
        if not decoded_gops:
            print(f"BBFM video receive ended with 0 decoded GOPs ({receiver.stats})", file=sys.stderr)
            return 1
        frames = write_video_file(args.out, decoded_gops)
        print(f"Received {frames} frames -> {args.out} ({receiver.stats})")
        return 0

    raise ValueError(f"Unknown BBFM video mode: {sub}")


def run(args):
    mode = args.bbfm_mode
    try:
        if mode == "video":
            return _run_video(args)
        protection = protection_for(args)
        if mode == "encode":
            codec = codec_for(args)
            with args.output.open("wb") as f:
                for chunk in encode_stream(codec, [_speech_file(args.input)], args.drive, protection=protection):
                    f.write(chunk)
            return 0
        if mode == "decode":
            receiver = receiver_for(args, protection)
            codec = codec_for(args, receive=True)
            count = _write_speech(args.output, decode_stream(codec, file_chunks(args.input), receiver,
                                                             voice_eq=args.voice_eq))
            _report_rx(receiver)
            return 0 if count else 1
        with _attached(args) as port:
            cable = Cable(port)
            if mode == "probe":
                print(json.dumps({"sample_rate": bbfm.RATE, "baud": bbfm.BAUD,
                                  "scaled_tx": cable.scaled_supported(), "tx_ram": cable.tx_ram_supported(),
                                  "status": cable.status()}))
                return 0
            if mode == "cable-test":
                timing = cable.timing_test(args.seconds)
                print(json.dumps(timing, indent=2))
                return 0 if min(x["samples_per_s"] for x in timing.values()) >= bbfm.RATE else 1
            if mode == "capture-pcm":
                with cable.session(gain=args.gain), args.out.open("wb") as f:
                    for chunk in cable.receive(args.seconds):
                        if chunk is None:
                            raise OSError("sample gap while capturing calibration audio")
                        f.write(chunk)
                return 0
            if mode in ("send", "play-pcm"):
                if not cable.scaled_supported():
                    raise OSError("scaled BBFM TX requires the RadioFoundry BBFM level patch")
                cable.tx_ram_supported()
                duration_ms = None
                if mode == "send":
                    codec = codec_for(args)
                    codec.encode_block(codec.zero_pcm, codec.zero_pcm, codec.zero_pcm)
                    if args.mic:
                        source = _mic_chunks(args.seconds, args.audio_device)
                        speech_seconds = args.seconds
                    else:
                        pcm = _speech_file(args.input)
                        source = [pcm]
                        speech_seconds = len(pcm) / VOICE_RATE
                    wire = encode_stream(codec, source, args.drive, protection=protection)
                    if args.auto_key_hz is not None:
                        duration_ms = math.ceil(1000 * speech_seconds) + 1500
                        if not args.mic and duration_ms <= TIMED_TX_MAX_MS:
                            wire = tuple(wire)
                else:
                    wire = file_chunks(args.input)
                    if args.auto_key_hz is not None:
                        duration_ms = math.ceil(1000 * args.input.stat().st_size / bbfm.RATE) + 1000
                if duration_ms is not None and duration_ms > TIMED_TX_MAX_MS:
                    raise ValueError(f"timed BBFM burst exceeds the radio's {TIMED_TX_MAX_MS // 1000}-second deadline")
                live = mode == "send" and args.mic
                automatic = args.auto_key_hz is not None
                with ExitStack() as stream:
                    if live and automatic:
                        wire = stream.enter_context(buffered_tx(wire))
                    stream.enter_context(cable.session(tx_peak=args.tx_peak, wait=args.wait,
                                                       armed=None if automatic else _arm,
                                                       auto_hz=args.auto_key_hz, duration_ms=duration_ms))
                    if live and not automatic:
                        wire = stream.enter_context(buffered_tx(wire, prime=False))
                    sent = cable.send(wire)
                print(f"Sent {sent} signed PCM samples at {bbfm.RATE} Hz")
                return 0
            receiver = receiver_for(args, protection)
            codec = codec_for(args, receive=True)
            if args.play:
                from .audio_io import AudioPlaybackStream

                player = AudioPlaybackStream(VOICE_RATE, args.audio_device, startup_buffer_s=.10)
            else:
                player = None
            try:
                with cable.session(gain=args.gain):
                    stream = decode_stream(codec, cable.receive(args.seconds), receiver, voice_eq=args.voice_eq)
                    count = _write_speech(args.out, stream, player)
            finally:
                if player is not None:
                    player.close()
            _report_rx(receiver)
            return 0 if count else 1
    except (OSError, ValueError) as exc:
        print(f"BBFM: {exc}", file=sys.stderr)
        return 1
