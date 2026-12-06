#!/usr/bin/env python3
"""Run paced KVAE speech through two native builds of the DM32 cable firmware."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aetv import bbfm
from aetv.bbfm_cli import (
    PROTECTION_PRESETS, VOICE_RATE, _drive, _speech_file, _write_speech,
    codec_for, decode_stream, encode_stream, protection_for, receiver_for,
)
from aetv.bbfm_serial import Cable, buffered_tx


SHIM = """
#include "fmStreamTest.c"
static dl_parser_t parser;
static uint8_t frame[DL_HDR + DL_REPLY_MAX + 2], reply[sizeof(frame)];
static size_t waiting;
static uint32_t clock_ms;
void bench_init(void) { dl_parser_init(&parser); }
void bench_tick(uint32_t ms, int side) {
    clock_ms = ms;
    uint32_t keys = fm_stream_keys(side ? 4 : 0, 4, 8);
#if BBFM_TIMED_FIRMWARE
    fm_stream_service(ms, true, !!(keys & 8), 0);
#else
    fm_stream_service(ms, true, !!(keys & 8));
#endif
}
void bench_pull(int16_t *pcm, int n) {
    if (consume) consume(pcm, n);
    else memset(pcm, 0, n * sizeof(*pcm));
}
static void save(const uint8_t *p, size_t n) { memcpy(reply, p, n); waiting = n; }
static size_t handle(uint8_t cmd, const uint8_t *p, uint16_t n, uint8_t *out, size_t cap) {
    return cmd == 0x25 ? fm_stream_command(p, n, out, cap, clock_ms) : 0;
}
int bench_feed(const uint8_t *data, int n, uint8_t *out) {
    for (int i = 0; i < n; i++) dl_parser_feed(&parser, data + i, 1, clock_ms, handle, save, frame);
    memcpy(out, reply, waiting);
    int size = waiting;
    waiting = 0;
    return size;
}
"""


def compile_firmware(root, temp):
    source, first, second = (temp / name for name in ("shim.c", "tx.so", "rx.so"))
    source.write_text(SHIM)
    timed = "allowed_auto_hz" in (root / "core/radio/fm_stream.h").read_text()
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-std=gnu99", "-Icore", "-Idrivers", "-Ihal",
                    "-Itests/host", "-Itests/host/watchdog_stub", "-DCONFIG_FM_SAMPLE_STREAM=1",
                    f"-DBBFM_TIMED_FIRMWARE={int(timed)}",
                    "-DtaskENTER_CRITICAL()=((void)0)", "-DtaskEXIT_CRITICAL()=((void)0)",
                    source, "core/debuglink/dl_frame.c", "core/radio/fm_stream.c", "-o", first],
                   cwd=root, check=True)
    shutil.copyfile(first, second)  # Distinct static state for the two radio instances.
    return ct.CDLL(str(first)), ct.CDLL(str(second))


class TimedPort:
    """Stop-and-wait wire model with 8N1 serialization in both directions."""

    def __init__(self, lib, guard, args):
        self.lib, self.guard, self.args = lib, guard, args
        self.raw = (ct.c_uint8 * 1040)()
        self.answer = b""
        self.requests = 0
        self.write_gaps = 0
        self.timings = []
        lib.bench_init()

    def write(self, wire):
        start = time.monotonic()
        time.sleep(len(wire) / 11520)
        with self.guard:
            length = self.lib.bench_feed(wire, len(wire), self.raw)
        if not length:
            raise OSError("emulated cable got no firmware reply")
        self.requests += 1
        extra = self.args.turnaround_ms
        if self.requests % 20 == 0:
            extra += self.args.spike_ms
        time.sleep(length / 11520 + extra / 1000)
        self.answer = bytes(self.raw[:length])
        if len(wire) >= 809 or length >= 811:
            self.timings.append(1000 * (time.monotonic() - start))
        if wire[6] in (5, 13) and self.answer[6] == 0:
            self.write_gaps = int.from_bytes(self.answer[9:11], "little")
        return len(wire)

    def read(self, n):
        result, self.answer = self.answer[:n], self.answer[n:]
        return result


def run(args, tx_lib, rx_lib):
    source = _speech_file(args.input)
    speech = np.resize(source, args.seconds * VOICE_RATE).astype(np.float32)
    encoder, decoder = codec_for(args), codec_for(args, receive=True)
    for codec in (encoder, decoder):
        codec.encode_block(codec.zero_pcm, codec.zero_pcm, codec.zero_pcm)
        codec.push(codec.zero_latent)
        codec.finish()
    protection = protection_for(args)
    receiver, lock = receiver_for(args, protection), threading.Lock()
    tx_port, rx_port = (TimedPort(lib, lock, args) for lib in (tx_lib, rx_lib))
    side, rx_ready, stop = (threading.Event() for _ in range(3))
    here = time.monotonic

    def clock():
        tick = offset = 0
        source_time = here()
        # The modem publishes one 256-sample half of the RX RAM at a time.
        audio = (ct.c_int16 * 256)()
        samples = np.ctypeslib.as_array(audio)
        sections = [signal.butter(order, hz, kind, fs=bbfm.RATE, output="sos")
                    for hz, kind, order in ((args.highpass_hz, "highpass", 1),
                                            (args.lowpass_hz, "lowpass", args.lowpass_order)) if hz]
        sos = np.concatenate(sections) if sections else None
        filter_state = np.zeros((len(sections), 2))
        rng = np.random.default_rng(26)
        while not stop.wait(max(0, source_time + .004 * tick - here())):
            with lock:
                tx_lib.bench_tick(4 * tick, side.is_set())
                rx_lib.bench_tick(4 * tick, 0)
                tx_lib.bench_pull(ct.byref(audio, offset * ct.sizeof(ct.c_int16)), 32)
                offset += 32
                if offset == len(audio):
                    # Match the DM32 prompt FIFO's board-specific APRS scaling.
                    pcm = samples.astype(float) * (2750 / 32768)
                    if sos is not None:
                        pcm, filter_state = signal.sosfilt(sos, pcm, zi=filter_state)
                    if args.noise_rms:
                        pcm += rng.normal(0., args.noise_rms, len(pcm))
                    samples[:] = np.trunc(pcm)
                    rx_lib.fm_stream_capture(audio, len(audio))
                    offset = 0
            tick += 1

    origin, arrival = [], []

    def capture():
        origin.append(here())
        step = VOICE_RATE // 10
        for i in range(0, len(speech), step):
            time.sleep(max(0, origin[0] + (i + step) / VOICE_RATE - here()))
            yield speech[i:i + step]

    def receive():
        cable = Cable(rx_port)
        with cable.session(gain=args.rx_gain):
            rx_ready.set()

            def decoded():
                for pcm in decode_stream(decoder, cable.receive(args.seconds + 4), receiver, voice_eq=args.voice_eq):
                    if len(pcm) >= VOICE_RATE // 10:
                        arrival.append(here())
                    yield pcm

            return _write_speech(args.output, decoded())

    radio = threading.Thread(target=clock)
    radio.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(receive)
            if not rx_ready.wait(2):
                if result.done():
                    result.result()
                raise TimeoutError("emulated RX did not open")
            cable = Cable(tx_port)
            if not cable.scaled_supported():
                raise OSError("apply the BBFM firmware patch")
            cable.tx_ram_supported()
            wire = encode_stream(encoder, capture(), args.drive, protection=protection)
            with buffered_tx(wire) as ready, cable.session(tx_peak=args.tx_peak, armed=side.set):
                sent = cable.send(ready)
                tx_elapsed = here() - origin[0]
            side.clear()
            count = result.result()
    finally:
        stop.set()
        radio.join()

    report = {
        **asdict(receiver.stats), "tx_underruns": tx_port.write_gaps, "input_s": args.seconds,
        "protection": args.protection, "drive": args.drive, "tx_peak": args.tx_peak, "rx_gain": args.rx_gain,
        "voice_eq": args.voice_eq,
        "highpass_hz": args.highpass_hz, "selected_corner_hz": receiver.audio_corner_hz,
        "lowpass_hz": args.lowpass_hz, "rx_edge_eq": args.rx_edge_eq,
        "lowpass_order": args.lowpass_order, "rx_pilot_eq": args.rx_pilot_eq,
        "selected_passband_hz": getattr(receiver, "passband_corner_hz", None),
        "noise_rms_pcm": args.noise_rms, "refined_blocks": decoder.refined_blocks,
        "decoded_s": count / VOICE_RATE, "tx_sample_count": sent, "tx_elapsed_s": tx_elapsed,
        "first_decoded_s": arrival[0] - origin[0] if arrival else None,
        "mean_s_between_decoded_blocks": float(np.mean(np.diff(arrival))) if len(arrival) > 1 else None,
        "turnaround_ms": args.turnaround_ms, "spike_ms_every_20_replies": args.spike_ms,
        "tx_block_ms_p50_p99": np.percentile(tx_port.timings, [50, 99]).tolist(),
        "rx_block_ms_p50_p99": np.percentile(rx_port.timings, [50, 99]).tolist(),
    }
    print(json.dumps(report, indent=2))
    return not (count == len(speech) and report["frames"] == args.seconds * 25
                and not report["cable_gaps"] and not report["tx_underruns"] and report["ends"] == 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("firmware", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vae", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--transform", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--protection", choices=PROTECTION_PRESETS, default="equal")
    parser.add_argument("--drive", type=_drive, default=.62)
    parser.add_argument("--voice-eq", action="store_true")
    parser.add_argument("--rx-edge-eq", action="store_true")
    parser.add_argument("--rx-pilot-eq", action="store_true")
    parser.add_argument("--tx-peak", type=int, default=20000)
    parser.add_argument("--rx-gain", type=int, default=12)
    refiners = parser.add_mutually_exclusive_group()
    refiners.add_argument("--refiner", type=Path)
    refiners.add_argument("--no-refiner", action="store_true")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--turnaround-ms", type=float, default=20.)
    parser.add_argument("--spike-ms", type=float, default=30.)
    parser.add_argument("--highpass-hz", type=float, default=0., help="Model a first-order audio high-pass")
    parser.add_argument("--lowpass-hz", type=float, default=0., help="Model an audio low-pass")
    parser.add_argument("--lowpass-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--noise-rms", type=float, default=0., help="Add receive noise in signed PCM units")
    args = parser.parse_args()
    if args.seconds < 1 or min(args.turnaround_ms, args.spike_ms) < 0:
        parser.error("use positive duration and nonnegative wire delays")
    if not 0 <= args.highpass_hz < bbfm.RATE / 2:
        parser.error("high-pass cutoff must be between 0 and 4000 Hz")
    if not 0 <= args.lowpass_hz < bbfm.RATE / 2:
        parser.error("low-pass cutoff must be between 0 and 4000 Hz")
    if not 0 <= args.noise_rms <= 1024:
        parser.error("noise RMS must be between 0 and 1024 PCM units")
    with TemporaryDirectory() as path:
        sys.exit(run(args, *compile_firmware(args.firmware.resolve(), Path(path))))
