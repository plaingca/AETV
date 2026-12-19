#!/usr/bin/env python3
"""Benchmark release-model encode/decode latency on the current machine."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from aetv.codec import AETVCodec
from aetv.config import RELEASE_MODES
from aetv.source import write_video_smoke_test


def _measure(call, synchronize, repeats: int) -> list[float]:
    values = []
    for _ in range(repeats):
        synchronize()
        started = time.perf_counter()
        call()
        synchronize()
        values.append(time.perf_counter() - started)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["quadrf-receive"]:
        from aetv.quadrf_receive import add_receive_arguments, receive_command

        receive_parser = argparse.ArgumentParser(
            prog=f"{parser.prog} quadrf-receive", description="Decode a four-channel Q250 capture to MP4."
        )
        add_receive_arguments(receive_parser)
        receive_command(receive_parser.parse_args(sys.argv[2:]))
        return
    parser.epilog = "Use 'quadrf-receive --help' for Q250 receive."
    parser.add_argument("--mode", choices=RELEASE_MODES, default="V8")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 keeps the backend default")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", type=Path, help="also write machine-readable results")
    parser.add_argument("--sdr-smoke", action="store_true", help="check bundled RTL-SDR, Pluto and HackRF transports without opening hardware")
    parser.add_argument("--quadrf-smoke", action="store_true", help="check four-channel Q250 IQ acquisition and demodulation")
    parser.add_argument("--soapy-smoke", action="store_true", help="also load the packaged SoapySDR client without opening a radio")
    parser.add_argument(
        "--video-save-smoke",
        type=Path,
        help="exercise the packaged Save video FFmpeg path and exit",
    )
    av = parser.add_mutually_exclusive_group()
    av.add_argument(
        "--av-smoke-json",
        type=Path,
        help="after benchmarking, run AC16 A/V validation with the same codec and save a separate report",
    )
    av.add_argument("--av-smoke", action="store_true", help="validate AC16 frames through the 20 kHz A/V waveform and simulated signed RF IQ")
    parser.add_argument("--av-output", type=Path, help="save the recovered A/V validation MP4")
    parser.add_argument("--av-source", type=Path, help="optional RGB .npy frames for A/V validation")
    args = parser.parse_args()

    if args.quadrf_smoke:
        from aetv.quadrf_smoke import quadrf_receive_smoke

        result = quadrf_receive_smoke()
        if args.soapy_smoke:
            from aetv.soapy_remote import _runtime

            _runtime()
            result["soapy_remote_loaded"] = True
        text = json.dumps(result, indent=2) + "\n"
        print(text, end="")
        if args.json:
            args.json.write_text(text, encoding="utf-8")
        return

    if args.sdr_smoke:
        from aetv.sdr import sdr_runtime_smoke

        result = sdr_runtime_smoke()
        text = json.dumps(result, indent=2) + "\n"
        print(text, end="")
        if args.json:
            args.json.write_text(text, encoding="utf-8")
        return

    if args.video_save_smoke is not None:
        write_video_smoke_test(args.video_save_smoke)
        print(json.dumps({"video_save_smoke": str(args.video_save_smoke)}))
        return

    if args.threads:
        os.environ["AETV_CPU_THREADS"] = str(args.threads)
    codec = AETVCodec(args.checkpoint, device=args.device, mode=args.mode)
    if args.av_smoke:
        _run_av_smoke(codec, args, args.json)
        return
    rng = np.random.default_rng(20260824)
    frames = rng.integers(
        0,
        256,
        (codec.mode.gop_frames, codec.mode.height, codec.mode.width, 3),
        dtype=np.uint8,
    )
    latents = np.zeros(codec.mode.latents_per_gop, dtype=np.float32)
    weights = np.ones_like(latents)

    for _ in range(args.warmup):
        codec.encode_gop(frames)
        codec.decode_gop(latents, weights)
    encode = _measure(lambda: codec.encode_gop(frames), codec.synchronize, args.repeats)
    decode = _measure(lambda: codec.decode_gop(latents, weights), codec.synchronize, args.repeats)
    cycle = [a + b for a, b in zip(encode, decode)]
    gop_seconds = codec.mode.gop_frames / codec.mode.fps
    result = {
        "mode": codec.mode.name,
        "device": str(codec.device),
        "checkpoint": str(codec.checkpoint_path),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "backend": codec.backend,
        "backend_version": codec.backend_version,
        "backend_threads": codec.cpu_threads,
        "runtime_validation": getattr(codec, "runtime_validation", None),
        "runtime_notice": getattr(codec, "runtime_notice", ""),
        "encode_median_ms": round(statistics.median(encode) * 1000, 2),
        "decode_median_ms": round(statistics.median(decode) * 1000, 2),
        "cycle_median_ms": round(statistics.median(cycle) * 1000, 2),
        "gop_seconds": gop_seconds,
        "encode_realtime_headroom": round(gop_seconds / statistics.median(encode), 2),
        "decode_realtime_headroom": round(gop_seconds / statistics.median(decode), 2),
        "full_duplex_headroom": round(gop_seconds / statistics.median(cycle), 2),
        "repeats": args.repeats,
    }
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.av_smoke_json:
        _run_av_smoke(codec, args, args.av_smoke_json)


def _run_av_smoke(codec, args, report: Path | None) -> None:
    from aetv.ac16_av_smoke import av_smoke

    result = av_smoke(codec, output=args.av_output, source=args.av_source)
    text = json.dumps(result, indent=2) + "\n"
    if args.av_smoke:
        print(text, end="")
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
