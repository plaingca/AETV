"""Entry point for the frozen station, including its off-air package check."""
import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    import sys
    from pathlib import Path
    from aetv.bbfm_station_gui import main

    if sys.argv[1:2] == ["--verify-package"]:
        import argparse
        import json
        import subprocess
        import traceback

        parser = argparse.ArgumentParser()
        parser.add_argument("--verify-package", type=Path, required=True)
        parser.add_argument("--compute", choices=["cpu", "directml"], default="cpu")
        parser.add_argument("--probe-port", help="Also check a connected DM32 without writing firmware")
        args = parser.parse_args()
        report = {}
        try:
            import adi
            import cv2
            import iio
            import numpy as np
            import onnxruntime as ort
            import sounddevice
            from aetv.bbfm_inference import check_bundle
            from aetv.bbfm_serial import BLOCK as DM32_BLOCK
            from aetv.bbfm_station import Station, StationSettings
            from aetv.bbfm_video import VideoReceiver, VideoTransmitter
            from aetv.bbfm_video_onnx import OnnxH3VideoCodec
            from aetv.ffmpeg import ffmpeg_executable
            from aetv.sdr import rtl_executable

            from aetv.bbfm_firmware import check_radio, verified_image
            from aetv.bbfm_models import ensure_model
            report["h3video_ready"] = all((
                hasattr(cv2, "VideoCapture"),
                callable(VideoReceiver),
                callable(VideoTransmitter),
                callable(OnnxH3VideoCodec),
            ))
            report["dm32_image_bytes"] = len(verified_image())
            if args.probe_port:
                radio = check_radio(args.probe_port)
                report["dm32"] = {"identity": radio.description, "patched": radio.patched}
            if main(["--smoke"]):
                raise RuntimeError("Station window failed to open")
            rtl = subprocess.run([rtl_executable(), "-h"], capture_output=True, timeout=15)
            if b"rtl_sdr" not in (rtl.stdout + rtl.stderr).lower() or "ip" not in iio.backends:
                raise RuntimeError("Bundled radio transports failed to load")
            report.update(pluto=adi.Pluto.__name__, portaudio=sounddevice.get_portaudio_version()[0],
                          providers=ort.get_available_providers())
            subprocess.run([ffmpeg_executable(), "-version"], capture_output=True, check=True, timeout=15)
            station = Station()
            for mode in ("kvae", "rade"):
                folder = ensure_model(mode)
                if mode == "kvae":
                    check_bundle(folder, verify=True)
                settings = StationSettings(str(folder), mode=mode, compute=args.compute, rx_source="dm32")
                report[mode] = station.test(settings)
                if mode == "rade":
                    pcm = b"".join(station._mode(settings, True).transmit([np.zeros(9600, np.float32)]))
                    if not pcm:
                        raise RuntimeError("Empty RADE transmission in memory")
                    pcm += bytes(DM32_BLOCK)
                    blocks = (pcm[start:start + DM32_BLOCK] for start in range(0, len(pcm), DM32_BLOCK))
                    received = sum(audio.size for audio in station.listen(
                        settings, lambda: False, lambda _: None, lambda _: None, pcm=blocks
                    ))
                    if received < 9600:
                        raise RuntimeError("Packaged RADE DM32 PCM loopback returned incomplete audio")
                    report["rade_dm32_loopback_samples"] = received
        except Exception:
            report["error"] = traceback.format_exc()
        args.verify_package.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit(int("error" in report))
    raise SystemExit(main())
