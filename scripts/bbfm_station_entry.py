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
        args = parser.parse_args()
        report = {}
        try:
            import adi
            import iio
            import numpy as np
            import onnxruntime as ort
            import sounddevice
            from aetv.bbfm_inference import check_bundle
            from aetv.bbfm_station import Station, StationSettings
            from aetv.ffmpeg import ffmpeg_executable
            from aetv.sdr import rtl_executable

            root = Path(sys.executable).resolve().parent
            if main(["--smoke"]):
                raise RuntimeError("Station window failed to open")
            rtl = subprocess.run([rtl_executable(), "-h"], capture_output=True, timeout=15)
            if b"rtl_sdr" not in (rtl.stdout + rtl.stderr).lower() or "ip" not in iio.backends:
                raise RuntimeError("Bundled radio transports failed to load")
            report.update(pluto=adi.Pluto.__name__, portaudio=sounddevice.get_portaudio_version()[0],
                          providers=ort.get_available_providers())
            subprocess.run([ffmpeg_executable(), "-version"], capture_output=True, check=True, timeout=15)
            station = Station()
            check_bundle(root / "kvae-bbfm-onnx", verify=True)
            for mode, folder in [("kvae", "kvae-bbfm-onnx"), ("rade", "rade-lmr60")]:
                settings = StationSettings(str(root / folder), mode=mode, compute=args.compute)
                report[mode] = station.test(settings)
                if mode == "rade":
                    chunks = station._mode(settings, True).transmit([np.zeros(9600, np.float32)])
                    if not sum(map(len, chunks)):
                        raise RuntimeError("Empty RADE transmission in memory")
        except Exception:
            report["error"] = traceback.format_exc()
        args.verify_package.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit(int("error" in report))
    raise SystemExit(main())
