"""Build the Windows BBFM Station executable from the active build environment."""
import argparse
from importlib.metadata import distributions
from pathlib import Path
import shutil
import subprocess
import sys

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdr", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    native = []
    for backend in ("rtlsdr", "pluto"):
        folder = args.sdr.resolve() / "runtime" / backend
        if not folder.is_dir():
            parser.error(f"Missing {folder}")
        for binary in sorted(folder.iterdir()):
            if binary.is_file():
                native.extend(["--add-binary", f"{binary};aetv/bin/{backend}"])
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed",
        "--name", "BBFM-Station", "--icon", str(ROOT / "aetv/assets/aetv.ico"),
        "--paths", str(ROOT), "--specpath", str(build / "spec"), "--workpath", str(build / "work"),
        "--distpath", str(build / "dist"), "--runtime-hook", str(ROOT / "scripts/pyi_rth_sdr.py"),
        "--collect-binaries", "onnxruntime", "--hidden-import", "matplotlib.pyplot",
        "--hidden-import", "aetv.bbfm_video", "--hidden-import", "aetv.bbfm_video_onnx",
        "--hidden-import", "cv2",
        "--exclude-module", "tkinter", "--exclude-module", "imageio_ffmpeg",
        "--exclude-module", "aetv.bbfm_audio", "--exclude-module", "aetv.bbfm_refine",
        "--add-data", f"{ROOT / 'aetv/bbfm_latents.npz'};aetv",
        "--add-data", f"{ROOT / 'aetv/_radiofoundry/registry.json'};aetv/_radiofoundry",
        "--add-data", f"{ROOT / 'aetv/_radiofoundry/rfoundry-dm32-v26.12b1.json'};aetv/_radiofoundry",
        "--add-data", f"{ROOT / 'aetv/_radiofoundry/rfoundry-dm32-v26.12b1.bin'};aetv/_radiofoundry",
        "--add-data", f"{ROOT / 'aetv/_radiofoundry/LICENSE.txt'};aetv/_radiofoundry",
        "--add-data", f"{ROOT / 'aetv/_radiofoundry/AUTHORS.txt'};aetv/_radiofoundry",
        *native, str(ROOT / "scripts/bbfm_station_entry.py"),
    ], check=True)
    app = build / "dist/BBFM-Station"
    # As in the main Windows build, let Qt use the Windows ICU layer.
    (app / "_internal/icuuc.dll").unlink(missing_ok=True)
    shutil.copyfile(imageio_ffmpeg.get_ffmpeg_exe(), app / "ffmpeg.exe")
    licenses = app / "licenses/python"
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", licenses / "CPython.txt")
    for dist in distributions():
        for file in dist.files or ():
            if file.is_absolute() or ".." in file.parts:
                continue
            if ("licenses" in (part.lower() for part in file.parts)
                    or file.name.lower().startswith(("license", "copying", "thirdpartynotices"))):
                dest = licenses / dist.metadata["Name"] / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dist.locate_file(file), dest)


if __name__ == "__main__":
    main()
