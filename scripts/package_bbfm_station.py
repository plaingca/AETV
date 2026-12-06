"""Assemble the standalone Windows station and Linux operator kit."""
import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(args):
    target = args.output / f"bbfm-station-{args.platform}-x64.zip"
    args.output.mkdir(parents=True, exist_ok=True)
    launchers = sorted((ROOT / "support/bbfm-station").glob("*.cmd" if args.platform == "windows" else "*.sh"))
    if args.platform == "windows":
        if not (args.frozen / "BBFM-Station.exe").is_file():
            raise FileNotFoundError("Missing frozen BBFM-Station.exe")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for path in launchers:
            if args.platform == "windows":
                archive.writestr(path.name, path.read_text(encoding="utf8").replace("\n", "\r\n"))
            else:
                archive.write(path, path.name)
        archive.write(ROOT / "LICENSE", "AETV-LICENSE.txt")
        archive.write(ROOT / "docs/bbfm-station.md", "START-HERE.md")
        if args.platform == "windows":
            for path in sorted(args.frozen.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(args.frozen).as_posix())
            for name in ("NOTICE", "FFMPEG-NOTICE.txt", "SDR-NOTICE.txt"):
                archive.write(ROOT / name, name)
            archive.write(ROOT / "docs/sdr-portable-setup.md", "sdr-portable-setup.md")
            for prefix in ("drivers", "licenses", "sources"):
                for path in sorted((args.rtl / prefix).rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(args.rtl).as_posix())
        else:
            archive.write(args.wheel, args.wheel.name)
    return target


def rade_package(args):
    target = args.output / f"rade-lmr60-{args.platform}-x64.zip"
    native = "station_rade.dll" if args.platform == "windows" else "libstation_rade.so"
    source = args.rade_source
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted((source / "radae").glob("*.py")):
            archive.write(path, f"rade-lmr60/radae/{path.name}")
        for path, name in (
            (source / "LICENSE", "RADE-LICENSE.txt"),
            (source / "250319_bbfm_lmr60/checkpoints/checkpoint_epoch_100.pth", "lmr60.pth"),
            (args.rade_native / native, native),
            (args.rade_native / "opus-COPYING.txt", "opus-COPYING.txt"),
        ):
            archive.write(path, f"rade-lmr60/{name}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("windows", "linux"), required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rtl", type=Path)
    parser.add_argument("--rade-source", type=Path)
    parser.add_argument("--rade-native", type=Path)
    args = parser.parse_args()
    if bool(args.rade_source) != bool(args.rade_native):
        parser.error("--rade-source and --rade-native must be used together")
    if args.platform == "windows" and not all((args.frozen, args.rtl)):
        parser.error("Windows requires --frozen and --rtl")
    if args.platform == "linux" and not args.wheel:
        parser.error("Linux requires --wheel")
    args.output.mkdir(parents=True, exist_ok=True)
    rade = rade_package(args) if args.rade_source else None
    if rade:
        print(rade)
    print(package(args))


if __name__ == "__main__":
    main()
