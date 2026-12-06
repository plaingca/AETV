"""Assemble the station's wheel/launchers and optional RADE operator bundles."""
import argparse
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def package(args):
    target = args.output / f"bbfm-station-{args.platform}-x64.zip"
    args.output.mkdir(parents=True, exist_ok=True)
    launchers = sorted((ROOT / "support/bbfm-station").glob("*.cmd" if args.platform == "windows" else "*.sh"))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in [*launchers, args.wheel]:
            archive.write(path, path.name)
        archive.write(ROOT / "LICENSE", "AETV-LICENSE.txt")
        archive.write(ROOT / "docs/bbfm-station.md", "START-HERE.md")
        if args.rtl:
            # Retain upstream runtime, driver setup, licenses, and source counterpart.
            for prefix in ("runtime/rtlsdr", "drivers", "licenses", "sources"):
                for path in sorted((args.rtl / prefix).rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(args.rtl).as_posix())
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
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rtl", type=Path)
    parser.add_argument("--rade-source", type=Path)
    parser.add_argument("--rade-native", type=Path)
    args = parser.parse_args()
    if bool(args.rade_source) != bool(args.rade_native):
        parser.error("--rade-source and --rade-native must be used together")
    print(package(args))
    if args.rade_source:
        print(rade_package(args))


if __name__ == "__main__":
    main()
