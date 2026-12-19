#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runtime="${AETV_RUNTIME:-cpu}"
case "$runtime" in cpu|gpu) ;; *) echo "AETV_RUNTIME must be cpu or gpu" >&2; exit 1 ;; esac
build_root="$repo_root/.build/linux-$runtime"
dist_root="$repo_root/dist/linux-$runtime"

case "$build_root" in
  "$repo_root"/.build/*) ;;
  *) echo "Refusing to build outside the repository" >&2; exit 1 ;;
esac
case "$dist_root" in
  "$repo_root"/dist/*) ;;
  *) echo "Refusing to package outside the repository" >&2; exit 1 ;;
esac

mkdir -p "$build_root"
hamlib_dir="$build_root/hamlib"
mkdir -p "$hamlib_dir"
cp "${AETV_RIGCTL:-$(command -v rigctl)}" "$hamlib_dir/rigctl"
hamlib_library="$(ldconfig -p | awk '/libhamlib\.so\.4/ && !found {found=$NF} END {print found}')"
if [[ -z "$hamlib_library" ]]; then
  echo "libhamlib.so.4 is not installed" >&2
  exit 1
fi
cp -L "$hamlib_library" "$hamlib_dir/libhamlib.so.4"
cp /usr/share/common-licenses/LGPL-2.1 "$hamlib_dir/COPYING.LIB.txt"
cp /usr/share/common-licenses/GPL-2 "$hamlib_dir/COPYING.txt"
for copyright in /usr/share/doc/libhamlib4t64/copyright /usr/share/doc/libhamlib4/copyright; do
  if [[ -f "$copyright" ]]; then cp "$copyright" "$hamlib_dir/HAMLIB-COPYRIGHT.txt"; break; fi
done

uv venv "$build_root/runtime-venv" --managed-python --python 3.12 --clear
python_bin="$build_root/runtime-venv/bin/python"
uv pip install --python "$python_bin" "$repo_root[gui]" pyinstaller
hackrf_dir="$build_root/hackrf"
"$python_bin" "$repo_root/scripts/build_hackrf_linux.py" --output "$hackrf_dir"
if [[ "$runtime" == gpu ]]; then
  uv pip uninstall --python "$python_bin" onnxruntime
  uv pip install --python "$python_bin" 'onnxruntime-gpu[cuda,cudnn]>=1.20,<1.24'
fi
runtime_models="$build_root/models"
"$python_bin" "$repo_root/scripts/fetch_release_runtime.py" --output "$runtime_models"

soapy_library="$(ldconfig -p | awk '/libSoapySDR\.so\.0\.8 / && !found {found=$NF} END {print found}')"
soapy_remote="$(dpkg -L soapysdr0.8-module-remote | awk '/libremoteSupport\.so$/ {print; exit}')"
test -f "$soapy_library" && test -f "$soapy_remote"

rm -rf "$dist_root"
mkdir -p "$dist_root"
work_path="$build_root/pyinstaller"
spec_path="$build_root/spec"
common=(
  --noconfirm --clean --onedir
  --workpath "$work_path"
  --specpath "$spec_path"
  --distpath "$dist_root"
  --paths "$repo_root"
  --runtime-hook "$repo_root/scripts/pyi_rth_sdr.py"
  --add-binary "/usr/bin/rtl_sdr:aetv/bin/rtlsdr"
  --add-binary "$(ldconfig -p | awk '/libiio\.so\.0/ && !found {found=$NF} END {print found}'):."
  --add-binary "$hackrf_dir/libhackrf.so.0:."
  --add-binary "$soapy_library:aetv/soapy"
  --add-binary "$soapy_remote:aetv/soapy"
  --exclude-module torch
  --exclude-module torchvision
  --exclude-module aetv.models
  --exclude-module aetv.channel
  --exclude-module aetv.data
  --exclude-module aetv.video_backbone
  --exclude-module imageio_ffmpeg
  --add-data "$repo_root/aetv/assets:aetv/assets"
  --add-data "$hamlib_dir:aetv/bin"
)
if [[ "$runtime" == gpu ]]; then
  common+=(--collect-all nvidia.cuda_runtime --collect-all nvidia.cublas --collect-all nvidia.cudnn)
fi
for model in "$runtime_models"/*; do
  [[ "${model##*/}" == quadrf-h3-250k.* || "${model##*/}" == hf-sc22.* ]] && continue
  common+=(--add-data "$model:models")
done

"$python_bin" -m PyInstaller "${common[@]}" --windowed --name AETV \
  --icon "$repo_root/aetv/assets/aetv-logo.png" \
  "$repo_root/aetv/gui/app.py"
"$python_bin" -m PyInstaller "${common[@]}" --console --name AETV-Benchmark \
  "$repo_root/scripts/benchmark_inference.py"

app_dir="$dist_root/AETV"
ffmpeg_source="$("$python_bin" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
if [[ ! -x "$ffmpeg_source" ]]; then
  echo "imageio-ffmpeg did not provide a Linux executable: $ffmpeg_source" >&2
  exit 1
fi
cp "$ffmpeg_source" "$app_dir/ffmpeg"
chmod 755 "$app_dir/ffmpeg"
cp "$dist_root/AETV-Benchmark/AETV-Benchmark" "$app_dir/AETV-Benchmark"
cp "$repo_root/README.md" "$repo_root/LICENSE" "$repo_root/NOTICE" \
  "$repo_root/FFMPEG-NOTICE.txt" "$app_dir/"
mkdir -p "$app_dir/docs"
cp "$repo_root/docs/ac16-gui-and-sdr.md" "$app_dir/docs/"
cp "$repo_root/docs/sdr-portable-setup.md" "$repo_root/docs/quadrf-receive.md" "$app_dir/docs/"
cp "$repo_root/SDR-NOTICE.txt" "$app_dir/"
mkdir -p "$app_dir/drivers/udev"
cp /lib/udev/rules.d/60-librtlsdr0.rules "$app_dir/drivers/udev/"
cp "$repo_root/scripts/60-aetv-pluto.rules" "$app_dir/drivers/udev/"
cp "$hackrf_dir/53-hackrf.rules" "$app_dir/drivers/udev/"
mkdir -p "$app_dir/drivers/sources" "$app_dir/drivers/licenses"
cp "$repo_root/scripts/quadrf_rx_cap.cpp" "$app_dir/drivers/sources/"
for dependency in libsoapysdr0.8 soapysdr0.8-module-remote; do
  cp "/usr/share/doc/$dependency/copyright" "$app_dir/drivers/licenses/$dependency-COPYRIGHT.txt"
done
cp "$hackrf_dir/hackrf-2026.01.3.zip" "$app_dir/drivers/sources/"
cp "$hackrf_dir/libhackrf-BSD-header.h" "$hackrf_dir/HackRF-COPYING.txt" "$app_dir/drivers/licenses/"
for dependency in libiio0 rtl-sdr librtlsdr0 libusb-1.0-0 libserialport0 libxml2; do
  if [[ -f "/usr/share/doc/$dependency/copyright" ]]; then
    cp "/usr/share/doc/$dependency/copyright" "$app_dir/$dependency-COPYRIGHT.txt"
  fi
done

(
  cd "$app_dir"
  PATH='' ./AETV-Benchmark --sdr-smoke --json sdr-smoke.json
  PATH='' ./AETV-Benchmark --quadrf-smoke --soapy-smoke --json quadrf-smoke.json
  PATH='' QT_QPA_PLATFORM=offscreen ./AETV --sdr-smoke sdr-gui-smoke.json
  ./AETV-Benchmark --video-save-smoke "$build_root/saved-video-smoke.mp4"
  test -s "$build_root/saved-video-smoke.mp4"
  XDG_CACHE_HOME="$build_root/smoke-cache" \
    AETV_OFFLINE=1 ./AETV-Benchmark \
    --mode V8 --device cpu --warmup 0 --repeats 1 --json build-smoke.json
  AETV_CPU_THREADS=8 AETV_OFFLINE=1 ./AETV-Benchmark \
    --mode AC16 --device cpu --warmup 1 --repeats 1 --json ac16-build-smoke.json \
    --av-smoke-json ac16-av-smoke.json --av-output ac16-av-smoke.mp4
  XDG_CACHE_HOME="$build_root/smoke-cache" \
    XDG_CONFIG_HOME="$build_root/smoke-config" \
    QT_QPA_PLATFORM=offscreen AETV_OFFLINE=1 ./AETV --smoke-test \
      --video-smoke-output "$build_root/saved-video-smoke.mp4"
  test -s "$build_root/saved-video-smoke.mp4"
)

packaged_models="$app_dir/_internal/models"
case "$packaged_models" in
  "$app_dir"/_internal/models) rm -rf "$packaged_models" ;;
  *) echo "Refusing to remove models outside packaged app" >&2; exit 1 ;;
esac

appimage_tool="${APPIMAGETOOL:-appimagetool}"
if ! command -v "$appimage_tool" >/dev/null 2>&1 && [[ ! -x "$appimage_tool" ]]; then
  echo "appimagetool was not found; set APPIMAGETOOL to its executable path" >&2
  exit 1
fi

appimage_dir="$build_root/AETV.AppDir"
case "$appimage_dir" in
  "$repo_root"/.build/*) rm -rf "$appimage_dir" ;;
  *) echo "Refusing to prepare an AppDir outside the repository" >&2; exit 1 ;;
esac
mkdir -p "$appimage_dir/usr/lib"
cp -a "$app_dir" "$appimage_dir/usr/lib/AETV"
cat > "$appimage_dir/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
case "${1-}" in
  quadrf-receive) exec "$HERE/usr/lib/AETV/AETV-Benchmark" "$@" ;;
esac
exec "$HERE/usr/lib/AETV/AETV" "$@"
EOF
chmod 755 "$appimage_dir/AppRun"
cat > "$appimage_dir/aetv.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=AETV
Comment=Live learned video over amateur-radio channels
Exec=AETV
Icon=aetv
Terminal=false
Categories=AudioVideo;HamRadio;
EOF
cp "$repo_root/aetv/assets/aetv-logo.png" "$appimage_dir/aetv.png"

appimage="$dist_root/AETV-linux-x64-$runtime.AppImage"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$appimage_tool" "$appimage_dir" "$appimage"
chmod 755 "$appimage"
APPIMAGE_EXTRACT_AND_RUN=1 "$appimage" quadrf-receive --help

archive="$dist_root/AETV-linux-x64-$runtime.tar.gz"
compressor=gzip
if command -v pigz >/dev/null; then compressor=pigz; fi
tar -I "$compressor" -cf "$archive" -C "$dist_root" AETV
echo "Portable AETV Linux build: $archive"
echo "AETV Linux AppImage: $appimage"
