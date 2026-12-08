"""Fetch the selected BBFM model once, then use the local copy offline."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile

from .codec import model_cache_dir
from .tls import download_ssl_context

REVISION = "c7c11ff68ac7da24f9e1d9df1eff529936bcadde"
BASE = f"https://huggingface.co/AETV/BBFM-Station/resolve/{REVISION}"
BUNDLES = {
    "kvae": ("kvae-bbfm-onnx.zip", 642487235, "5e55083e8c5b928fbb15b673f101457d8eb14b3730bba062e19f7d629bb6a7ad"),
    "windows": ("rade-lmr60-windows-x64.zip", 14495996, "11a6e81735b8607bbe5f149d686a5fa043bb56dbb1b8b262d4138247775f7531"),
    "linux": ("rade-lmr60-linux-x64.zip", 14527829, "b5ce08ae6aee2fc79e9e7262f2b552d5307d3ba2a5912d2539f505627d19b02a"),
}


def folder_name(mode):
    return {"kvae": "kvae-bbfm-onnx", "rade": "rade-lmr60", "h3video": "h3-bbfm-video"}[mode]


def local_video_model_path():
    from .bbfm_video import DEFAULT_VIDEO_CHECKPOINT_CANDIDATES, DEFAULT_VIDEO_ONNX_CANDIDATES
    from .bbfm_video_onnx import is_video_onnx_bundle

    for candidate in DEFAULT_VIDEO_ONNX_CANDIDATES:
        if is_video_onnx_bundle(candidate):
            return str(candidate)
    for candidate in DEFAULT_VIDEO_CHECKPOINT_CANDIDATES:
        if candidate.is_file():
            return str(candidate)
    return ""


def local_video_vae_path():
    from .bbfm_video import DEFAULT_VIDEO_VAE_CANDIDATES

    for candidate in DEFAULT_VIDEO_VAE_CANDIDATES:
        if (candidate / "config.json").is_file():
            return str(candidate)
    return ""


def cache_path(mode):
    return model_cache_dir() / "bbfm" / REVISION / folder_name(mode)


def bundle(mode):
    if mode == "h3video":
        raise ValueError("H3 Video uses a local ONNX bundle folder or local checkpoint. Select it in Setup → Models.")
    if mode == "kvae":
        return BUNDLES[mode]
    if mode == "rade" and sys.platform in ("win32", "linux") and platform.machine().lower() in ("amd64", "x86_64"):
        return BUNDLES["windows" if sys.platform == "win32" else "linux"]
    raise ValueError("Automatic RADE installation requires Windows x64 or Linux x64.")


def _complete(path, digest):
    try:
        receipt = json.loads((path / ".bbfm-install.json").read_text(encoding="utf-8"))
        return (receipt["archive"] == digest and bool(receipt["files"]) and
                all((path / name).stat().st_size == size for name, size in receipt["files"].items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def ensure_model(mode, notify=lambda message: None, stopped=lambda: False):
    name, size, digest = bundle(mode)
    target = cache_path(mode)
    if _complete(target, digest):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)
        archive = stage / name
        hasher = hashlib.sha256()
        total, last = 0, -1
        notify(f"Connecting to Hugging Face for {mode.upper()}…")
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=30, context=download_ssl_context()) as response, archive.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                if stopped():
                    raise InterruptedError("Model download cancelled.")
                total += len(chunk)
                if total > size:
                    raise ValueError("Model download exceeds its published size.")
                out.write(chunk)
                hasher.update(chunk)
                percent = total * 100 // size
                if percent != last:
                    notify(f"Downloading {mode.upper()} · {percent}%")
                    last = percent
        if total != size or hasher.hexdigest() != digest:
            raise ValueError("Model download failed its SHA-256 or size check. Retry the download in Setup.")
        notify(f"Installing {mode.upper()}…")
        files = {}
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if stopped():
                    raise InterruptedError("Model installation cancelled.")
                parts = PurePosixPath(info.filename).parts
                if (not parts or parts[0] != target.name or ".." in parts or "\\" in info.filename
                        or ":" in info.filename or stat.S_ISLNK(info.external_attr >> 16)):
                    raise ValueError("Unexpected path in model archive.")
                if not info.is_dir():
                    path = stage.joinpath(*parts)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(info) as src, path.open("xb") as out:
                        shutil.copyfileobj(src, out, 1024 * 1024)
                    files["/".join(parts[1:])] = info.file_size
        unpacked = stage / target.name
        (unpacked / ".bbfm-install.json").write_text(json.dumps({"archive": digest, "files": files}), encoding="utf-8")
        # Downloads may overlap across stations. Serialize only the final directory swap.
        from PySide6.QtCore import QLockFile
        lock = QLockFile(str(target) + ".lock")
        if not lock.tryLock(5000):
            raise OSError("Another station is installing this model. Retry the download in Setup.")
        try:
            if not _complete(target, digest):
                backup = stage / "previous"
                if target.exists():
                    target.rename(backup)
                try:
                    unpacked.rename(target)
                except OSError:
                    if backup.exists():
                        backup.rename(target)
                    raise
        finally:
            lock.unlock()
    return target
