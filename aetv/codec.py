"""Load the default Flex-8k checkpoint and encode/decode video GOPs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import numpy as np

from .config import AETV_MODES, AETVModeSpec
from .tls import download_ssl_context

DEFAULT_CHECKPOINT = Path("models") / "v8-hf3k-mpp12-ft.pt"
MODE_DEFAULT_CHECKPOINTS = {
    "V7": Path("models") / "v8-flex8k-ota-rxfix.pt",
    "V9": Path("models") / "v9-wide4k.pt",
    "AC16": Path("models") / "ac16-best-inference.pt",
    "Q250": Path("models") / "quadrf-h3-250k-fp8.pt",
    "HF-SC22": Path("models") / "hf-sc22-h3-v2-tflow.pt",
}
DEFAULT_MODE = "V8"
HF_MODEL_REPO = "AETV/AETV"
HF_MODE_REVISIONS = {
    "AC16": "6f3a4cd4df1e8b261141da75988f3df2750666db",
    "V8": "526c439230c367d024f11e039785e303843a024a",
    "V9": "526c439230c367d024f11e039785e303843a024a",
    "Q250": "24f14c11a5917eb2bb72600220bdb81ed72f92da",
    "HF-SC22": "081069e969c75b8fe721ce7f8d0fbd841e88ced3",
}
HF_MODEL_REVISION = "7ed90b4a902937248c4408d9e02c29b876b07a75"
RELEASE_CHECKPOINTS = {
    "HF-SC22": {
        "filename": "hf-sc22-h3-v2-tflow.pt",
        "bytes": 721690371,
        "sha256": "36adf07322021c910f541d9bc8f2db3a4fb3d8a05e7f470d7c163834a3ea9873",
    },
    "AC16": {
        "filename": "ac16-best-inference.pt",
        "bytes": 77314707,
        "sha256": "ff451787feb2708310eebac4a47151cb0fef654c071af463022d8be2f1c618cb",
    },
    "V7": {
        "filename": "v8-flex8k-ota-rxfix.pt",
        "bytes": 215759999,
        "sha256": "294987591b8ece1cb6fd6ad10349a160192e4e6fefc26d47bbbefd9cce9a778f",
    },
    "V8": {
        "filename": "v8-hf3k-mpp12-ft.pt",
        "bytes": 215739153,
        "sha256": "a8a60ade9d7f6e178c7595b2c10b96c26f5bd003d44c9c03d5bedbfdfe67f2f7",
    },
    "V9": {
        "filename": "v9-wide4k.pt",
        "bytes": 215987409,
        "sha256": "15ada7b19f24a6e475dd7d0cab3c130903a45e41c4287e2817674b9e3bb4a51b",
    },
    "Q250": {
        "filename": "quadrf-h3-250k-fp8.pt",
        "bytes": 2874465262,
        "sha256": "64eef910d7c987db8fb8bd0b8697b95ab542ec8a7a85e0ba1a35b8448139312c",
    },
}
RELEASE_RUNTIME_FILES = {
    "HF-SC22": {
        "hf-sc22.runtime.json": {
            "bytes": 1804,
            "sha256": "41ea97b3d5fd61c25065e4385f57717059c2fe3653c03593c3bbbed91f2cd1ab",
        },
        "hf-sc22.tx_v2.onnx": {
            "bytes": 512689691,
            "sha256": "a9fdcce7bccc56429835fe9a84b17068a9a3933c5b720c7e8867e149ea9083ea",
        },
        "hf-sc22.rx_denoiser.onnx": {
            "bytes": 162622213,
            "sha256": "3f646b2446081b843560df8993f782775c481ec46ed227fffd0db2a063a453e5",
        },
        "hf-sc22.vit_decoder.onnx": {
            "bytes": 859288,
            "sha256": "0d8dc360b022db85b75fda5a6965d729480a84c6a903ca4e0fda193618d61ee4",
        },
        "hf-sc22.vit_decoder.onnx.data": {
            "bytes": 1578220672,
            "sha256": "375eac20cf4550a0eb71a7d775de7aafc91f1b56b6fb9b2e582223d487e12415",
        },
        "hf-sc22.px_enhancer.onnx": {
            "bytes": 47077924,
            "sha256": "8220c6bf8d764ae2c8afd25a0785e6ded90e7e2dc65c2ca4860b6d2cfd119bce",
        },
        "hf-sc22.tflow_vae_enc.onnx": {
            "bytes": 68430950,
            "sha256": "021646223f4ffef071fcbfe107aa726e0ba04bd26be21c5595fa42efecb927ed",
        },
        "hf-sc22.tflow_ctx.onnx": {
            "bytes": 9227362,
            "sha256": "f7ac718a57e86b5c718a7f386958a7036ce90f296197eb64e18c09192b29e0e9",
        },
        "hf-sc22.tflow_unet.onnx": {
            "bytes": 892696,
            "sha256": "e43ec5eee8d8726af0692a9921e14be285693a1137ba5be4495ebf0375d1c581",
        },
        "hf-sc22.tflow_unet.onnx.data": {
            "bytes": 1744288896,
            "sha256": "619a04d540291db7e6586b582df68431a7f640397128ed1816c287f4f763e3d6",
        },
        "hf-sc22.tflow_vae_dec.onnx": {
            "bytes": 99085778,
            "sha256": "beb3b7b0c3b835c6ff09cf59b89c4c4ec5945faeedc8746416742a34f07c8e13",
        },
    },
    "AC16": {
        "ac16-v4.runtime.json": {
            "bytes": 371,
            "sha256": "a44cb440a6343c71010f6af4c7f58b62a19f05080d4a7c92714b9a7cc98a0fce",
        },
        "ac16-v4.encoder.onnx": {
            "bytes": 21519698,
            "sha256": "20743bb73d80ecf68ad0eeec31211f8d44493d2a1fe5fe2b6189a62e83432064",
        },
        "ac16-v4.decoder.onnx": {
            "bytes": 60018433,
            "sha256": "91ea48e2508f8318caa7a620151e820fe50c562d8e430b741d0d4012687adbea",
        },
    },
    "Q250": {
        "quadrf-h3-250k.runtime.json": {
            "bytes": 404,
            "sha256": "7cc9f16411ffe7cd88622fb3f8f44f404dfe74c6e06f590fa2cc3763bf3b9a47",
        },
        "quadrf-h3-250k.encoder.onnx": {
            "bytes": 366700524,
            "sha256": "ecb948fffabbb13848fd8cf7234ee31d825b5aaba91ee09fe3a1564e7a751903",
        },
        "quadrf-h3-250k.decoder.onnx": {
            "bytes": 2555922,
            "sha256": "8c1eea696a21579a30dc7a4c2a8bcb636289aea415fc4ead7bd621cfc008c548",
        },
        "quadrf-h3-250k.decoder.onnx.data": {
            "bytes": 5237165008,
            "sha256": "3fe1df097c1fd1df01d1db8e28ffae2051a92c2cdc40796647e415fcda318d20",
        },
    },
    "V7": {
        "v8-flex8k-ota-rxfix.runtime.json": {
            "bytes": 265,
            "sha256": "8bc9f5cb5a9330efe7cde6d191a763bfe44fcf9336ec7a7624cc14bffa4a3d26",
        },
        "v8-flex8k-ota-rxfix.encoder.onnx": {
            "bytes": 117083519,
            "sha256": "59acfa659284b84d5ea8ac9928aa8eccec87ae504f3b29b03aebe2ea5c3b0c9e",
        },
        "v8-flex8k-ota-rxfix.decoder.onnx": {
            "bytes": 99051480,
            "sha256": "a59affcc4c832bf6c11cfb3e91cdeab6ac802f3a76d4a531307b4f0ecd2b1997",
        },
    },
    "V8": {
        "v8-hf3k-mpp12-ft.runtime.json": {
            "bytes": 372,
            "sha256": "5386dee6759f08e0006178c87f2b96e903290aff0c7f0489d46f9034d0423779",
        },
        "v8-hf3k-mpp12-ft.encoder.onnx": {
            "bytes": 117083518,
            "sha256": "44db8d474abe29d812bd25f9989b86278d7fb2300a9d47791b1ddeb428b57465",
        },
        "v8-hf3k-mpp12-ft.decoder.onnx": {
            "bytes": 98874127,
            "sha256": "88070586d80939b2caa11db911e89c9ff84aa4503582d9d2ae4b3d03d1e60d48",
        },
    },
    "V9": {
        "v9-wide4k.runtime.json": {
            "bytes": 351,
            "sha256": "699b8be541cf6c83c92cbc2fef575879052fc115616bd23b83beb087db031a2f",
        },
        "v9-wide4k.encoder.onnx": {
            "bytes": 117166474,
            "sha256": "fdb19bd793e60fc3726cda03e708a05a41c550db1702d7fd314e3de4876e8779",
        },
        "v9-wide4k.decoder.onnx": {
            "bytes": 99094395,
            "sha256": "3cc63423ab7cb77a2f0f43933aa474ed2e4609f6bc147029855d2434e35fb98f",
        },
    },
}
Q250_AUDIO_MODE = "Q250_AUDIO"
Q250_AUDIO_MANIFEST = "q250-audio.json"
Q250_AUDIO_SUBDIR = "q250-audio"
HF_Q250_AUDIO_REPO = "AETV/Q250-Audio"
HF_Q250_AUDIO_REVISION = "81ad6934f50f90ca9b91a82f7dc351b52c0457f4"
Q250_AUDIO_LEGACY_DECODER = {
    "bytes": 254928530,
    "sha256": "442f9e2c48651765994d12109033b9fca5c65bebb5c68d49e8a12b818464c95a",
}
Q250_AUDIO_RUNTIME_FILES = {
    "q250-audio.json": {
        "bytes": 232,
        "sha256": "6014641d95f82a25223eed94ced3bcbe02f2e529372e13cc8a04301621785c49",
    },
    "jscc-encode.onnx": {
        "bytes": 137081452,
        "sha256": "12503ae0ab8487d78216037a291745be41c7539894b27b8b6dc73db39bc3fbc0",
    },
    "jscc-decode.onnx": {
        "bytes": 149096132,
        "sha256": "7905ac8c1a3af12d65cc7b8ef20d55e2637a7c034c16deda55c119c78e24a5e0",
    },
    "vae-encode.onnx": {
        "bytes": 414325139,
        "sha256": "a73fef407c5b050d40436219bec27df9060c97c37b106b3fecbf09eebdcd371a",
    },
    "vae-decode.onnx": {
        "bytes": 254928484,
        "sha256": "ad6eef857c0995b261c18ac22b1423de1689073ddeacab0100e846e9c1881b18",
    },
}

# Immutable Hub commit containing both checksum-pinned runtime bundles.
HF_RUNTIME_REVISION = "a812f2c573fd37da0a4686a03a029c0fd39bb798"
_DOWNLOAD_LOCK = threading.Lock()


@dataclass(frozen=True)
class ReleaseModelStatus:
    """Result of checking one checksum-pinned release model on disk."""

    mode: str
    installed: bool
    path: Path | None = None
    backend: str = ""
    problem: str = ""


DownloadProgress = Callable[[int, int, str], None]


@dataclass(frozen=True)
class RuntimeDevice:
    """Small backend-neutral replacement for ``torch.device`` in the GUI."""

    type: str
    label: str

    def __str__(self) -> str:
        return self.label


def model_cache_dir() -> Path:
    """Return the writable per-user checkpoint cache directory."""
    if configured := os.environ.get("AETV_MODEL_DIR"):
        return Path(configured).expanduser()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return root / "AETV" / "models"
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "aetv" / "models"


def runtime_bundle_bytes(mode: str) -> int:
    """Return the total download size of a mode's ONNX runtime bundle."""
    files = Q250_AUDIO_RUNTIME_FILES if mode == Q250_AUDIO_MODE else RELEASE_RUNTIME_FILES[mode]
    return sum(int(item["bytes"]) for item in files.values())


def _model_roots() -> list[Path]:
    """Model search order shared by inventory and normal codec resolution."""
    candidates = [
        model_cache_dir(),
        Path("models"),
        Path(__file__).resolve().parent.parent / "models",
    ]
    roots: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        expanded = candidate.expanduser()
        key = os.path.normcase(str(expanded.absolute()))
        if key not in seen:
            seen.add(key)
            roots.append(expanded)
    return roots


def _valid_release_runtime(mode: str) -> tuple[Path | None, bool]:
    """Return a verified manifest and whether any corrupt/incomplete files exist."""
    roots = _model_roots()
    audio = mode == Q250_AUDIO_MODE
    if audio:
        files = Q250_AUDIO_RUNTIME_FILES
        manifest_name = Q250_AUDIO_MANIFEST
        roots = [folder for root in roots for folder in (root / Q250_AUDIO_SUBDIR, root)]
    else:
        files = RELEASE_RUNTIME_FILES[mode]
        manifest_name = next(name for name in files if name.endswith(".runtime.json"))
    found_invalid = False
    for root in roots:
        if audio and (root / manifest_name).is_symlink():
            root = (root / manifest_name).resolve().parent
        if not any((root / name).exists() for name in files):
            continue
        valid = True
        for filename, expected in files.items():
            path = root / filename
            if not installed_runtime_file_matches(mode, path, expected, verify_hash=True):
                valid = False
                found_invalid = True
                break
        if valid:
            return (root / manifest_name).resolve(), found_invalid
    return None, found_invalid


def installed_runtime_file_matches(mode: str, path: Path, expected: dict, *, verify_hash: bool) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    # The 0.1.29 decoder is still usable. DirectML adapts it in memory,
    # while explicit downloads always verify against the current revision.
    if mode == Q250_AUDIO_MODE and path.name == "vae-decode.onnx" and size == Q250_AUDIO_LEGACY_DECODER["bytes"]:
        expected = Q250_AUDIO_LEGACY_DECODER
    return size == expected["bytes"] and (not verify_hash or sha256_file(path) == expected["sha256"])


def _valid_release_checkpoint(mode: str) -> tuple[Path | None, bool]:
    """Return a verified native checkpoint when this installation can use Torch."""
    if importlib.util.find_spec("torch") is None:
        return None, False
    release = RELEASE_CHECKPOINTS[mode]
    found_invalid = False
    for root in _model_roots():
        path = root / release["filename"]
        if not path.exists():
            continue
        if (
            path.is_file()
            and path.stat().st_size == release["bytes"]
            and sha256_file(path) == release["sha256"]
        ):
            return path.resolve(), found_invalid
        found_invalid = True
    return None, found_invalid


def inspect_release_model(mode: str) -> ReleaseModelStatus:
    """Check whether a mode has a complete, usable release model installed.

    ONNX is preferred because it is the backend shipped in portable builds.
    Source installations may also use a checksum-valid native checkpoint when
    PyTorch is available.
    """
    if mode != Q250_AUDIO_MODE and (mode not in RELEASE_RUNTIME_FILES or mode not in RELEASE_CHECKPOINTS):
        return ReleaseModelStatus(mode, False, problem="no release model is published")
    runtime, invalid_runtime = _valid_release_runtime(mode)
    if runtime is not None:
        return ReleaseModelStatus(mode, True, runtime, "ONNX Runtime")
    checkpoint, invalid_checkpoint = (None, False) if mode == Q250_AUDIO_MODE else _valid_release_checkpoint(mode)
    if checkpoint is not None:
        return ReleaseModelStatus(mode, True, checkpoint, "PyTorch")
    problem = (
        "incomplete or failed checksum"
        if invalid_runtime or invalid_checkpoint
        else "not installed"
    )
    return ReleaseModelStatus(mode, False, problem=problem)


def inspect_release_models(
    modes: tuple[str, ...] | list[str],
) -> dict[str, ReleaseModelStatus]:
    """Inventory several release modes without making a network request."""
    return {mode: inspect_release_model(mode) for mode in modes}


def download_default_checkpoint(
    mode: str,
    *,
    destination: Path | None = None,
) -> Path:
    """Download and verify a mode's release checkpoint from Hugging Face Hub."""
    try:
        release = RELEASE_CHECKPOINTS[mode]
    except KeyError as exc:
        raise FileNotFoundError(f"no downloadable checkpoint is published for mode {mode}") from exc
    target = destination or (model_cache_dir() / release["filename"])
    target = Path(target).expanduser()

    with _DOWNLOAD_LOCK:
        if target.is_file() and target.stat().st_size == release["bytes"]:
            if sha256_file(target) == release["sha256"]:
                return target.resolve()

        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(
            f".{target.name}.{os.getpid()}.{threading.get_ident()}.download"
        )
        url = (
            f"https://huggingface.co/{HF_MODEL_REPO}/resolve/"
            f"{quote(HF_MODE_REVISIONS.get(mode, HF_MODEL_REVISION), safe='')}/{quote(release['filename'])}?download=true"
        )
        digest = hashlib.sha256()
        downloaded = 0
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "AETV/0.1"})
            with urllib.request.urlopen(
                request, timeout=60, context=download_ssl_context(),
            ) as response, temporary.open("wb") as output:
                while chunk := response.read(1 << 20):
                    output.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
            if downloaded != release["bytes"]:
                raise RuntimeError(
                    f"downloaded {downloaded} bytes for {target.name}; "
                    f"expected {release['bytes']}"
                )
            actual_sha = digest.hexdigest()
            if actual_sha != release["sha256"]:
                raise RuntimeError(
                    f"checksum mismatch for {target.name}: {actual_sha}; "
                    f"expected {release['sha256']}"
                )
            os.replace(temporary, target)
        except (OSError, urllib.error.URLError) as exc:
            raise RuntimeError(
                f"could not download the {mode} checkpoint from {HF_MODEL_REPO}: {exc}"
            ) from exc
        finally:
            temporary.unlink(missing_ok=True)
        return target.resolve()


def download_runtime_bundle(
    mode: str,
    *,
    destination: Path | None = None,
    progress: DownloadProgress | None = None,
) -> Path:
    """Download and verify the selected ONNX runtime bundle."""
    if mode == Q250_AUDIO_MODE:
        manifest_name = Q250_AUDIO_MANIFEST
        files = {name: info for name, info in Q250_AUDIO_RUNTIME_FILES.items() if name != manifest_name}
        files[manifest_name] = Q250_AUDIO_RUNTIME_FILES[manifest_name]
        repo, revision = HF_Q250_AUDIO_REPO, HF_Q250_AUDIO_REVISION
        default_dir = model_cache_dir() / Q250_AUDIO_SUBDIR
    else:
        try:
            files = RELEASE_RUNTIME_FILES[mode]
        except KeyError as exc:
            raise FileNotFoundError(f"no downloadable runtime model is published for {mode}") from exc
        manifest_name = next(name for name in files if name.endswith(".runtime.json"))
        repo, revision = HF_MODEL_REPO, HF_MODE_REVISIONS.get(mode, HF_RUNTIME_REVISION)
        default_dir = model_cache_dir()
    target_dir = Path(destination or default_dir).expanduser()
    total_bytes = runtime_bundle_bytes(mode)

    with _DOWNLOAD_LOCK:
        target_dir.mkdir(parents=True, exist_ok=True)
        completed_bytes = 0
        if progress is not None:
            progress(completed_bytes, total_bytes, "Preparing download")
        for filename, expected in files.items():
            target = target_dir / filename
            if progress is not None:
                progress(completed_bytes, total_bytes, f"Checking {filename}")
            if (
                target.is_file()
                and target.stat().st_size == expected["bytes"]
                and sha256_file(target) == expected["sha256"]
            ):
                completed_bytes += int(expected["bytes"])
                if progress is not None:
                    progress(completed_bytes, total_bytes, f"Verified {filename}")
                continue
            temporary = target.with_name(
                f".{target.name}.{os.getpid()}.{threading.get_ident()}.download"
            )
            url = (
                f"https://huggingface.co/{repo}/resolve/"
                f"{quote(revision, safe='')}/{quote(filename)}?download=true"
            )
            digest = hashlib.sha256()
            downloaded = 0
            try:
                if progress is not None:
                    progress(
                        completed_bytes, total_bytes,
                        f"Connecting to huggingface.co for {filename}",
                    )
                request = urllib.request.Request(url, headers={"User-Agent": "AETV/0.1"})
                with urllib.request.urlopen(
                    request, timeout=60, context=download_ssl_context(),
                ) as response, temporary.open(
                    "wb"
                ) as output:
                    if progress is not None:
                        progress(completed_bytes, total_bytes, f"Waiting for data: {filename}")
                    # HTTPResponse.read(n) waits for n bytes (or EOF). read1
                    # reports available data after one buffered read, so a slow
                    # connection need not deliver a whole MiB before UI updates.
                    read_chunk = getattr(response, "read1", response.read)
                    last_progress = None
                    while chunk := read_chunk(64 << 10):
                        output.write(chunk)
                        digest.update(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if progress is not None and (
                            last_progress is None or now - last_progress >= 0.1
                            or downloaded == expected["bytes"]
                        ):
                            progress(
                                completed_bytes + downloaded,
                                total_bytes,
                                f"Downloading {filename}",
                            )
                            last_progress = now
                if downloaded != expected["bytes"]:
                    raise RuntimeError(
                        f"downloaded {downloaded} bytes for {filename}; "
                        f"expected {expected['bytes']}"
                    )
                actual_sha = digest.hexdigest()
                if actual_sha != expected["sha256"]:
                    raise RuntimeError(
                        f"checksum mismatch for {filename}: {actual_sha}; "
                        f"expected {expected['sha256']}"
                    )
                os.replace(temporary, target)
                completed_bytes += downloaded
                if progress is not None:
                    progress(completed_bytes, total_bytes, f"Verified {filename}")
            except (OSError, urllib.error.URLError) as exc:
                raise RuntimeError(
                    f"could not download the {mode} runtime model from {repo}: {exc}"
                ) from exc
            finally:
                temporary.unlink(missing_ok=True)
        return (target_dir / manifest_name).resolve()


def resolve_checkpoint(
    path: str | Path | None = None,
    mode: str | None = None,
    *,
    allow_download: bool | None = None,
) -> Path:
    """Return the checkpoint path, or raise with install instructions."""
    requested_mode = mode or DEFAULT_MODE
    if path:
        candidates = [Path(path).expanduser()]
        may_download = False
    else:
        candidates = []
        if configured := os.environ.get("AETV_CHECKPOINT"):
            candidates.append(Path(configured).expanduser())
        preferred = MODE_DEFAULT_CHECKPOINTS.get(requested_mode, DEFAULT_CHECKPOINT)
        candidates.extend(
            (
                preferred,
                Path(__file__).resolve().parent.parent / preferred,
                model_cache_dir() / preferred.name,
            )
        )
        may_download = (
            not bool(os.environ.get("AETV_OFFLINE"))
            if allow_download is None
            else allow_download and not bool(os.environ.get("AETV_OFFLINE"))
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if may_download:
        return download_default_checkpoint(requested_mode)
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"AETV checkpoint not found (searched: {searched}).\n"
        f"Install the default {requested_mode} weights, unset AETV_OFFLINE, "
        "set AETV_CHECKPOINT, or pass --checkpoint."
    )


def resolve_runtime_bundle(
    path: str | Path | None = None,
    mode: str | None = None,
    *,
    allow_download: bool = True,
) -> Path | None:
    """Find an exported ONNX runtime manifest without importing PyTorch."""
    requested_mode = mode or DEFAULT_MODE
    candidates: list[Path] = []
    if path:
        selected = Path(path).expanduser()
        if selected.name.endswith(".runtime.json"):
            candidates.append(selected)
        elif selected.suffix.lower() == ".onnx":
            base = selected.name.removesuffix(".encoder.onnx").removesuffix(".decoder.onnx")
            candidates.append(selected.with_name(f"{base}.runtime.json"))
        else:
            return None
    else:
        if configured := os.environ.get("AETV_RUNTIME_MODEL"):
            candidates.append(Path(configured).expanduser())
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if path:
        searched = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(f"AETV ONNX runtime manifest not found (searched: {searched})")
    if requested_mode in RELEASE_RUNTIME_FILES:
        verified, _found_invalid = _valid_release_runtime(requested_mode)
        if verified is not None:
            return verified
    if allow_download and not os.environ.get("AETV_OFFLINE"):
        return download_runtime_bundle(requested_mode)
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class AETVCodec:
    """Backend-neutral encoder/decoder pair for one AETV mode.

    Exported ONNX models are preferred for the operator GUI. Native ``.pt``
    checkpoints remain supported for training, evaluation, and model export.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        device: str | Any | None = None,
        mode: str | None = None,
        *,
        allow_download: bool = True,
    ):
        runtime_manifest = resolve_runtime_bundle(
            checkpoint, mode=mode, allow_download=allow_download
        )
        if runtime_manifest is not None:
            self._init_onnx(runtime_manifest, device=device, requested_mode=mode)
            return
        self._init_torch(
            checkpoint, device=device, mode=mode, allow_download=allow_download
        )

    def _init_onnx(
        self,
        manifest_path: Path,
        *,
        device: str | Any | None,
        requested_mode: str | None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "ONNX Runtime is required for exported AETV models; install "
                "the 'gui' extra or onnxruntime"
            ) from exc
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        fmt = metadata.get("format")
        self._h3_video_onnx = None
        self.hf_h3_v2 = False
        if fmt == "aetv-h3-video-onnx-v2":
            from .bbfm_video_onnx import OnnxH3VideoCodec

            mode_name = metadata.get("mode") or "HF-SC22"
            if mode_name not in AETV_MODES:
                raise ValueError(f"unknown AETV mode {mode_name!r}")
            if requested_mode and requested_mode != mode_name:
                raise ValueError(
                    f"runtime model is for {mode_name}, not requested mode {requested_mode}"
                )
            requested = str(device or "auto").lower()
            available = ort.get_available_providers()
            if requested in {"cpu", "cpu:0"}:
                ort_device = "cpu"
            elif requested == "dml":
                ort_device = "directml"
            elif requested.startswith("cuda"):
                if "CUDAExecutionProvider" in available:
                    ort_device = "cuda"
                elif "DmlExecutionProvider" in available:
                    ort_device = "directml"
                else:
                    raise RuntimeError(
                        "GPU inference is unavailable in this ONNX runtime. Install the GPU package or select CPU."
                    )
            else:
                ort_device = (
                    "cuda"
                    if "CUDAExecutionProvider" in available
                    else "directml"
                    if "DmlExecutionProvider" in available
                    else "cpu"
                )
            self._h3_video_onnx = OnnxH3VideoCodec(manifest_path, device=ort_device, encode=None)
            provider = self._h3_video_onnx.provider
            self.backend = "onnxruntime"
            self.backend_version = ort.__version__
            self.device = RuntimeDevice(
                "cuda" if provider == "CUDAExecutionProvider" else "dml" if provider == "DmlExecutionProvider" else "cpu",
                "CUDA" if provider == "CUDAExecutionProvider" else "DirectML" if provider == "DmlExecutionProvider" else "CPU",
            )
            self.cpu_threads = None
            self.checkpoint_path = manifest_path
            self.mode = AETV_MODES[mode_name]
            self.step = metadata.get("step")
            self.args = metadata
            self.model = None
            self.ac16 = False
            self.quadrf_h3 = False
            self.hf_h3_v2 = True
            self.runtime_validation = None
            self.runtime_notice = ""
            self._onnx_recurrent = True
            self._onnx_dtype = np.float32
            self._tx_state = None
            self._rx_state = None
            return
        if fmt not in ("aetv-onnx-v1", "aetv-onnx-v2-recurrent"):
            raise ValueError(f"unsupported AETV runtime format in {manifest_path}")
        self._onnx_recurrent = fmt == "aetv-onnx-v2-recurrent"
        self._onnx_dtype = np.float16 if metadata.get("dtype") == "fp16" else np.float32
        mode_name = metadata.get("mode")
        if mode_name not in AETV_MODES:
            raise ValueError(f"unknown AETV mode {mode_name!r}")
        if requested_mode and requested_mode != mode_name:
            raise ValueError(
                f"runtime model is for {mode_name}, not requested mode {requested_mode}"
            )
        encoder_path = manifest_path.with_name(metadata["encoder"])
        decoder_path = manifest_path.with_name(metadata["decoder"])
        for model_path in (encoder_path, decoder_path):
            if not model_path.is_file():
                raise FileNotFoundError(f"runtime model component not found: {model_path}")

        requested = str(device or "auto").lower()
        # The GUI historically stores its generic GPU choice as "cuda" on
        # both platforms; Windows fulfills that choice through DirectML.
        if requested.startswith("cuda") and not {"CUDAExecutionProvider", "DmlExecutionProvider"}.intersection(ort.get_available_providers()):
            raise RuntimeError("GPU inference is unavailable in this ONNX runtime. Install the GPU package or select CPU.")
        if requested not in {"cpu", "cpu:0", "dml"} and "CUDAExecutionProvider" in ort.get_available_providers():
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls(directory="")
        available = ort.get_available_providers()
        use_cuda = requested not in {"cpu", "cpu:0", "dml"} and "CUDAExecutionProvider" in available
        use_dml = not use_cuda and requested not in {"cpu", "cpu:0"} and "DmlExecutionProvider" in available
        trt_env = os.environ.get("AETV_ORT_TENSORRT", "").strip().lower()
        want_trt = (
            use_cuda
            and "TensorrtExecutionProvider" in available
            and trt_env not in {"0", "false", "no", "off"}
            and (mode_name == "Q250" or trt_env in {"1", "true", "yes", "on"})
        )
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else
            ["DmlExecutionProvider", "CPUExecutionProvider"]
            if use_dml
            else ["CPUExecutionProvider"]
        )
        options = ort.SessionOptions()
        decoder_model = str(decoder_path)
        if mode_name == "Q250" and self._onnx_dtype == np.float16 and (use_cuda or use_dml):
            from .q250_onnx import decoder_with_fp32_pooling

            corrected_decoder = decoder_with_fp32_pooling(decoder_path)
            if corrected_decoder is not None:
                decoder_model = corrected_decoder
                options.add_session_config_entry(
                    "session.model_external_initializers_file_folder_path", str(decoder_path.parent)
                )
        configured_threads = os.environ.get("AETV_CPU_THREADS") or ("8" if mode_name == "AC16" else None)
        if configured_threads and not use_dml:
            options.intra_op_num_threads = max(1, int(configured_threads))
        self.runtime_validation = None
        self.runtime_notice = ""
        optimized = None
        self._run_options = None
        if use_dml and mode_name == "Q250" and self._onnx_recurrent and self._onnx_dtype == np.float16:
            from .q250_directml import create_sessions

            try:
                optimized = create_sessions(ort, encoder_path, decoder_path, decoder_model, sha256_file)
            except Exception as error:
                # Older DirectML drivers can reject a fused operator or graph capture.
                self.runtime_notice = f"Using standard DirectML Q250 inference: {error}"
        use_trt = False
        if optimized is not None:
            self._encoder_session, self._decoder_session, self._run_options = optimized
            options = self._encoder_session.get_session_options()
            self.runtime_notice = "DirectML Q250 is using the optimized FP16 graphs."
        elif use_dml and mode_name == "AC16":
            from .runtime_validation import qualified_directml_sessions
            sessions, self.runtime_validation = qualified_directml_sessions(
                ort, encoder_path, decoder_path, AETV_MODES[mode_name],
                max(1, int(configured_threads or 8)),
            )
            self._encoder_session, self._decoder_session = sessions
            profile = self.runtime_validation["selected"]
            if profile == "cpu":
                use_dml = False
                options.intra_op_num_threads = max(1, int(configured_threads or 8))
                self.runtime_notice = (
                    "DirectML failed the AC16 color accuracy check; using CPU. "
                    "Details are in the model tooltip and benchmark report."
                )
            else:
                self.runtime_notice = f"DirectML AC16 color accuracy check passed ({profile} GPU settings)."
        else:
            if want_trt:
                trt_cache_root = Path(
                    os.environ.get("AETV_TRT_CACHE_DIR") or (manifest_path.parent / "trt_cache")
                ).expanduser()
                enc_cache = trt_cache_root / "enc"
                dec_cache = trt_cache_root / "dec"
                enc_cache.mkdir(parents=True, exist_ok=True)
                dec_cache.mkdir(parents=True, exist_ok=True)
                trt_base = {
                    "device_id": 0,
                    "trt_fp16_enable": self._onnx_dtype == np.float16,
                    "trt_engine_cache_enable": True,
                    "trt_timing_cache_enable": True,
                    "trt_builder_optimization_level": 3,
                }
                enc_providers = [
                    ("TensorrtExecutionProvider", {**trt_base, "trt_engine_cache_path": str(enc_cache), "trt_timing_cache_path": str(enc_cache)}),
                    ("CUDAExecutionProvider", {"device_id": 0}),
                    "CPUExecutionProvider",
                ]
                dec_providers = [
                    ("TensorrtExecutionProvider", {**trt_base, "trt_engine_cache_path": str(dec_cache), "trt_timing_cache_path": str(dec_cache)}),
                    ("CUDAExecutionProvider", {"device_id": 0}),
                    "CPUExecutionProvider",
                ]
                self._encoder_session = ort.InferenceSession(
                    str(encoder_path), sess_options=options, providers=enc_providers
                )
                self._decoder_session = ort.InferenceSession(
                    decoder_model, sess_options=options, providers=dec_providers
                )
                use_trt = all(
                    "TensorrtExecutionProvider" in s.get_providers()
                    for s in (self._encoder_session, self._decoder_session)
                )
                if not use_trt and any(
                    "CUDAExecutionProvider" not in s.get_providers()
                    for s in (self._encoder_session, self._decoder_session)
                ):
                    self._encoder_session = ort.InferenceSession(
                        str(encoder_path), sess_options=options, providers=providers
                    )
                    self._decoder_session = ort.InferenceSession(
                        decoder_model, sess_options=options, providers=providers
                    )
            else:
                self._encoder_session = ort.InferenceSession(
                    str(encoder_path), sess_options=options, providers=providers
                )
                self._decoder_session = ort.InferenceSession(
                    decoder_model, sess_options=options, providers=providers
                )
        if use_cuda and any("CUDAExecutionProvider" not in session.get_providers()
                            for session in (self._encoder_session, self._decoder_session)):
            if requested != "auto":
                raise RuntimeError("CUDA provider could not initialize. Install the GPU runtime dependencies or select CPU.")
            use_cuda = False
        self.backend = "onnxruntime"
        self.backend_version = ort.__version__
        self.device = RuntimeDevice(
            "cuda" if use_cuda else "dml" if use_dml else "cpu",
            "TensorRT" if use_trt else "CUDA" if use_cuda else "DirectML" if use_dml else "CPU",
        )
        self.cpu_threads = options.intra_op_num_threads or None
        self.checkpoint_path = manifest_path
        self.mode = AETV_MODES[mode_name]
        self.step = metadata.get("step")
        self.args = metadata
        self.model = None
        self.ac16 = False
        self.quadrf_h3 = metadata.get("architecture") == "quadrf-h3-250k-16fps-jscc"
        self._tx_state = None
        self._rx_state = None
        if use_cuda:
            # CUDA's first inference includes kernel selection and allocation.
            # Pay that cost in the model-loading worker before live capture,
            # instead of stalling the first transmitted and received GOPs.
            frames = np.zeros((self.mode.gop_frames, self.mode.height, self.mode.width, 3), np.uint8)
            latent = self.encode_gop(frames)
            self.decode_gop(latent, np.ones_like(latent))
            self.reset_state()

    def _init_torch(
        self,
        checkpoint: str | Path | None,
        *,
        device: str | Any | None,
        mode: str | None,
        allow_download: bool,
    ) -> None:
        try:
            import torch
            from .models import AETVAutoencoder
        except ImportError as exc:
            raise RuntimeError(
                "This is a native PyTorch checkpoint. Install AETV's 'train' "
                "extra, or select an exported .runtime.json model."
            ) from exc
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.backend = "torch"
        self.backend_version = torch.__version__
        self.cpu_threads: int | None = None
        if self.device.type == "cpu":
            configured_threads = os.environ.get("AETV_CPU_THREADS") or ("8" if mode == "AC16" else None)
            logical_threads = (
                int(configured_threads) if configured_threads else (os.cpu_count() or 1)
            )
            if logical_threads > 0 and torch.get_num_threads() != logical_threads:
                torch.set_num_threads(logical_threads)
            self.cpu_threads = torch.get_num_threads()
        self.checkpoint_path = resolve_checkpoint(
            checkpoint, mode=mode, allow_download=allow_download
        )
        payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        args = payload.get("args", {}) or {}
        arch = str(payload.get("architecture", ""))
        self.quadrf_h3 = arch == "quadrf-h3-250k-16fps-jscc"
        mode_name = mode or payload.get("mode") or args.get("mode") or ("Q250" if self.quadrf_h3 else DEFAULT_MODE)
        if mode_name not in AETV_MODES:
            raise ValueError(f"unknown AETV mode {mode_name!r}")
        self.mode: AETVModeSpec = AETV_MODES[mode_name]
        self.step = payload.get("step")
        self.args = args
        self._h3_video_onnx = None
        self.ac16 = arch == "ac16-asymmetric-context-v4"
        self.hf_h3_v2 = arch == "hf-sc22-h3-v2-tflow"
        self._onnx_recurrent = False
        self._onnx_dtype = np.float32
        self._tx_state = None
        self._rx_state = None
        self._hf_tflow_ext = None
        self._hf_tflow_refiner = None
        self._hf_tflow_prev_z = None
        self.inference_amp = (self.ac16 or self.quadrf_h3 or self.hf_h3_v2) and self.device.type == "cuda"
        if self.hf_h3_v2:
            if mode not in (None, "HF-SC22"):
                raise ValueError("HF-SC22 checkpoint conflicts with requested mode")
            from .v9_h3_v2 import AETVH3CodecV2
            from .h3_rx_flow import H3SDTurboTemporalRefiner, H3V2FlowExtractor

            self.mode = AETV_MODES["HF-SC22"]
            v2_cfg = dict(payload.get("v2_config") or {})
            self.model = AETVH3CodecV2(
                dec_lora_rank=int(v2_cfg.get("dec_lora_rank", 64)),
                full_encoder=bool(v2_cfg.get("full_encoder", True)),
                load_base_weights=True,
            )
            self.model.load_adapter_state_dict(payload["v2_state_dict"])
            self.model.h3.encoder.gradient_checkpointing = False
            self.model.h3.decoder.gradient_checkpointing = False
            if self.device.type == "cuda":
                self.model.to_device_preserving_bf16_base(self.device)
            else:
                self.model.to(self.device)
            self.model.eval()
            self._hf_tflow_ext = H3V2FlowExtractor(self.model)
            tflow_cfg = dict(payload.get("tflow_config") or {})
            self._hf_tflow_refiner = H3SDTurboTemporalRefiner(
                lora_rank=int(tflow_cfg.get("lora_rank", 32)),
                step_scale=float(tflow_cfg.get("step_scale", 0.35)),
            )
            if self.device.type == "cuda":
                self._hf_tflow_refiner.to_device_preserving_bf16_base(self.device)
            else:
                self._hf_tflow_refiner.to(self.device)
            self._hf_tflow_refiner.load_adapter_state_dict(payload["tflow_state_dict"])
            self._hf_tflow_refiner.eval()
            return
        if self.quadrf_h3:
            if mode not in (None, "Q250"):
                raise ValueError("QuadRF H3 checkpoint conflicts with requested mode")
            from .quadrf_h3_jscc import QuadRFH3Codec
            self.mode = AETV_MODES["Q250"]
            if payload.get("format") == "aetv-quadrf-h3-inference-v1":
                self.model = QuadRFH3Codec.load_inference_checkpoint(
                    self.checkpoint_path,
                    device=self.device,
                    compile_model=self.device.type == "cuda",
                    warmup=self.device.type == "cuda",
                )
            else:
                cfg = dict(payload.get("model_config") or {})
                self.model = QuadRFH3Codec(
                    enc_lora_rank=int(cfg.get("enc_lora_rank", 32)),
                    dec_lora_rank=int(cfg.get("dec_lora_rank", 16)),
                    tx_dim=int(cfg.get("tx_dim", 256)),
                    tx_depth=int(cfg.get("tx_depth", 4)),
                    rx_dim=int(cfg.get("rx_dim", 384)),
                    rx_depth=int(cfg.get("rx_depth", 8)),
                    refiner_channels=int(cfg.get("refiner_channels", 48)),
                    rope_ref=tuple(cfg.get("rope_ref", (9, 24, 24))),
                    height=int(cfg.get("height", 288)),
                    width=int(cfg.get("width", 512)),
                    aux_channels=int(cfg.get("aux_channels", 9)),
                    global_values=int(cfg.get("global_values", 48)),
                    spatial_power_alloc=bool(cfg.get("spatial_power_alloc", True)),
                    waveform_mode=str(cfg.get("waveform_mode", "dfts_ofdm")),
                ).to_device_preserving_bf16_base(self.device)
                state = payload.get("model_state_dict") or payload.get("model")
                if state is None:
                    raise KeyError(f"{self.checkpoint_path} has no model_state_dict")
                if bool(payload.get("adapter_only", True)):
                    self.model.load_adapter_state_dict(state)
                else:
                    self.model.load_state_dict(state, strict=True)
                self.model.eval()
                if self.device.type == "cuda":
                    self.model.optimize_for_inference(quantize="auto", compile_model=True, warmup=True)
            return
        if self.ac16:
            if mode not in (None, "AC16"):
                raise ValueError("AC16 checkpoint conflicts with requested mode")
            from .ac16 import AsymmetricContextCodecV4
            self.mode = AETV_MODES["AC16"]
            self.model = AsymmetricContextCodecV4(**payload["model_config"]).to(self.device)
        elif mode_name == "AC16":
            raise ValueError("AC16 requires its asymmetric-context-v4 checkpoint")
        else:
            self.model = AETVAutoencoder(
                mode=self.mode,
                width=int(args.get("model_width", 128)),
                latent_channels=int(args.get("latent_channels", 3)),
                compact=bool(args.get("compact", False)),
                causal=self.mode.causal,
            ).to(self.device)
        state = payload.get("model_state_dict") or payload.get("model")
        if state is None:
            raise KeyError(f"{self.checkpoint_path} has no model_state_dict")
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def reset_state(self) -> None:
        """Clear cross-GOP recurrent state on stream start or discontinuity."""
        self.reset_tx_state()
        self.reset_rx_state()

    def reset_tx_state(self) -> None:
        self._tx_state = None
        if getattr(self, "_h3_video_onnx", None) is not None:
            self._h3_video_onnx.reset_tx_state()

    def reset_rx_state(self) -> None:
        self._rx_state = None
        self._hf_tflow_prev_z = None
        if getattr(self, "_h3_video_onnx", None) is not None:
            self._h3_video_onnx.reset_rx_state()

    def encode_gop(self, frames: np.ndarray) -> np.ndarray:
        """Encode (T, H, W, 3) uint8 or float frames to a GOP latent vector."""
        if getattr(self, "_h3_video_onnx", None) is not None:
            arr = _validate_frames(frames, self.mode)
            if arr.dtype != np.uint8:
                arr = np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            return self._h3_video_onnx.encode_gop(arr)
        if self.backend == "onnxruntime":
            video = _to_nchw_numpy(frames, self.mode).astype(self._onnx_dtype, copy=False)
            if self._onnx_recurrent:
                if self._tx_state is None:
                    prev_frame = np.zeros((1, 3, 1, self.mode.height, self.mode.width), dtype=self._onnx_dtype)
                    has_state = np.zeros((1, 1), dtype=self._onnx_dtype)
                else:
                    prev_frame = self._tx_state
                    has_state = np.ones((1, 1), dtype=self._onnx_dtype)
                inputs = {"frames": video, "prev_frame": prev_frame, "has_state": has_state}
                latents, next_prev = self._encoder_session.run(None, inputs, self._run_options)
                self._tx_state = next_prev
                return np.asarray(latents[0], dtype=np.float32)
            return self._encoder_session.run(None, {"frames": video})[0][0]
        import torch

        video = _to_nchw(frames, self.mode).to(self.device)
        # This is the hot live path; the station model is never mutated.
        # inference_mode also removes autograd's view/version bookkeeping.
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.inference_amp):
            if self.quadrf_h3 or self.hf_h3_v2:
                latents, self._tx_state = self.model.encode_gop(video, tx_state=self._tx_state)
            elif self.ac16:
                latents = self.model.encode_gop(video)
            else:
                latents = self.model.encoder(video)
        return latents.squeeze(0).float().cpu().numpy()

    def decode_gop(
        self,
        latents: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Decode one GOP latent vector to (T, H, W, 3) uint8 frames."""
        if getattr(self, "_h3_video_onnx", None) is not None:
            return self._h3_video_onnx.decode_gop(latents, weights)
        if self.backend == "onnxruntime":
            z = np.asarray(latents, dtype=self._onnx_dtype)[None]
            w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=self._onnx_dtype)[None]
            if self._onnx_recurrent:
                lat_h = (self.mode.height + 15) // 16
                lat_w = self.mode.width // 16
                if self._rx_state is None:
                    prev_z0 = np.zeros((1, 24, lat_h, lat_w), dtype=self._onnx_dtype)
                    prev_z1 = np.zeros((1, 24, lat_h, lat_w), dtype=self._onnx_dtype)
                    prev_rgb = np.zeros((1, 3, 1, self.mode.height, self.mode.width), dtype=self._onnx_dtype)
                    prev_conf = np.zeros((1, 1), dtype=self._onnx_dtype)
                    has_state = np.zeros((1, 1), dtype=self._onnx_dtype)
                else:
                    prev_z0, prev_z1, prev_rgb, prev_conf = self._rx_state
                    has_state = np.ones((1, 1), dtype=self._onnx_dtype)
                inputs = {
                    "latents": np.ascontiguousarray(z), "weights": np.ascontiguousarray(w),
                    "prev_z0": prev_z0, "prev_z1": prev_z1, "prev_rgb": prev_rgb,
                    "prev_conf": prev_conf, "has_state": has_state,
                }
                recon, nz0, nz1, nrgb, nconf = self._decoder_session.run(None, inputs, self._run_options)
                if self.mode.name == "Q250" and not all(
                    np.isfinite(value).all() for value in (recon, nz0, nz1, nrgb, nconf)
                ):
                    self.reset_rx_state()
                    raise RuntimeError("Q250 inference returned non-finite video or decoder state")
                self._rx_state = (nz0, nz1, nrgb, nconf)
                return _to_uint8_numpy(np.asarray(recon[0], dtype=np.float32))
            recon = self._decoder_session.run(
                None, {"latents": np.ascontiguousarray(z), "weights": np.ascontiguousarray(w)}
            )[0][0]
            return _to_uint8_numpy(recon)
        import torch

        z = torch.from_numpy(np.asarray(latents, dtype=np.float32))[None].to(self.device)
        if weights is None:
            w = torch.ones_like(z)
        else:
            w = torch.from_numpy(np.asarray(weights, dtype=np.float32))[None].to(self.device)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.inference_amp):
            if self.hf_h3_v2:
                rb, self._rx_state, _, _ = self.model.decode_gop(z, w, rx_state=self._rx_state)
                wm, rf, vt = self._hf_tflow_ext.pop()
                _, recon, self._hf_tflow_prev_z = self._hf_tflow_refiner.refine_gop(
                    rb, wm, rf, vt, prev_z_ref=self._hf_tflow_prev_z
                )
            elif self.quadrf_h3:
                dt = torch.bfloat16 if self.inference_amp else torch.float32
                recon, self._rx_state, _, _ = self.model.decode_gop(z.to(dt), w.to(dt), rx_state=self._rx_state)
            elif self.ac16:
                recon, _ = self.model.decode_gop(z, w)
            else:
                recon = self.model.decoder(z, w, output_shape=(self.mode.gop_frames, self.mode.height, self.mode.width))
        return _to_uint8(recon.squeeze(0))

    def synchronize(self) -> None:
        """Wait for asynchronous backend work before timing an operation."""
        if self.backend == "torch" and self.device.type == "cuda":
            import torch

            torch.cuda.synchronize(self.device)


def _validate_frames(frames: np.ndarray, mode: AETVModeSpec) -> np.ndarray:
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"expected (T, H, W, 3) frames, got {array.shape}")
    if array.shape[0] != mode.gop_frames:
        raise ValueError(f"expected {mode.gop_frames} frames, got {array.shape[0]}")
    if array.shape[1:3] != (mode.height, mode.width):
        raise ValueError(
            f"expected {mode.width}x{mode.height} frames, got {array.shape[2]}x{array.shape[1]}"
        )
    return array


def _to_nchw_numpy(frames: np.ndarray, mode: AETVModeSpec) -> np.ndarray:
    array = _validate_frames(frames, mode)
    converted = np.ascontiguousarray(array, dtype=np.float32)
    if array.dtype == np.uint8:
        converted /= 255.0
    return np.ascontiguousarray(converted.transpose(3, 0, 1, 2)[None])


def _to_nchw(frames: np.ndarray, mode: AETVModeSpec):
    import torch

    array = _validate_frames(frames, mode)
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if tensor.dtype == torch.uint8:
        tensor = tensor.float().div_(255.0)
    else:
        tensor = tensor.float()
    return tensor.permute(3, 0, 1, 2).unsqueeze(0).contiguous()


def _to_uint8(clip: Any) -> np.ndarray:
    array = clip.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 3, 0).numpy()
    return np.rint(array * 255.0).astype(np.uint8)


def _to_uint8_numpy(clip: np.ndarray) -> np.ndarray:
    array = np.clip(clip, 0.0, 1.0).transpose(1, 2, 3, 0)
    return np.rint(array * 255.0).astype(np.uint8)
