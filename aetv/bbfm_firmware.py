"""Install the bench-tested DM32 application through RadioFoundry's own update interface."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import time

from ._radiofoundry import boards, debuglink, stubtool

BUILD = "13976f6c"
FEATURES = {"FM_SAMPLE_STREAM", "FM_RX_FILTER_BYPASS"}
IMAGE = "rfoundry-dm32-v26.12b1"
IMAGE_SHA = "db031b1826b27a6dab877e0c2473151a89f8c5298002ceaf002c6543692b84bb"
MANIFEST_SHA = "4297fae5a270d8c7036f9dd495d4b356e3c59e925817225bc08a6115c7a813bb"


def verified_image(folder=None):
    folder = folder or Path(boards.__file__).parent
    data = (folder / (IMAGE + ".bin")).read_bytes()
    manifest = (folder / (IMAGE + ".json")).read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA or hashlib.sha256(data).hexdigest() != IMAGE_SHA:
        raise ValueError("The bundled RadioFoundry image or manifest failed its SHA-256 check.")
    meta = json.loads(manifest)
    board = boards.BOARDS["dm32"]
    end = board.app_base + ((len(data) + 4095) // 4096) * 4096
    if (meta["board"] != board.id or meta["git"] != BUILD or not FEATURES <= set(meta["features"].split(","))
            or meta["codec"]["included"] or meta["image"]["size"] != len(data) or meta["image"]["sha256"] != IMAGE_SHA
            or end > board.codec.windows[0][0] or stubtool.image_board_check(data, board.id)):
        raise ValueError("The packaged image does not match the supported DM32 application layout.")
    return data


@dataclass(frozen=True)
class Identity:
    port: str
    uid: str
    git: str
    codec: str
    patched: bool

    @property
    def description(self):
        return f"DM-32UV · classic BK4819 · {self.port} · RadioFoundry {self.git} · codec {self.codec}"


@contextmanager
def _connection(port):
    if not port or port.lower().startswith("udp:") or "://" in port:
        raise ValueError("Select a local DM32 programming cable.")
    link = debuglink.Link(port)
    try:
        yield link
    finally:
        link.close()


def _classic_rf(link):
    first = 0
    while first < 255:
        page = link.request(3, bytes([first]))  # GET_DIAG
        if len(page) < 5:
            break
        for line in page[5:].decode("ascii", "replace").splitlines():
            if line.startswith("flash ") and line.endswith(" rf A"):
                return link.request(0x20, bytes(3)) == struct.pack("<I", 0x4819)
        if page[4] <= first:
            break
        first = page[4]
    return False


def _identify(link, port):
    try:
        version = link.version()
    except debuglink.LinkError as exc:
        raise ValueError(f"No running RadioFoundry firmware answered on {port}. Power on normally and check the cable.") from exc
    if version.get("board") != "DM-32UV" or version.get("proto") != "1":
        raise ValueError(f"Unsupported radio on {port}: {version.get('board', 'unknown')}.")
    git, codec = version.get("git", ""), version.get("codec", "")
    uid = link.chip_uid()
    if not re.fullmatch("[0-9a-f]{8}", git) or not uid or uid in ("00" * 12, "ff" * 12):
        raise ValueError("The radio did not report a usable RadioFoundry build and chip identity.")
    if not boards.BOARDS["dm32"].codec_present(codec):
        raise ValueError("The radio could not verify its installed DM32 voice codec.")
    if not _classic_rf(link):
        raise ValueError("This build requires the classic DM32 RF setup A with a BK4819.")
    stub = link.request(stubtool.DL_STUB, b"\0")
    if len(stub) < 18 or int.from_bytes(stub[:4], "little") != stubtool.STUB_MAGIC:
        raise ValueError("This RadioFoundry build does not offer the normal firmware update interface.")
    state = debuglink.parse_kv(link.request(9, b"\0")[5:].decode("ascii", "replace"))
    if state.get("state") != "idle":
        raise ValueError("The radio must be idle before checking or installing firmware.")
    return Identity(port, uid, git, codec, FEATURES <= set(version.get("features", "").split(",")))


def check_radio(port):
    verified_image()
    with _connection(port) as link:
        return _identify(link, port)


def install(expected, notify):
    data = verified_image()
    with _connection(expected.port) as link:
        current = _identify(link, expected.port)
        if current != expected:
            raise ValueError("The radio or its firmware changed. Check the connected radio again.")
        if current.patched:
            return current
        radio = stubtool.Radio(link.s, log=notify)
        notify("Entering RadioFoundry update mode…")
        radio.rfoundry_enter(board="dm32")
        radio.write_image(data, progress=lambda done, total: notify(f"Writing firmware · {done}/{total}"))
        radio.reset_chip()
    notify("Waiting for the DM32 to restart and verify its voice codec…")
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        time.sleep(1)
        try:
            with _connection(expected.port) as link:
                result = _identify(link, expected.port)
        except (ValueError, OSError, debuglink.LinkError):
            continue
        if result.uid != expected.uid or result.codec != expected.codec or result.git != BUILD or not result.patched:
            raise ValueError("Post-update verification failed. Check the radio identity, firmware and voice codec.")
        return result
    raise TimeoutError("The firmware write finished, but the restarted radio could not be verified. Check the cable and radio.")
