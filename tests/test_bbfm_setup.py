import hashlib
from io import BytesIO
import json
from unittest.mock import Mock
import zipfile

import pytest

from aetv import bbfm_firmware as fw, bbfm_models as models


def model_download(monkeypatch, tmp_path, member="kvae-bbfm-onnx/encoder.onnx"):
    content = BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr(member, b"graph")
    data = content.getvalue()
    monkeypatch.setenv("AETV_MODEL_DIR", str(tmp_path))
    monkeypatch.setitem(models.BUNDLES, "kvae", ("model.zip", len(data), hashlib.sha256(data).hexdigest()))
    fetch = Mock(side_effect=lambda *a, **kw: BytesIO(data))
    monkeypatch.setattr(models.urllib.request, "urlopen", fetch)
    return fetch


def test_download_offline_and_repair(monkeypatch, tmp_path):
    get = model_download(monkeypatch, tmp_path)
    path = models.ensure_model("kvae")
    assert models.ensure_model("kvae") == path and get.call_count == 1
    (path / "encoder.onnx").unlink()
    assert (models.ensure_model("kvae") / "encoder.onnx").read_bytes() == b"graph"
    assert get.call_count == 2


@pytest.mark.parametrize("failure", ["truncated", "checksum", "cancelled", "traversal"])
def test_incomplete_download_never_installed(monkeypatch, tmp_path, failure):
    member = "kvae-bbfm-onnx/../../bad" if failure == "traversal" else "kvae-bbfm-onnx/model"
    get = model_download(monkeypatch, tmp_path, member)
    if failure in ("truncated", "checksum"):
        size = 3 if failure == "truncated" else models.BUNDLES["kvae"][1]
        get.side_effect = lambda *a, **kw: BytesIO(b"x" * size)
    with pytest.raises((ValueError, InterruptedError)):
        models.ensure_model("kvae", stopped=lambda: failure == "cancelled")
    assert not models.cache_path("kvae").exists()
    assert not (tmp_path / "bad").exists()


class RadioLink:
    def __init__(self):
        self.values = {"proto": "1", "board": "DM-32UV", "git": "7d7dc694", "codec": "dm32-048", "features": "FM"}
        self.uid = "01" * 12
        self.replies = {(3, b"\0"): b"\0\0\0\0\xffflash EF4018 cal factory rf A\n",
                        (0x20, bytes(3)): b"\x19\x48\0\0",
                        (0x1a, b"\0"): b"C7SB" + bytes(14), (9, b"\0"): bytes(5) + b"state=idle\n"}
        self.s = object()

    def version(self):
        return self.values

    def chip_uid(self):
        return self.uid

    def request(self, command, payload):
        return self.replies[command, payload]

    def close(self):
        pass


@pytest.fixture
def link(monkeypatch):
    radio = RadioLink()
    monkeypatch.setattr(fw.debuglink, "Link", lambda port: radio)
    return radio


@pytest.mark.parametrize("case", ["stock", "other", "codec", "setup", "chip", "stub", "busy", "uid"])
def test_refuses_ineligible_radio(link, case):
    if case == "stock":
        link.version = Mock(side_effect=fw.debuglink.LinkError("timeout"))
    elif case == "other":
        link.values["board"] = "DM-1801 Pro"
    elif case == "codec":
        link.values["codec"] = "dm32-unknown"
    elif case == "setup":
        link.replies[3, b"\0"] = link.replies[3, b"\0"].replace(b"rf A", b"rf B")
    elif case == "chip":
        link.replies[0x20, bytes(3)] = bytes(4)
    elif case == "stub":
        link.replies[0x1a, b"\0"] = b""
    elif case == "busy":
        link.replies[9, b"\0"] = bytes(5) + b"state=tx\n"
    else:
        link.uid = None
    with pytest.raises(ValueError):
        fw.check_radio("COM16")


def test_verified_release_image(tmp_path):
    assert len(fw.verified_image()) == 719336
    (tmp_path / (fw.IMAGE + ".bin")).write_bytes(b"incorrect image")
    (tmp_path / (fw.IMAGE + ".json")).write_bytes(json.dumps({}).encode())
    with pytest.raises(ValueError, match="SHA-256"):
        fw.verified_image(tmp_path)


def test_no_write_on_reconnect_or_already_patched(link, monkeypatch):
    writer = Mock()
    monkeypatch.setattr(fw.stubtool, "Radio", writer)
    previous = fw.check_radio("COM16")
    link.uid = "ab" * 12
    with pytest.raises(ValueError, match="changed"):
        fw.install(previous, print)
    link.values["features"] = ",".join(fw.FEATURES)
    current = fw.check_radio("COM16")
    assert fw.install(current, print) == current
    writer.assert_not_called()


@pytest.mark.parametrize("codec,expected", [("dm32-048", True), ("dm32-049", False)])
def test_pinned_image_written_and_reboot_verified(link, monkeypatch, codec, expected):
    writer = Mock()
    monkeypatch.setattr(fw.stubtool, "Radio", lambda port, log: writer)
    monkeypatch.setattr(fw.time, "sleep", lambda _: None)
    previous = fw.check_radio("COM16")
    writer.reset_chip.side_effect = lambda: link.values.update(git=fw.BUILD, codec=codec, features=",".join(fw.FEATURES))
    if expected:
        result = fw.install(previous, print)
        assert result.patched and result.git == fw.BUILD
    else:
        with pytest.raises(ValueError, match="verification failed"):
            fw.install(previous, print)
    writer.rfoundry_enter.assert_called_once_with(board="dm32")
    assert writer.write_image.call_args.args == (fw.verified_image(),)
