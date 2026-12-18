"""Transmit-panel preview routing."""

import threading
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

from aetv.config import AETV_MODES
from aetv.gui.rx_panel import ReceivePanel
from aetv.gui.tx_panel import TransmitPanel
from aetv.source import ScreenCaptureSpec
from aetv.source import ClipEdit
from aetv.settings import StationSettings, load_settings, save_settings
from aetv.station import RxState


class _Preview:
    def __init__(self):
        self.shown = []
        self.fps_values = []

    def set_rgb(self, frames, fps=None):
        self.shown.append(frames)
        self.fps_values.append(fps)


def _panel(*, emulating: bool, mode: str | None = None):
    settings = SimpleNamespace(tx_backend="audio")
    if mode is not None:
        settings.mode = mode
    return SimpleNamespace(
        transmitting=lambda: True,
        station=SimpleNamespace(settings=settings),
        cam_radio=SimpleNamespace(isChecked=lambda: True),
        emulating=lambda: emulating,
        preview=_Preview(),
    )


def test_webcam_loopback_keeps_source_preview_updating():
    panel = _panel(emulating=True)
    frames = np.zeros((12, 2, 3, 3), dtype=np.uint8)

    TransmitPanel._show_preview(panel, frames)

    assert panel.preview.shown == [frames]


def test_webcam_radio_transmit_keeps_source_preview_updating():
    panel = _panel(emulating=False, mode="HF-SC22")
    frames = np.zeros((4, 2, 3, 3), dtype=np.uint8)

    TransmitPanel._show_preview(panel, frames)

    assert panel.preview.shown == [frames]
    assert panel.preview.fps_values == [AETV_MODES["HF-SC22"].fps]


def test_poll_tx_camera_preview_tracks_newest_frame_and_respects_source():
    f1 = np.full((2, 3, 3), 10, dtype=np.uint8)
    f2 = np.full((2, 3, 3), 20, dtype=np.uint8)
    latest_values = [(1, f1), None, (2, f2)]
    calls = []

    def fake_latest(after_seq):
        calls.append(after_seq)
        return latest_values.pop(0)

    is_cam = [True]
    panel = SimpleNamespace(
        _webcam_tx_active=True,
        _tx_preview_seq=0,
        cam_radio=SimpleNamespace(isChecked=lambda: is_cam[0]),
        _camera_frames=SimpleNamespace(latest_frame=fake_latest),
        preview=_Preview(),
    )

    TransmitPanel._poll_tx_camera_preview(panel)
    TransmitPanel._poll_tx_camera_preview(panel)
    TransmitPanel._poll_tx_camera_preview(panel)
    assert calls == [0, 1, 1]
    assert panel.preview.shown == [f1, f2]
    assert panel._tx_preview_seq == 2

    is_cam[0] = False
    TransmitPanel._poll_tx_camera_preview(panel)
    assert calls == [0, 1, 1]


def test_show_preview_skips_stale_gop_while_tx_camera_timer_runs():
    frames = np.zeros((4, 2, 3, 3), dtype=np.uint8)
    is_cam = [True]
    panel = _panel(emulating=False, mode="HF-SC22")
    panel.cam_radio = SimpleNamespace(isChecked=lambda: is_cam[0])
    panel._tx_preview_timer = SimpleNamespace(isActive=lambda: True)

    TransmitPanel._show_preview(panel, frames)
    assert panel.preview.shown == []

    is_cam[0] = False
    TransmitPanel._show_preview(panel, frames)
    assert panel.preview.shown == [frames]
    assert panel.preview.fps_values == [AETV_MODES["HF-SC22"].fps]


def test_mode_selection_requests_reload_before_transmit():
    requested = []
    button = SimpleNamespace(setEnabled=lambda enabled: setattr(button, "enabled", enabled))
    status = SimpleNamespace(setText=lambda text: setattr(status, "text", text))
    panel = SimpleNamespace(
        station=SimpleNamespace(settings=SimpleNamespace(mode="V8")),
        mode=SimpleNamespace(currentData=lambda: "V7"),
        send_button=button,
        status=status,
        modeRequested=SimpleNamespace(emit=requested.append),
        _restart_preview=lambda _index: None,
    )

    TransmitPanel._on_mode_changed(panel, 1)

    assert panel.station.settings.mode == "V8"
    assert requested == ["V7"]
    assert not button.enabled
    assert status.text == "loading V7 model…"


def test_av_clip_editor_uses_v8_codec_mode(monkeypatch):
    opened = {}

    class Dialog:
        def __init__(self, path, mode, **_kwargs):
            opened["path"] = path
            opened["mode"] = mode

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr("aetv.gui.tx_panel.ClipEditorDialog", Dialog)
    panel = SimpleNamespace(
        mode=SimpleNamespace(currentData=lambda: "V8_AV"),
        station=SimpleNamespace(settings=SimpleNamespace(mode="V8")),
        status=SimpleNamespace(setText=lambda text: setattr(panel.status, "text", text)),
        gops=SimpleNamespace(value=lambda: 10),
        _selected_mode_name=lambda: "V8",
    )

    TransmitPanel._open_clip_editor(panel, 0, "program.mp4", None)

    assert opened == {"path": "program.mp4", "mode": AETV_MODES["V8"]}


def test_av_clip_preparation_uses_loaded_v8_codec(monkeypatch):
    started = []

    class Thread:
        def __init__(self, *, target, args, **_kwargs):
            self.target = target
            self.args = args

        def start(self):
            started.append(self.args)

    monkeypatch.setattr("aetv.gui.tx_panel.threading.Thread", Thread)
    cell = SimpleNamespace(set_progress=lambda value: setattr(cell, "progress", value))
    edit = SimpleNamespace()
    panel = SimpleNamespace(
        _clip_generation=0,
        _clip_tokens={},
        _selected_clip=3,
        _prepared_clips={3: object()},
        _clip_edits={3: edit},
        clip_grid=SimpleNamespace(cells=[None, None, None, cell]),
        station=SimpleNamespace(codec=SimpleNamespace(mode=SimpleNamespace(name="V8"))),
        _selected_mode_name=lambda: "V8",
        _prepare_clip_batch=lambda *_args: None,
    )
    panel._invalidate_clip_slots = lambda indices: TransmitPanel._invalidate_clip_slots(
        panel, indices
    )

    TransmitPanel._queue_clip_preparation(panel)

    assert cell.progress == 0.0
    assert started == [([(3, edit)], "V8", 1)]


def test_adding_clip_only_queues_changed_slot(monkeypatch):
    started = []

    class Thread:
        def __init__(self, *, target, args, **_kwargs):
            self.args = args

        def start(self):
            started.append(self.args)

    monkeypatch.setattr("aetv.gui.tx_panel.threading.Thread", Thread)
    existing = object()
    old_edit = SimpleNamespace(path="old.mp4")
    new_edit = SimpleNamespace(path="new.mp4")
    cells = [SimpleNamespace(set_progress=lambda value: None) for _ in range(4)]
    progress = []
    cells[3].set_progress = progress.append
    panel = SimpleNamespace(
        _clip_generation=7,
        _clip_tokens={0: 4},
        _selected_clip=0,
        _prepared_clips={0: existing},
        _clip_edits={0: old_edit, 3: new_edit},
        clip_grid=SimpleNamespace(cells=cells),
        station=SimpleNamespace(codec=SimpleNamespace(mode=SimpleNamespace(name="V8"))),
        _selected_mode_name=lambda: "V8",
        _prepare_clip_batch=lambda *_args: None,
    )
    panel._invalidate_clip_slots = lambda indices: TransmitPanel._invalidate_clip_slots(
        panel, indices
    )

    TransmitPanel._queue_clip_preparation(panel, [3])

    assert panel._prepared_clips == {0: existing}
    assert panel._selected_clip == 0
    assert panel._clip_tokens == {0: 4, 3: 8}
    assert progress == [0.0]
    assert started == [([(3, new_edit)], "V8", 8)]


def test_clip_bank_edits_and_removals_survive_restart_without_closing_app(tmp_path, monkeypatch):
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr("aetv.settings.settings_path", lambda: settings_file)
    edits = {0: ClipEdit("first.mp4", 2.0, 6.0, "fit"), 2: ClipEdit("second.mp4", 0.0, 3.0, "crop")}
    panel = SimpleNamespace(
        station=SimpleNamespace(settings=StationSettings(receive_dir=str(tmp_path))),
        _clip_edits=edits,
        clip_grid=SimpleNamespace(cells=[SimpleNamespace(path="first.mp4"), SimpleNamespace(path=""), SimpleNamespace(path="second.mp4")]),
    )
    TransmitPanel._save_clip_paths(panel)
    loaded = load_settings(settings_file)
    shown = {}
    restarted = SimpleNamespace(
        station=SimpleNamespace(settings=loaded), _clip_edits={},
        clip_grid=SimpleNamespace(cells=[None] * 3),
        _show_clip_edit=lambda index, edit: shown.update({index: edit}),
    )
    TransmitPanel._restore_clip_bank(restarted)
    assert restarted._clip_edits == edits and shown == edits

    # Removal must be saved immediately too, including an entirely empty bank.
    panel._clip_edits.clear()
    for cell in panel.clip_grid.cells:
        cell.path = ""
    TransmitPanel._save_clip_paths(panel)
    restarted.station.settings = load_settings(settings_file)
    restarted._clip_edits = {}
    TransmitPanel._restore_clip_bank(restarted)
    assert restarted._clip_edits == {}


def test_legacy_clip_paths_still_restore():
    shown = {}
    panel = SimpleNamespace(
        station=SimpleNamespace(settings=StationSettings(clip_paths=["old.mp4", "", "last.mp4"])),
        _clip_edits={}, clip_grid=SimpleNamespace(cells=[None] * 3),
        gops=SimpleNamespace(value=lambda: 5),
        _show_clip_edit=lambda index, edit: shown.update({index: edit}),
    )
    TransmitPanel._restore_clip_bank(panel)
    assert shown == {0: ClipEdit("old.mp4", 0.0, 5.0, "crop"), 2: ClipEdit("last.mp4", 0.0, 5.0, "crop")}


def test_failed_settings_replacement_keeps_last_saved_bank(tmp_path, monkeypatch):
    import pytest

    target = tmp_path / "settings.json"
    settings = StationSettings(receive_dir=str(tmp_path), clip_bank=[ClipEdit("saved.mp4", 1, 3).to_dict()])
    save_settings(settings, target)
    original = target.read_bytes()
    settings.clip_bank = []

    def interrupted(*_args):
        raise OSError("interrupted replacement")

    monkeypatch.setattr("aetv.settings.os.replace", interrupted)
    with pytest.raises(OSError):
        save_settings(settings, target)
    assert target.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_invalidated_batch_slot_does_not_cancel_other_slots():
    prepared_indices = []
    panel = SimpleNamespace(
        _clip_tokens={0: 2, 1: 1},
        engine=SimpleNamespace(
            prepare_clip=lambda path, *_args, **_kwargs: f"prepared:{path}"
        ),
        _clipProgress=SimpleNamespace(emit=lambda *_args: None),
        _clipReady=SimpleNamespace(
            emit=lambda index, _prepared, _generation: prepared_indices.append(index)
        ),
        _clipFailed=SimpleNamespace(emit=lambda *_args: None),
    )
    edits = [
        (0, SimpleNamespace(path="changed.mp4", duration_s=1, start_s=0, framing="crop")),
        (1, SimpleNamespace(path="keep.mp4", duration_s=1, start_s=0, framing="crop")),
    ]

    TransmitPanel._prepare_clip_batch(panel, edits, "V8", 1)

    assert prepared_indices == [1]


def test_live_source_selection_updates_during_transmit():
    screen = ScreenCaptureSpec("Monitor 1", (0, 0, 1920, 1080))
    panel = SimpleNamespace(
        cam_radio=SimpleNamespace(isChecked=lambda: False),
        screen_radio=SimpleNamespace(isChecked=lambda: True),
        screen_target=SimpleNamespace(currentData=lambda: screen),
        _live_source_lock=threading.Lock(),
        _active_live_source="webcam",
    )

    TransmitPanel._update_active_live_source(panel)

    assert panel._active_live_source == screen


def test_audio_level_update_routes_independent_channel_peaks():
    class Meter:
        def set_level(self, peak, clipping):
            self.reading = (peak, clipping)

    panel = SimpleNamespace(
        mic_meter=Meter(), clip_meter=Meter(), output_meter=Meter()
    )

    TransmitPanel._apply_audio_levels(
        panel,
        {
            "microphone_peak": 0.4,
            "microphone_clipping": False,
            "clip_peak": 1.1,
            "clip_clipping": True,
            "output_peak": 0.9,
            "output_clipping": False,
        },
    )

    assert panel.mic_meter.reading == (0.4, False)
    assert panel.clip_meter.reading == (1.1, True)
    assert panel.output_meter.reading == (0.9, False)


def test_receive_audio_level_update_routes_raw_and_filtered_radio_peaks():
    class Meter:
        def set_level(self, peak, clipping):
            self.reading = (peak, clipping)

    panel = SimpleNamespace(raw_input_meter=Meter(), from_radio_meter=Meter())

    ReceivePanel._apply_audio_levels(
        panel,
        {
            "raw_peak": 1.02,
            "raw_clipping": True,
            "filtered_peak": 0.75,
            "filtered_clipping": False,
        },
    )

    assert panel.raw_input_meter.reading == (1.02, True)
    assert panel.from_radio_meter.reading == (0.75, False)


def test_ten_gop_loopback_reaches_full_progress_and_is_recorded():
    class Preview:
        def enqueue_rgb(self, *_args, **_kwargs):
            pass

    class Progress:
        def setValue(self, value):
            self.value = value

    panel = SimpleNamespace(
        station=SimpleNamespace(
            settings=SimpleNamespace(gops=10, waveform_mode="video"),
            require_codec=lambda: SimpleNamespace(
                mode=SimpleNamespace(name="V8", fps=6, gop_frames=2)
            ),
        ),
        preview=Preview(),
        status=SimpleNamespace(setText=lambda _text: None),
        statusChanged=SimpleNamespace(emit=lambda _text: None),
        progress=Progress(),
        _emulated_video=None,
    )
    first = np.zeros((2, 2, 3, 3), dtype=np.uint8)
    last = np.ones((2, 2, 3, 3), dtype=np.uint8)

    ReceivePanel.show_emulated(panel, first, RxState(gops=1, message="1/10"))
    assert panel.progress.value == 10
    ReceivePanel.show_emulated(panel, last, RxState(gops=10, message="10/10"))

    assert panel.progress.value == 100
    assert np.array_equal(panel._emulated_video[:2], first)
    assert np.array_equal(panel._emulated_video[2:], last)


@pytest.mark.parametrize('complete_recording', [False, True])
def test_loopback_save_passes_recovered_audio_to_mp4_writer(complete_recording):
    captured = {}
    audio = np.ones(8000, dtype=np.float32)
    retained = np.ones((10, 2, 3, 3), dtype=np.uint8) if complete_recording else None

    class Engine:
        def save_video(self, video, **kwargs):
            captured["video"] = video
            captured.update(kwargs)
            return Path("loopback.mp4")

    panel = SimpleNamespace(
        _emulated_video=np.zeros((2, 2, 3, 3), dtype=np.uint8),
        station=SimpleNamespace(loopback_audio=audio, loopback_audio_rate=8000,
                                loopback_video=retained),
        engine=Engine(),
        status=SimpleNamespace(setText=lambda text: setattr(panel.status, "text", text)),
        logMessage=SimpleNamespace(emit=lambda _message: None),
    )

    ReceivePanel.save_current(panel)

    assert np.array_equal(captured["audio"], audio)
    assert captured["audio_rate"] == 8000
    assert captured['video'] is (retained if complete_recording else panel._emulated_video)
    assert panel.status.text == "saved loopback.mp4"


def test_open_saved_video_directory_uses_configured_receive_path(
    monkeypatch, tmp_path
):
    opened = []
    receive_dir = tmp_path / "received videos"
    panel = SimpleNamespace(
        station=SimpleNamespace(
            settings=SimpleNamespace(receive_path=lambda: receive_dir)
        ),
        status=SimpleNamespace(setText=lambda text: setattr(panel.status, "text", text)),
    )
    monkeypatch.setattr(
        "aetv.gui.rx_panel.open_directory",
        lambda path: opened.append(path.resolve()) or True,
    )

    ReceivePanel.open_saved_video_directory(panel)

    assert receive_dir.is_dir()
    assert opened == [receive_dir.resolve()]


def _qrl_panel(*, emulating=False, problems=()):
    started = []
    panel = SimpleNamespace(
        transmitting=lambda: False,
        _apply_panel_settings=lambda: None,
        emulating=lambda: emulating,
        station=SimpleNamespace(
            settings=SimpleNamespace(validate=lambda **_kwargs: list(problems)),
            codec=None,
        ),
        engine=SimpleNamespace(transmit_qrl=object()),
        status=SimpleNamespace(setText=lambda text: setattr(panel.status, "text", text)),
        _begin_transmit=lambda job, message: started.append((job, message)),
    )
    return panel, started


def test_qrl_starts_without_a_loaded_checkpoint():
    panel, started = _qrl_panel()

    TransmitPanel.send_qrl(panel)

    assert started == [(panel.engine.transmit_qrl, "preparing QRL?…")]


def test_qrl_is_refused_on_loopback_routes():
    panel, started = _qrl_panel(emulating=True)

    TransmitPanel.send_qrl(panel)

    assert started == []
    assert panel.status.text == "QRL? needs the Radio route"


def test_qrl_respects_radio_settings_validation():
    panel, started = _qrl_panel(problems=["callsign must be 1-8 characters from A-Z, 0-9, /"])

    TransmitPanel.send_qrl(panel)

    assert started == []
    assert panel.status.text.startswith("callsign")


def test_ac16_av_selection_uses_ac16_checkpoint_and_exposes_audio_controls():
    requested = []
    panel = SimpleNamespace(
        station=SimpleNamespace(settings=StationSettings(mode='AC16')),
        mode=SimpleNamespace(currentData=lambda: 'AC16_AV'),
        modeRequested=SimpleNamespace(emit=requested.append),
        _restart_preview=lambda _: None,
    )
    TransmitPanel._on_mode_changed(panel, 0)
    assert requested == ['AC16']
    assert TransmitPanel._selected_mode_name(panel) == 'AC16'
    assert panel.station.settings.waveform_mode == 'analog_av'
