import time
from threading import Event

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from aetv import bbfm_station_gui as gui


@pytest.fixture
def station_window(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "QSettings", lambda *_: QSettings(str(tmp_path / "station.ini"), QSettings.IniFormat))
    window = gui.Window(overrides={"model_dir": str(tmp_path), "port": "test-cable", "frequency": "432.750"})
    window.show()
    app.processEvents()
    yield window
    window.close()
    wait_for(lambda: window.job is None)


def wait_for(check):
    until = time.monotonic() + 4
    while not check() and time.monotonic() < until:
        QTest.qWait(10)
    assert check()


def click(button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


@pytest.mark.parametrize("rx,cancel", [("dm32", False), ("dm32", True), ("rtl", False), ("rtl", True)])
def test_file_keyer_uses_selected_tx_and_returns_to_rx(station_window, monkeypatch, tmp_path, rx, cancel):
    window = station_window
    path = tmp_path / "announcement.mp4"
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    started, finish = Event(), Event()
    receivers, files = [], []

    class Bench:
        def listen(self, settings, stopped, notify, report):
            receivers.append(settings.rx_source)
            notify("Listening")
            while not stopped():
                time.sleep(.005)
            return iter(())

        def transmit_file(self, settings, selected, aborted, notify):
            files.append((settings.tx_source, settings.frequency_hz, selected))
            started.set()
            while not aborted() and not finish.is_set():
                time.sleep(.005)
            return 800

    window.station = Bench()
    window.rx_source.setCurrentIndex(window.rx_source.findData(rx))
    window.tx_frequency.setText("439.125")
    click(window.listen)
    wait_for(lambda: window.status.text() == "Listening")
    original = window.jobs["listen"]
    assert not window.send_file.isEnabled()
    click(window.choose_file)
    assert not started.is_set() and not original.stop.is_set()
    assert window.config.value("keyer_file") == str(path) and window.file_name.text() == path.name
    click(window.send_file)
    wait_for(started.is_set)
    assert files == [("dm32", 439125000, path)]
    assert window.send_file.text() == "Cancel file" and not window.talk.isEnabled()
    if rx == "rtl":
        assert window.jobs["listen"] is original and not original.stop.is_set()
    if cancel:
        click(window.send_file)
    else:
        finish.set()
    wait_for(lambda: set(window.jobs) == {"listen"} and window.status.text() == "Listening")
    assert receivers == ([rx, rx] if rx == "dm32" else [rx])
    assert window.send_file.text() == "Send file" and window.talk.isEnabled()


def test_cancel_file_during_rx_turnaround_never_opens_tx(station_window, tmp_path):
    window = station_window
    cleanup = Event()
    listens, sends = [], []

    class Bench:
        def listen(self, settings, stopped, notify, report):
            listens.append(True)
            notify("Listening")
            while not stopped():
                time.sleep(.005)
            cleanup.wait(2)
            return iter(())

        def transmit_file(self, *args):
            sends.append(True)
            return 0

    window.station = Bench()
    window._set_keyer_file(tmp_path / "sample.wav")
    click(window.listen)
    wait_for(lambda: window.status.text() == "Listening")
    click(window.send_file)
    assert window.next_action == "talk"
    click(window.send_file)
    cleanup.set()
    wait_for(lambda: len(listens) == 2)
    assert not sends and window.file_over is None


def test_bad_file_keeps_message_and_resumes_shared_receive(station_window, tmp_path):
    window = station_window
    class Bench:
        def listen(self, settings, stopped, notify, report):
            notify("Listening")
            while not stopped():
                time.sleep(.005)
            return iter(())

        def transmit_file(self, *args):
            raise gui.KeyerMediaError("No audio track")

    window.station = Bench()
    window._set_keyer_file(tmp_path / "silent.mp4")
    click(window.listen)
    wait_for(lambda: window.status.text() == "Listening")
    click(window.send_file)
    wait_for(lambda: window.error.isVisible() and window.status.text() == "Listening")
    assert window.error.text() == "No audio track" and window.send_file.isEnabled()


def test_cancel_inference_ignores_late_result(station_window):
    window = station_window
    started = Event()
    release = Event()

    class BlockingModel:
        def test(self, settings):
            started.set()
            release.wait(3)
            return "CUDAExecutionProvider"

    window.station = BlockingModel()
    window.tabs.setCurrentIndex(1)
    click(window.test)
    try:
        wait_for(started.is_set)
        assert not window.model_dir.isEnabled()
        window.tabs.setCurrentIndex(0)
        click(window.stop)
        assert window.status.text() == "Stopping…"
        assert not window.stop.isEnabled()
    finally:
        release.set()
    wait_for(lambda: window.job is None)
    assert window.status.text() == "Inference test stopped"
    assert window.model_dir.isEnabled()


def test_transmission_stop_clears_keyed_status(station_window):
    window = station_window
    window.latch.setChecked(True)

    class CableBench:
        def transmit(self, settings, released, aborted, notify):
            notify("Transmitting on DM32")
            while not aborted():
                time.sleep(.01)
            notify("Transmitting on DM32")
            return 8000

    window.station = CableBench()
    click(window.talk)
    wait_for(lambda: window.status.text() == "Transmitting on DM32")
    click(window.stop)
    wait_for(lambda: window.job is None)
    assert window.status.text() == "Transmission stopped"
    assert window.talk.text() == "Start talking"
    assert window.listen.isEnabled()


def test_finish_over_returns_to_previous_receiver(station_window):
    window = station_window
    window.latch.setChecked(True)
    visits = []

    class HalfDuplexBench:
        def listen(self, settings, stopped, notify, report):
            visits.append("filters bypassed")
            notify("Listening on DM32 discriminator")
            while not stopped():
                time.sleep(.01)
            visits.append("filters restored")
            return iter(())

        def transmit(self, settings, released, aborted, notify):
            visits.append("tx")
            notify("Transmitting on DM32")
            while not released() and not aborted():
                time.sleep(.01)
            return 8000

    window.station = HalfDuplexBench()
    click(window.listen)
    wait_for(lambda: window.status.text() == "Listening on DM32 discriminator")
    click(window.talk)
    wait_for(lambda: window.status.text() == "Transmitting on DM32")
    click(window.talk)
    assert window.talk.text() == "Finishing over…"
    wait_for(lambda: visits == ["filters bypassed", "filters restored", "tx", "filters bypassed"]
             and window.status.text() == "Listening on DM32 discriminator")
    click(window.stop)
    wait_for(lambda: window.job is None)
    assert window.status.text() == "Listening stopped"


def test_ptt_is_cancelled_if_dm32_receive_cleanup_fails(station_window):
    window = station_window
    window.latch.setChecked(True)
    transmitted = Event()

    class HalfDuplexBench:
        def listen(self, settings, stopped, notify, report):
            notify("Listening on DM32 discriminator · BK4819 filter bypass active")
            while not stopped():
                time.sleep(.01)
            raise OSError("DM32 RX filter restoration could not be confirmed")

        def transmit(self, *_args):
            transmitted.set()
            return 0

    window.station = HalfDuplexBench()
    click(window.listen)
    wait_for(lambda: "bypass active" in window.status.text())
    click(window.talk)
    wait_for(lambda: window.job is None and window.error.isVisible())
    assert not transmitted.is_set()
    assert window.status.text() == "Station needs attention"
    assert "restoration could not be confirmed" in window.error.text()
    assert window.talk.text() == "Start talking"


def test_rejects_out_of_range_frequency_without_starting_worker(station_window):
    window = station_window
    window.frequency.setText("1e1000000")
    click(window.talk)
    assert window.job is None
    assert "Enter the channel frequency in MHz" in window.error.text()


def test_dm32_listen_uses_selected_frequency(station_window):
    assert station_window._settings("listen").frequency_hz == 432_750_000
    station_window.frequency.clear()
    with pytest.raises(ValueError, match="frequency"):
        station_window._settings("listen")


@pytest.mark.parametrize("rx,tx", [("rtl", "dm32"), ("pluto", "dm32"), ("dm32", "pluto"), ("rtl", "pluto")])
def test_hold_ptt_keeps_independent_receiver_running(station_window, rx, tx):
    window = station_window
    visits = []

    class Bench:
        def listen(self, settings, stopped, notify, report):
            visits.append(("rx", settings.rx_source, settings.frequency_hz))
            notify("Listening")
            while not stopped():
                time.sleep(.005)
            visits.append("RX closed")
            return iter(())

        def transmit(self, settings, released, aborted, notify):
            visits.append(("tx", settings.tx_source, settings.frequency_hz))
            while not released() and not aborted():
                time.sleep(.005)
            visits.append("over")
            return 800

    window.station = Bench()
    window.rx_source.setCurrentIndex(window.rx_source.findData(rx))
    window.tx_source.setCurrentIndex(window.tx_source.findData(tx))
    window.tx_frequency.setText("439.125")
    click(window.listen)
    wait_for(lambda: window.status.text() == "Listening")
    receiver = window.jobs["listen"]
    QTest.mousePress(window.talk, Qt.MouseButton.LeftButton)
    wait_for(lambda: ("tx", tx, 439125000) in visits)
    assert window.jobs["listen"] is receiver and not receiver.stop.is_set()
    QTest.mouseRelease(window.talk, Qt.MouseButton.LeftButton)
    wait_for(lambda: set(window.jobs) == {"listen"})
    assert visits == [("rx", rx, 432750000), ("tx", tx, 439125000), "over"]
    click(window.stop)
    wait_for(lambda: window.job is None)
    assert visits[-1] == "RX closed"


def test_quick_release_during_handheld_turnaround_never_keys(station_window):
    window = station_window
    cleanup = Event()
    visits = []

    class Bench:
        def listen(self, settings, stopped, notify, report):
            visits.append("rx")
            notify("Listening")
            while not stopped():
                time.sleep(.005)
            cleanup.wait(2)
            return iter(())

        def transmit(self, *args):
            visits.append("tx")
            return 0

    window.station = Bench()
    click(window.listen)
    wait_for(lambda: window.status.text() == "Listening")
    click(window.talk)
    cleanup.set()
    wait_for(lambda: visits == ["rx", "rx"])
    click(window.stop)
    wait_for(lambda: window.job is None)



def test_rtl_only_station_disables_transmit_without_a_cable(station_window):
    window = station_window
    window.rx_source.setCurrentIndex(window.rx_source.findData("rtl"))
    window.port.setEditText("")
    assert window.listen.isEnabled()
    assert not window.talk.isEnabled()
    assert "programming cable" in window.guide.text()


def test_dm32_pilot_mmse_is_opt_in_and_saved(station_window):
    window = station_window
    assert not window._settings("listen").dm32_pilot_mmse
    assert window.dm32_pilot_mmse.isEnabled()
    window.dm32_pilot_mmse.setChecked(True)
    assert window._settings("listen").dm32_pilot_mmse
    window._save()
    window.dm32_pilot_mmse.setChecked(False)
    window._restore({})
    assert window.dm32_pilot_mmse.isChecked()
    window.mode.setCurrentIndex(window.mode.findData("rade"))
    assert not window.dm32_pilot_mmse.isEnabled()
