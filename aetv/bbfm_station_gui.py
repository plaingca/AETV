"""Desktop controls for AETV BBFM stations."""

import argparse
from decimal import Decimal, DecimalException
from pathlib import Path
from threading import Event

from PySide6.QtCore import QSettings, Qt, QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .bbfm_station import Station, StationSettings

MODES = {"kvae": "KVAE-Audio · High quality", "rade": "RADE BBFM · LMR60"}
COMPUTE = {"auto": "Automatic (GPU preferred)", "directml": "DirectML", "cuda": "CUDA", "cpu": "CPU"}
PROVIDER_NAMES = {
    "DmlExecutionProvider": "DirectML",
    "CUDAExecutionProvider": "NVIDIA CUDA",
    "CPUExecutionProvider": "CPU",
}
STYLE = """
QMainWindow, QWidget#station { background:#101924; color:#e4edf3; }
QLabel, QCheckBox { color:#e4edf3; }
QCheckBox:disabled { color:#798f9e; }
QLabel#title { font-size:30px; font-weight:700; }
QLabel#muted { color:#a3b6c7; }
QLabel#status { color:#86dfcd; font-size:18px; font-weight:600; }
QLabel#error { color:#ffc4a9; }
QFrame#panel { border:1px solid #314453; border-radius:8px; background:#172433; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    color:#eef6f8; background:#101924; border:1px solid #405668; border-radius:4px;
    padding:6px 8px; selection-background-color:#25746e;
}
QComboBox QAbstractItemView { background:#1b2b39; color:#edf5f8; selection-background-color:#25746e; }
QTabWidget::pane { border:0; }
QTabBar::tab { min-width:88px; padding:9px; color:#a3b6c7; border-bottom:2px solid transparent; }
QTabBar::tab:selected { color:#86dfcd; border-color:#48b5a5; }
QPushButton { padding:8px 14px; color:#edf5f8; background:#294053; border:1px solid #486075; border-radius:5px; }
QPushButton:hover { background:#35556b; }
QPushButton:disabled { color:#798f9e; background:#1d2c3b; border-color:#314453; }
QPushButton#listen:enabled { background:#14675e; border-color:#4cb09d; }
QPushButton#talk:enabled { background:#7d391f; border-color:#b6694d; }
"""


def _combo(options):
    combo = QComboBox()
    for value, label in options.items():
        combo.addItem(label, value)
    return combo


def _line(placeholder=""):
    widget = QLineEdit()
    widget.setPlaceholderText(placeholder)
    return widget


def _row(*widgets):
    line = QHBoxLayout()
    for widget in widgets:
        line.addWidget(widget)
    container = QWidget()
    container.setLayout(line)
    line.setContentsMargins(0, 0, 0, 0)
    return container


def _panel(parent):
    panel = QFrame()
    panel.setObjectName("panel")
    layout = QFormLayout(panel)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setVerticalSpacing(10)
    parent.addWidget(panel)
    return layout


class Job(QThread):
    status = Signal(str)
    stats = Signal(str)
    failed = Signal(str)

    def __init__(self, parent, station, action, settings):
        super().__init__(parent)
        self.station, self.action, self.settings = station, action, settings
        self.stop = Event()
        self.release = Event()
        self.rx_failed = False

    def run(self):
        try:
            if self.action == "listen":
                for _ in self.station.listen(self.settings, self.stop.is_set, self.status.emit, self.stats.emit):
                    pass
            elif self.action == "talk":
                count = self.station.transmit(self.settings, self.release.is_set, self.stop.is_set, self.status.emit)
                if not self.stop.is_set():
                    self.status.emit(f"Over complete · {count / 8000:.1f} s on the modem" if count else
                                     "Over ended · No audio sent")
            else:
                provider = self.station.test(self.settings)
                if not self.stop.is_set():
                    self.status.emit(f"Models ready · {PROVIDER_NAMES.get(provider, provider)}")
        except Exception as exc:
            self.rx_failed = self.action == "listen" and self.settings.rx_source == "dm32"
            if self.rx_failed or not self.stop.is_set():
                self.failed.emit(str(exc))


class Window(QMainWindow):
    def __init__(self, *, overrides=None):
        super().__init__()
        self.setWindowTitle("AETV BBFM Station")
        self.resize(672, 565)
        self.setMinimumSize(560, 510)
        self.station = Station()
        self.config = QSettings("AETV", "BBFM Station")
        self.job = None
        self.next_action = None
        self.return_to_rx = False
        self.closing = False
        self.talking = False

        root = QWidget(objectName="station")
        self.setCentralWidget(root)
        page = QVBoxLayout(root)
        page.setContentsMargins(24, 20, 24, 18)
        page.setSpacing(12)
        page.addWidget(QLabel("BBFM Station", objectName="title"))
        self.status = QLabel("Ready", objectName="status")
        self.status.setWordWrap(True)
        page.addWidget(self.status)
        self.tabs = QTabWidget()
        page.addWidget(self.tabs, 1)

        operating = QWidget()
        operating_layout = QVBoxLayout(operating)
        operating_layout.setContentsMargins(0, 12, 0, 0)
        operating_layout.setSpacing(10)
        self.tabs.addTab(operating, "Station")
        tuners = _panel(operating_layout)
        self.mode = _combo(MODES)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        tuners.addRow("Mode", self.mode)
        self.rx_source = _combo({"dm32": "DM32 programming cable", "rtl": "RTL-SDR"})
        self.rx_source.currentIndexChanged.connect(self._controls)
        tuners.addRow("Receive from", self.rx_source)
        self.frequency = _line("MHz")
        tuners.addRow("Frequency (MHz)", self.frequency)
        self.port = QComboBox(editable=True)
        self.port.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.refresh = QPushButton("Refresh")
        self.refresh.clicked.connect(lambda: self._devices())
        tuners.addRow("DM32 cable", _row(self.port, self.refresh))
        self.rtl_serial = _line("Index or serial")
        tuners.addRow("RTL device", self.rtl_serial)

        buttons = QHBoxLayout()
        self.listen = QPushButton("Start listening", objectName="listen")
        self.listen.clicked.connect(self._listen)
        self.talk = QPushButton("Start talking", objectName="talk")
        self.talk.clicked.connect(self._talk)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self._stop)
        for button in (self.listen, self.talk, self.stop):
            button.setMinimumHeight(48)
            buttons.addWidget(button)
        operating_layout.addLayout(buttons)
        self.guide = QLabel(
            "For TX, select the same wide FM simplex channel and lowest power on the DM32.",
            objectName="muted", wordWrap=True)
        operating_layout.addWidget(self.guide)
        operating_layout.addStretch()

        setup = QWidget()
        setup_layout = QVBoxLayout(setup)
        setup_layout.setContentsMargins(0, 12, 0, 0)
        setup_layout.setSpacing(9)
        self.tabs.addTab(setup, "Setup")
        models = _panel(setup_layout)
        self.model_dir = _line("Extracted model folder")
        self.choose = QPushButton("Browse…")
        self.choose.clicked.connect(self._choose_models)
        models.addRow("Models", _row(self.model_dir, self.choose))
        self.compute = _combo(COMPUTE)
        models.addRow("KVAE inference", self.compute)
        self.test = QPushButton("Test inference")
        self.test.clicked.connect(lambda: self._start("test"))
        models.addRow("", self.test)
        self.download = QLabel(
            '<a style="color:#86dfcd" href="https://github.com/plaingca/RadioFoundry/releases/tag/bbfm-station-preview">Model bundles and firmware</a>')
        self.download.setOpenExternalLinks(True)
        models.addRow("", self.download)

        devices = _panel(setup_layout)
        self.mic = QComboBox()
        self.speaker = QComboBox()
        devices.addRow("Microphone", self.mic)
        devices.addRow("Speakers", self.speaker)
        self.callsign = _line("Optional Morse identification")
        self.callsign.setMaxLength(12)
        devices.addRow("Call sign", self.callsign)
        self.radio_gain = QSpinBox(minimum=1, maximum=32)
        self.tx_peak = QSpinBox(minimum=1, maximum=32768)
        devices.addRow("DM32 RX gain / TX peak", _row(self.radio_gain, self.tx_peak))
        self.dm32_pilot_mmse = QCheckBox("Use pilot-based MMSE for KVAE")
        devices.addRow("DM32 RX equalizer", self.dm32_pilot_mmse)
        self.rtl_gain = QDoubleSpinBox(minimum=0., maximum=49.6, decimals=1, suffix=" dB")
        self.rtl_ppm = QDoubleSpinBox(minimum=-150., maximum=150., decimals=1, suffix=" ppm")
        devices.addRow("RTL gain / correction", _row(self.rtl_gain, self.rtl_ppm))
        setup_layout.addStretch()

        self.stats = QLabel("", objectName="muted")
        self.stats.setWordWrap(True)
        page.addWidget(self.stats)
        self.error = QLabel("", objectName="error", wordWrap=True)
        self.error.hide()
        page.addWidget(self.error)
        self.model_mode = None
        self._port_override, self._mic_device, self._speaker_device = "", None, None
        self.port.currentTextChanged.connect(self._controls)
        self._restore(overrides or {})
        self._devices(initial=True)
        self._mode_changed()
        self._controls()

    def _restore(self, overrides):
        for name, default in (("mode", "kvae"), ("rx_source", "dm32"), ("compute", "auto")):
            control = getattr(self, name)
            control.setCurrentIndex(max(0, control.findData(overrides.get(name, self.config.value(name, default)))))
        for name, default in (("frequency", ""), ("rtl_serial", "0"), ("callsign", "")):
            getattr(self, name).setText(str(overrides.get(name, self.config.value(name, default))))
        self._port_override = overrides.get("port", self.config.value("port", ""))
        self._mic_device = self.config.value("mic", None)
        self._speaker_device = self.config.value("speaker", None)
        for name, default, convert in (("radio_gain", 1, int), ("tx_peak", 25000, int),
                                       ("rtl_gain", 20., float), ("rtl_ppm", 0., float)):
            getattr(self, name).setValue(self.config.value(name, default, type=convert))
        self.dm32_pilot_mmse.setChecked(self.config.value("dm32_pilot_mmse", False, type=bool))
        if overrides.get("model_dir"):
            self.config.setValue(f'models/{self.mode.currentData()}', overrides["model_dir"])
            self.model_mode = None

    def _devices(self, *, initial=False):
        from serial.tools import list_ports

        current = self._port_override if initial else self.port.currentText().strip()
        self.port.clear()
        ports = sorted(port.device for port in list_ports.comports() if port.vid is not None)
        self.port.addItems(ports)
        if current:
            self.port.setEditText(current)
        elif len(ports) != 1:
            self.port.setCurrentIndex(-1)
        self.port.lineEdit().setPlaceholderText("Select or enter a serial port")
        audio_devices = ()
        try:
            import sounddevice as sd
            audio_devices = sd.query_devices()
        except (ImportError, OSError, RuntimeError):
            pass
        for control, kind, restored in ((self.mic, "input", self._mic_device),
                                        (self.speaker, "output", self._speaker_device)):
            value = restored if initial else control.currentData()
            control.clear()
            control.addItem("System default", None)
            for i, info in enumerate(audio_devices):
                if info[f"max_{kind}_channels"]:
                    control.addItem(info["name"], i)
            if value is not None:
                control.setCurrentIndex(max(0, control.findData(int(value))))

    def _mode_changed(self):
        if not hasattr(self, "model_dir"):
            return
        if self.model_mode:
            self.config.setValue(f"models/{self.model_mode}", self.model_dir.text().strip())
        self.model_mode = self.mode.currentData()
        folder = Path.cwd() / ("kvae-bbfm-onnx" if self.model_mode == "kvae" else "rade-lmr60")
        default = str(folder) if folder.is_dir() else ""
        self.model_dir.setText(self.config.value(f"models/{self.model_mode}", default))
        self._controls()

    def _choose_models(self):
        folder = QFileDialog.getExistingDirectory(self, "Select BBFM model folder", self.model_dir.text())
        if folder:
            self.model_dir.setText(folder)

    def _save(self):
        for name in ("mode", "rx_source", "compute", "mic", "speaker"):
            self.config.setValue(name, getattr(self, name).currentData())
        for name in ("frequency", "rtl_serial", "callsign"):
            self.config.setValue(name, getattr(self, name).text().strip())
        for name in ("radio_gain", "tx_peak", "rtl_gain", "rtl_ppm"):
            self.config.setValue(name, getattr(self, name).value())
        self.config.setValue("dm32_pilot_mmse", self.dm32_pilot_mmse.isChecked())
        self.config.setValue("port", self.port.currentText().strip())
        self.config.setValue(f"models/{self.model_mode}", self.model_dir.text().strip())

    def _settings(self, action):
        mhz = self.frequency.text().strip()
        hz = 0
        if action == "talk" or (action == "listen" and self.rx_source.currentData() == "rtl"):
            try:
                value = Decimal(mhz) * 1_000_000
                if not value.is_finite() or not 0 < value <= 1_000_000_000 or value != int(value):
                    raise ValueError
                hz = int(value)
            except (DecimalException, ValueError):
                raise ValueError("Enter the channel frequency in MHz, such as 432.750.") from None
        needs_cable = action == "talk" or (action == "listen" and self.rx_source.currentData() == "dm32")
        if needs_cable and not self.port.currentText().strip():
            raise ValueError("Select the DM32 programming cable.")
        if not self.model_dir.text().strip():
            raise ValueError("Select the extracted model folder in Setup.")
        return StationSettings(
            self.model_dir.text().strip(), self.compute.currentData(), self.mode.currentData(),
            self.rx_source.currentData(), self.port.currentText().strip(), hz,
            self.rtl_serial.text().strip() or "0", self.rtl_gain.value(), self.rtl_ppm.value(),
            self.radio_gain.value(), self.tx_peak.value(), self.callsign.text().strip(),
            self.mic.currentData(), self.speaker.currentData(),
            dm32_pilot_mmse=self.dm32_pilot_mmse.isChecked(),
        )

    def _controls(self):
        if not hasattr(self, "listen"):
            return
        busy = self.job is not None
        stopping = busy and self.job.stop.is_set()
        finishing = busy and self.job.release.is_set()
        action = self.job.action if busy else None
        pending_talk = action == "listen" and self.next_action == "talk"
        self.listen.setEnabled(not busy)
        have_cable = bool(self.port.currentText().strip())
        self.talk.setEnabled(have_cable and (not busy or pending_talk or
                             (action in ("listen", "talk") and not stopping and not finishing)))
        self.guide.setText(
            "For TX, select the same wide FM simplex channel and lowest power on the DM32."
            if have_cable else "Connect and select a DM32 programming cable to transmit."
        )
        self.stop.setEnabled(busy and not stopping)
        for control in (self.model_dir, self.choose, self.test, self.mic, self.speaker, self.callsign,
                        self.radio_gain, self.tx_peak, self.rtl_gain, self.rtl_ppm):
            control.setEnabled(not busy)
        self.compute.setEnabled(not busy and self.model_mode == "kvae")
        self.rtl_serial.setEnabled(not busy and self.rx_source.currentData() == "rtl")
        self.dm32_pilot_mmse.setEnabled(not busy and self.rx_source.currentData() == "dm32"
                                       and self.mode.currentData() == "kvae")
        for control in (self.mode, self.rx_source, self.port, self.frequency, self.refresh):
            control.setEnabled(not busy)
        self.talk.setText("Finishing over…" if finishing else
                          "Finish over" if self.talking else "Start talking")

    def _start(self, action):
        if self.job:
            return
        self.error.hide()
        self.stats.clear()
        try:
            settings = self._settings(action)
        except ValueError as exc:
            self._failed(str(exc))
            return
        self._save()
        self.job = Job(self, self.station, action, settings)
        queued = Qt.ConnectionType.QueuedConnection
        self.job.status.connect(self._show_status, queued)
        self.job.stats.connect(self.stats.setText, queued)
        self.job.failed.connect(self._failed, queued)
        self.job.finished.connect(self._finished, queued)
        self.job.start()
        self.status.setText("Preparing inference…")
        self._controls()

    def _listen(self):
        self._start("listen")

    def _talk(self):
        if self.talking:
            self.talking = False
            if self.job.action == "talk":
                self.job.release.set()
                self.status.setText("Finishing over…")
            else:
                self.next_action = "listen"
            self._controls()
            return
        try:
            self._settings("talk")
        except ValueError as exc:
            self._failed(str(exc))
            return
        self.talking = True
        if self.job and self.job.action == "listen":
            self.return_to_rx = True
            self.next_action = "talk"
            self.job.stop.set()
            self.status.setText("Switching to transmit…")
            self._controls()
        else:
            self.return_to_rx = False
            self._start("talk")

    def _stop(self):
        self.return_to_rx = self.talking = False
        self.next_action = None
        if self.job:
            self.job.stop.set()
            self.status.setText("Stopping…")
            self._controls()

    @Slot(str)
    def _show_status(self, text):
        if self.job and not self.job.stop.is_set():
            for key, label in PROVIDER_NAMES.items():
                text = text.replace(key, label)
            self.status.setText(text)

    @Slot(str)
    def _failed(self, message):
        self.status.setText("Station needs attention")
        self.error.setText(message)
        self.error.show()
        self.return_to_rx = False

    @Slot()
    def _finished(self):
        action = self.job.action
        stopped = self.job.stop.is_set()
        self.job.wait()
        rx_failed = self.job.rx_failed
        self.job.deleteLater()
        self.job = None
        if self.closing:
            self.close()
            return
        if action == "talk":
            self.talking = False
            if self.return_to_rx:
                self.next_action = "listen"
        if rx_failed:
            self.talking = self.return_to_rx = False
            self.next_action = None
        self.return_to_rx = False if action == "talk" else self.return_to_rx
        following = self.next_action
        self.next_action = None
        if following:
            self._start(following)
        elif stopped and not rx_failed:
            self.status.setText({"listen": "Listening stopped", "talk": "Transmission stopped",
                                 "test": "Inference test stopped"}[action])
        elif action == "listen" and not self.error.isVisible():
            self.status.setText("Listening stopped")
        self._controls()

    def closeEvent(self, event: QCloseEvent):
        self._save()
        if self.job:
            self.closing = True
            self._stop()
            event.ignore()
        else:
            event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="AETV BBFM Station")
    parser.add_argument("--model-dir")
    parser.add_argument("--port")
    parser.add_argument("--smoke", action="store_true", help="Create the window without opening radio or audio streams")
    args = parser.parse_args(argv)
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    overrides = {key: value for key, value in vars(args).items() if value and key != "smoke"}
    if args.smoke:
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    window = Window(overrides=overrides)
    window.show()
    if args.smoke:
        app.processEvents()
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
