"""Desktop controls for AETV BBFM stations."""

import argparse
from collections import deque
import sys
from decimal import Decimal, DecimalException
from pathlib import Path
from threading import Event

from PySide6.QtCore import QEvent, QSettings, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from . import bbfm_models
from .bbfm_station import KeyerMediaError, ReceiveMonitor, Station, StationSettings
from .gui.waterfall import Waterfall

MODES = {
    "kvae": "KVAE-Audio · High quality",
    "rade": "RADE BBFM · LMR60",
    "h3video": "H3 Video · 192×108 @ 4 fps",
}
COMPUTE = {"auto": "Automatic (GPU preferred)", "directml": "DirectML", "cuda": "CUDA", "cpu": "CPU"}
PROVIDER_NAMES = {
    "DmlExecutionProvider": "DirectML",
    "CUDAExecutionProvider": "NVIDIA CUDA",
    "CPUExecutionProvider": "CPU",
    "PyTorch CUDA (bf16)": "NVIDIA CUDA (bf16)",
    "PyTorch CPU": "CPU",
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


class VideoDisplay(QFrame):
    """Paced 4 fps 16:9 RGB frame viewer for H3 BBFM video."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setMinimumHeight(216)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.screen = QLabel("Waiting for H3 video (192×108 @ 4 fps)…", alignment=Qt.AlignmentFlag.AlignCenter)
        self.screen.setStyleSheet("background:#0b121a; color:#8ca3b5; border-radius:4px;")
        self.screen.setMinimumHeight(200)
        layout.addWidget(self.screen, 1)
        self._queue = deque(maxlen=16)
        self._current = None
        self._timer = QTimer(self, interval=250)
        self._timer.timeout.connect(self._tick)

    def clear(self):
        self._timer.stop()
        self._queue.clear()
        self._current = None
        self.screen.setPixmap(QPixmap())
        self.screen.setText("Waiting for H3 video (192×108 @ 4 fps)…")

    @Slot(object)
    def enqueue_gop(self, gop):
        if gop is None:
            return
        frames = gop if gop.ndim == 4 else gop[None]
        was_empty = not self._queue and not self._timer.isActive()
        for frame in frames:
            self._queue.append(frame)
        if was_empty and self._queue:
            self._tick()
            self._timer.start()
        elif not self._timer.isActive() and self._queue:
            self._timer.start()

    def _tick(self):
        if not self._queue:
            self._timer.stop()
            return
        frame = self._queue.popleft()
        h, w, _ = frame.shape
        img = QImage(frame.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._current = QPixmap.fromImage(img)
        self._render()

    def _render(self):
        if self._current is not None and not self._current.isNull():
            scaled = self._current.scaled(
                self.screen.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.screen.setText("")
            self.screen.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render()


class Job(QThread):
    status = Signal(str)
    stats = Signal(str)
    failed = Signal(str)
    frame_ready = Signal(object)

    def __init__(self, parent, station, action, settings, *, file_path=None):
        super().__init__(parent)
        self.station, self.action, self.settings = station, action, settings
        self.stop = Event()
        self.release = Event()
        self.rx_failed = False
        self.file_path = file_path
        self.media_failed = False

    def run(self):
        try:
            video_cb = {"on_frame": self.frame_ready.emit} if self.settings.mode == "h3video" else {}
            if self.action == "listen":
                for _ in self.station.listen(self.settings, self.stop.is_set, self.status.emit, self.stats.emit,
                                             **video_cb):
                    pass
            elif self.action == "talk":
                if self.file_path is None:
                    count = self.station.transmit(self.settings, self.release.is_set, self.stop.is_set,
                                                  self.status.emit, **video_cb)
                else:
                    count = self.station.transmit_file(self.settings, self.file_path, self.stop.is_set,
                                                       self.status.emit, **video_cb)
                if not self.stop.is_set():
                    noun = "video" if self.settings.mode == "h3video" else "audio"
                    self.status.emit(f"Over complete · {count / 8000:.1f} s on the modem" if count else
                                     f"Over ended · No {noun} sent")
            else:
                provider = self.station.test(self.settings)
                if not self.stop.is_set():
                    self.status.emit(f"Models ready · {PROVIDER_NAMES.get(provider, provider)}")
        except Exception as exc:
            self.media_failed = isinstance(exc, KeyerMediaError)
            self.rx_failed = self.action == "listen" and (self.settings.rx_source == "dm32"
                                                          or self.settings.rx_source == self.settings.tx_source)
            if self.rx_failed or not self.stop.is_set():
                self.failed.emit(str(exc))


class SetupJob(QThread):
    status = Signal(str)

    def __init__(self, parent, action, operation):
        super().__init__(parent)
        self.action, self.operation = action, operation
        self.cancel = Event()
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.operation(self.status.emit, self.cancel.is_set)
        except Exception as exc:
            self.error = str(exc)


class Window(QMainWindow):
    def __init__(self, *, overrides=None, auto_models=True):
        super().__init__()
        self.setWindowTitle("AETV BBFM Station")
        self.resize(760, 740)
        self.setMinimumSize(560, 510)
        self.station = Station()
        self.config = QSettings("AETV", "BBFM Station")
        self.jobs = {}
        self.setup_job = self.checked_radio = None
        self.auto_models = auto_models
        self.rx_status = ""
        self.space_held = False
        self._keyboard_ptt = False
        self.next_action = None
        self.return_to_rx = False
        self.closing = False
        self.talking = False
        self.file_over = None
        self.keyer_path = None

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
        self.rx_source = _combo({"dm32": "DM32 programming cable", "rtl": "RTL-SDR", "pluto": "PlutoSDR"})
        self.rx_source.currentIndexChanged.connect(self._controls)
        tuners.addRow("Receive from", self.rx_source)
        self.tx_source = _combo({"dm32": "DM32 programming cable", "pluto": "PlutoSDR"})
        self.tx_source.currentIndexChanged.connect(self._controls)
        tuners.addRow("Transmit with", self.tx_source)
        self.frequency = _line("MHz")
        tuners.addRow("RX frequency (MHz)", self.frequency)
        self.tx_frequency = _line("Use RX frequency")
        tuners.addRow("TX frequency (MHz)", self.tx_frequency)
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
        self.talk.pressed.connect(self._ptt_pressed)
        self.talk.released.connect(self._ptt_released)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self._stop)
        for button in (self.listen, self.talk, self.stop):
            button.setMinimumHeight(48)
            buttons.addWidget(button)
        operating_layout.addLayout(buttons)
        self.choose_file = QPushButton("Choose file…")
        self.choose_file.setToolTip("Choose an audio file or the audio track of a video.")
        self.choose_file.clicked.connect(self._choose_file)
        self.file_name = _line("Choose an audio or video file")
        self.file_name.setReadOnly(True)
        self.file_name.setAccessibleName("Voice keyer file")
        self.send_file = QPushButton("Send file")
        self.send_file.clicked.connect(self._key_file)
        self.keyer_label = QLabel("Voice keyer")
        operating_layout.addWidget(_row(self.keyer_label, self.file_name, self.choose_file, self.send_file))
        self.guide = QLabel(
            "The station tunes the DM32. Select wide FM simplex and the lowest power for TX.",
            objectName="muted", wordWrap=True)
        operating_layout.addWidget(self.guide)
        self.video_display = VideoDisplay()
        self.video_display.hide()
        operating_layout.addWidget(self.video_display)
        signal_line = QHBoxLayout()
        self.waterfall_label = QLabel()
        signal_line.addWidget(self.waterfall_label)
        signal_line.addStretch()
        self.level = QLabel("RSSI —")
        signal_line.addWidget(self.level)
        operating_layout.addLayout(signal_line)
        self.waterfall = Waterfall(fps=12)
        self.waterfall.set_audio_band(8000, 0, 4000)
        operating_layout.addWidget(self.waterfall, 1)
        self.meter_timer = QTimer(self, interval=250)
        self.meter_timer.timeout.connect(self._update_meter)

        setup = QWidget()
        setup_layout = QVBoxLayout(setup)
        setup_layout.setContentsMargins(0, 12, 0, 0)
        setup_layout.setSpacing(9)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(setup)
        self.tabs.addTab(scroll, "Setup")
        models = _panel(setup_layout)
        self.model_dir = _line("Extracted model folder")
        self.choose = QPushButton("Browse…")
        self.choose.clicked.connect(self._choose_models)
        models.addRow("Models", _row(self.model_dir, self.choose))
        self.h3_vae_dir = _line("Default H3-VisualVAE directory")
        self.choose_vae = QPushButton("Browse…")
        self.choose_vae.clicked.connect(self._choose_vae)
        models.addRow("H3-VisualVAE", _row(self.h3_vae_dir, self.choose_vae))
        compute = dict(COMPUTE)
        if getattr(sys, "frozen", False) and sys.platform == "win32":
            compute.pop("cuda")
        self.compute = _combo(compute)
        models.addRow("KVAE inference", self.compute)
        self.test = QPushButton("Test inference")
        self.test.clicked.connect(lambda: self._start("test"))
        models.addRow("", self.test)
        self.download = QPushButton("Get model from Hugging Face")
        self.download.clicked.connect(self._download_models)
        models.addRow("", self.download)

        radio = _panel(setup_layout)
        self.check_fw = QPushButton("Check connected DM32")
        self.install_fw = QPushButton("Install BBFM firmware…")
        self.check_fw.clicked.connect(self._check_radio)
        self.install_fw.clicked.connect(self._install_firmware)
        radio.addRow("RadioFoundry", _row(self.check_fw, self.install_fw))
        self.fw_status = QLabel("Select the DM32 cable on the Station tab.", wordWrap=True)
        radio.addRow("", self.fw_status)

        devices = _panel(setup_layout)
        self.mic = QComboBox()
        self.speaker = QComboBox()
        devices.addRow("Microphone", self.mic)
        devices.addRow("Speakers", self.speaker)
        self.camera_index = QSpinBox(minimum=0, maximum=16)
        devices.addRow("Camera index", self.camera_index)
        self.callsign = _line("Optional Morse identification")
        self.callsign.setMaxLength(12)
        devices.addRow("Call sign", self.callsign)
        self.radio_gain = QSpinBox(minimum=1, maximum=32)
        self.tx_peak = QSpinBox(minimum=1, maximum=32768)
        devices.addRow("DM32 RX gain / TX peak", _row(self.radio_gain, self.tx_peak))
        self.dm32_pilot_mmse = QCheckBox("Use pilot-based MMSE for KVAE / H3 Video")
        devices.addRow("DM32 RX equalizer", self.dm32_pilot_mmse)
        self.rtl_gain = QDoubleSpinBox(minimum=0., maximum=49.6, decimals=1, suffix=" dB")
        self.rtl_ppm = QDoubleSpinBox(minimum=-150., maximum=150., decimals=1, suffix=" ppm")
        devices.addRow("RTL gain / correction", _row(self.rtl_gain, self.rtl_ppm))
        self.pluto_uri = _line("ip:192.168.2.1")
        devices.addRow("Pluto URI", self.pluto_uri)
        self.pluto_rx_gain = QDoubleSpinBox(minimum=0., maximum=73., suffix=" dB")
        self.pluto_tx_gain = QDoubleSpinBox(minimum=-89.75, maximum=0., decimals=2, singleStep=.25, suffix=" dB")
        devices.addRow("Pluto RX / TX gain", _row(self.pluto_rx_gain, self.pluto_tx_gain))
        self.pluto_tx_correction = QSpinBox(minimum=-100000, maximum=100000, suffix=" Hz")
        devices.addRow("Pluto TX correction", self.pluto_tx_correction)
        self.latch = QCheckBox("Click once to talk, again to finish")
        self.latch.toggled.connect(self._controls)
        devices.addRow("Latched PTT", self.latch)
        setup_layout.addStretch()

        self.stats = QLabel("", objectName="muted")
        self.stats.setWordWrap(True)
        page.addWidget(self.stats)
        self.error = QLabel("", objectName="error", wordWrap=True)
        self.error.hide()
        page.addWidget(self.error)
        self.model_mode = None
        self._port_override, self._mic_device, self._speaker_device = "", None, None
        self.port.currentTextChanged.connect(self._port_changed)
        self._restore(overrides or {})
        self._devices(initial=True)
        self._mode_changed()
        self._controls()
        QApplication.instance().installEventFilter(self)

    def _restore(self, overrides):
        self._set_keyer_file(self.config.value("keyer_file", ""))
        for name, default in (("mode", "kvae"), ("rx_source", "dm32"), ("tx_source", "dm32"), ("compute", "auto")):
            control = getattr(self, name)
            control.setCurrentIndex(max(0, control.findData(overrides.get(name, self.config.value(name, default)))))
        for name, default in (("frequency", ""), ("tx_frequency", ""), ("rtl_serial", "0"), ("callsign", ""),
                              ("pluto_uri", "ip:192.168.2.1"), ("h3_vae_dir", "")):
            getattr(self, name).setText(str(overrides.get(name, self.config.value(name, default))))
        self._port_override = overrides.get("port", self.config.value("port", ""))
        self._mic_device = self.config.value("mic", None)
        self._speaker_device = self.config.value("speaker", None)
        for name, default, convert in (("radio_gain", 1, int), ("tx_peak", 25000, int),
                                       ("rtl_gain", 20., float), ("rtl_ppm", 0., float),
                                       ("pluto_rx_gain", 40., float), ("pluto_tx_gain", -65., float),
                                       ("pluto_tx_correction", 0, int), ("camera_index", 0, int)):
            getattr(self, name).setValue(self.config.value(name, default, type=convert))
        self.dm32_pilot_mmse.setChecked(self.config.value("dm32_pilot_mmse", False, type=bool))
        self.latch.setChecked(self.config.value("latch", False, type=bool))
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
        frozen = getattr(sys, "frozen", False)
        root = Path(sys.executable).resolve().parent if frozen else Path.cwd()
        folder = root / bbfm_models.folder_name(self.model_mode)
        saved = self.config.value(f"models/{self.model_mode}", "")
        if folder.is_dir() and (not saved or (frozen and not Path(saved).is_dir())):
            saved = str(folder)
        if self.model_mode == "h3video":
            if not saved:
                saved = bbfm_models.local_video_model_path()
            from .bbfm_video_onnx import is_video_onnx_bundle
            if not self.h3_vae_dir.text().strip() and not is_video_onnx_bundle(saved):
                default_vae = bbfm_models.local_video_vae_path()
                if default_vae:
                    self.h3_vae_dir.setText(default_vae)
        self.model_dir.setText(saved)
        self._controls()
        if self.auto_models and self.model_mode != "h3video":
            QTimer.singleShot(0, self._maybe_models)

    def _maybe_models(self):
        selected = self.model_dir.text().strip()
        if not self.closing and (not selected or not Path(selected).is_dir()
                                 or Path(selected) == bbfm_models.cache_path(self.model_mode)):
            self._download_models()

    def _download_models(self):
        mode = self.model_mode
        self._setup_task("models", lambda notify, stop: bbfm_models.ensure_model(mode, notify, stop))

    def _port_changed(self):
        self.checked_radio = None
        self.fw_status.setText("Check the radio on the selected cable.")
        self._controls()

    def _check_radio(self):
        from .bbfm_firmware import check_radio
        port = self.port.currentText().strip()
        self.checked_radio = None
        self.fw_status.setText(f"Checking RadioFoundry on {port}…")
        self._setup_task("probe", lambda notify, stop: check_radio(port))

    def _install_firmware(self):
        from .bbfm_firmware import BUILD, install
        radio = self.checked_radio
        if not radio or radio.patched or self.jobs or self.setup_job:
            return
        question = (f"{radio.description}\n\nInstall BBFM build {BUILD} and preserve the installed voice codec? "
                    "Keep the radio powered and its cable connected until verification finishes.")
        if QMessageBox.question(self, "Install DM32 firmware", question, defaultButton=QMessageBox.StandardButton.No
                                ) == QMessageBox.StandardButton.Yes:
            self.checked_radio = None
            self._setup_task("flash", lambda notify, stop: install(radio, notify))

    def _setup_task(self, action, operation):
        if self.jobs or self.setup_job or self.closing:
            return
        self.error.hide()
        self.status.setText({"probe": "Checking radio…", "flash": "Updating firmware…", "models": "Checking models…"}[action])
        self.setup_job = job = SetupJob(self, action, operation)
        job.status.connect(self.status.setText)
        job.finished.connect(self._setup_finished)
        self._controls()
        job.start()

    @Slot()
    def _setup_finished(self):
        job = self.setup_job
        job.wait()
        self.setup_job = None
        if job.error:
            self._failed(job.error)
            if job.action != "models":
                self.fw_status.setText(job.error)
        elif job.action == "models":
            self.model_dir.setText(str(job.result))
            self.status.setText(f"{self.model_mode.upper()} model ready")
        else:
            self.checked_radio = radio = job.result
            message = ("Firmware installed and verified" if job.action == "flash" else
                       "BBFM patch already installed" if radio.patched else "Compatible with the BBFM update")
            self.fw_status.setText(f"{message}\n{radio.description}")
            self.status.setText(message)
        job.deleteLater()
        self._controls()
        if self.closing:
            self.close()

    def _choose_models(self):
        title = "Select H3 Video ONNX bundle or checkpoint folder" if self.model_mode == "h3video" else "Select BBFM model folder"
        folder = QFileDialog.getExistingDirectory(self, title, self.model_dir.text())
        if folder:
            self.model_dir.setText(folder)
            self._controls()

    def _choose_vae(self):
        folder = QFileDialog.getExistingDirectory(self, "Select MiniMax H3-VisualVAE directory", self.h3_vae_dir.text())
        if folder:
            self.h3_vae_dir.setText(folder)

    def _set_keyer_file(self, path):
        self.keyer_path = Path(path) if path else None
        self.file_name.setText(self.keyer_path.name if self.keyer_path else "")
        self.file_name.setToolTip(str(self.keyer_path) if self.keyer_path else "")
        self._controls()

    def _choose_file(self):
        if self.mode.currentData() == "h3video":
            title = "Choose video file"
            filters = "Video files (*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.wmv);;All files (*)"
        else:
            title = "Choose voice keyer file"
            filters = ("Audio and video (*.wav *.flac *.mp3 *.ogg *.opus *.m4a *.aac *.aif *.aiff "
                       "*.mp4 *.mkv *.mov *.webm *.avi *.m4v *.wmv *.wma);;All files (*)")
        path, _ = QFileDialog.getOpenFileName(self, title, str(self.keyer_path or ""), filters)
        if path:
            self._set_keyer_file(path)
            self.config.setValue("keyer_file", path)

    def _key_file(self):
        if self.file_over is None:
            if self.keyer_path:
                self._begin_over(self.keyer_path)
            return
        tx = self.jobs.get("talk")
        if tx:
            tx.stop.set()
            self.status.setText("Cancelling file…")
        elif self.next_action == "talk":
            self.file_over = None
            self.next_action = "listen"
            self.return_to_rx = False
            self.status.setText("Returning to receive…")
        self._controls()

    def _save(self):
        for name in ("mode", "rx_source", "tx_source", "compute", "mic", "speaker"):
            self.config.setValue(name, getattr(self, name).currentData())
        for name in ("frequency", "tx_frequency", "rtl_serial", "callsign", "pluto_uri", "h3_vae_dir"):
            self.config.setValue(name, getattr(self, name).text().strip())
        for name in ("radio_gain", "tx_peak", "rtl_gain", "rtl_ppm", "pluto_rx_gain", "pluto_tx_gain",
                     "pluto_tx_correction", "camera_index"):
            self.config.setValue(name, getattr(self, name).value())
        self.config.setValue("dm32_pilot_mmse", self.dm32_pilot_mmse.isChecked())
        self.config.setValue("latch", self.latch.isChecked())
        self.config.setValue("port", self.port.currentText().strip())
        self.config.setValue(f"models/{self.model_mode}", self.model_dir.text().strip())

    def _settings(self, action):
        mhz = self.frequency.text().strip()
        if action == "talk":
            mhz = self.tx_frequency.text().strip() or mhz
        hz = 0
        if action in ("talk", "listen"):
            try:
                value = Decimal(mhz) * 1_000_000
                source = self.tx_source.currentData() if action == "talk" else self.rx_source.currentData()
                maximum = 6_000_000_000 if source == "pluto" else 1_000_000_000
                if not value.is_finite() or not 0 < value <= maximum or value != int(value):
                    raise ValueError
                hz = int(value)
            except (DecimalException, ValueError):
                raise ValueError("Enter the channel frequency in MHz, such as 432.750.") from None
        needs_cable = action in ("listen", "talk") and source == "dm32"
        if needs_cable and not self.port.currentText().strip():
            raise ValueError("Select the DM32 programming cable.")
        model_path = self.model_dir.text().strip()
        if not model_path:
            if self.mode.currentData() == "h3video":
                model_path = bbfm_models.local_video_model_path()
            if not model_path:
                raise ValueError(
                    "Select the H3 video checkpoint (.pt) in Setup."
                    if self.mode.currentData() == "h3video"
                    else "Select the extracted model folder in Setup."
                )
        return StationSettings(
            model_path, self.compute.currentData(), self.mode.currentData(),
            self.rx_source.currentData(), self.port.currentText().strip(), hz,
            self.rtl_serial.text().strip() or "0", self.rtl_gain.value(), self.rtl_ppm.value(),
            self.radio_gain.value(), self.tx_peak.value(), self.callsign.text().strip(),
            self.mic.currentData(), self.speaker.currentData(),
            dm32_pilot_mmse=self.dm32_pilot_mmse.isChecked(),
            tx_source=self.tx_source.currentData(), pluto_uri=self.pluto_uri.text().strip() or "ip:192.168.2.1",
            pluto_rx_gain=self.pluto_rx_gain.value(), pluto_tx_gain=self.pluto_tx_gain.value(),
            pluto_tx_correction=self.pluto_tx_correction.value(),
            h3_vae_dir=self.h3_vae_dir.text().strip(),
            camera_index=self.camera_index.value(),
        )

    @property
    def job(self):
        return self.jobs.get("talk") or self.jobs.get("listen") or self.jobs.get("test")

    def _independent(self):
        return self.rx_source.currentData() != self.tx_source.currentData()

    def _update_meter(self):
        if self.station.monitor is not None:
            self.level.setText(self.station.monitor.level)

    def _controls(self):
        if not hasattr(self, "_port_override"):
            return
        busy = bool(self.jobs or self.setup_job)
        tx = self.jobs.get("talk")
        finishing = tx is not None and tx.release.is_set()
        stopping = any(j.stop.is_set() for j in self.jobs.values())
        have_tx = self.tx_source.currentData() == "pluto" or bool(self.port.currentText().strip())
        self.waterfall_label.setText("FM baseband waterfall · 0–4 kHz" if self.rx_source.currentData() == "dm32"
                                     else "RF waterfall · 96 kHz span")
        self.listen.setEnabled(not busy)
        self.talk.setEnabled(not self.setup_job and self.file_over is None and have_tx and not self.closing and "test" not in self.jobs and not finishing
                             and (not stopping or self.next_action == "talk"))
        can_select_file = not self.closing and not self.talking and tx is None and self.file_over is None and not stopping
        self.choose_file.setEnabled(can_select_file)
        self.send_file.setText("Cancel file" if self.file_over is not None else "Send file")
        if self.file_over is not None:
            self.send_file.setEnabled(not self.closing and (self.next_action == "talk" or (tx is not None and not tx.stop.is_set())))
        else:
            self.send_file.setEnabled(can_select_file and self.keyer_path is not None and self.talk.isEnabled())
        self.stop.setEnabled(bool(self.jobs) and (not stopping or self.next_action is not None)
                             or bool(self.setup_job and self.setup_job.action == "models"))
        if not have_tx:
            guide = "Connect and select a DM32 programming cable to transmit."
        elif self._independent():
            guide = "Full duplex · Receive continues during transmit."
        else:
            guide = "Half duplex · Release PTT to return to listening."
        self.guide.setText(guide)
        for control in (self.mode, self.rx_source, self.tx_source, self.frequency, self.tx_frequency,
                        self.model_dir, self.choose, self.test, self.mic, self.speaker, self.callsign,
                        self.radio_gain, self.tx_peak, self.latch):
            control.setEnabled(not busy)
        is_video = self.mode.currentData() == "h3video"
        self.video_display.setVisible(is_video)
        self.keyer_label.setText("Video keyer" if is_video else "Voice keyer")
        self.choose_file.setToolTip(
            "Choose a video file to transmit." if is_video
            else "Choose an audio file or the audio track of a video."
        )
        self.file_name.setPlaceholderText("Choose a video file" if is_video else "Choose an audio or video file")
        from .bbfm_video_onnx import is_video_onnx_bundle
        uses_video_onnx = is_video and is_video_onnx_bundle(self.model_dir.text().strip())
        self.download.setEnabled(not busy and self.model_mode != "h3video")
        self.h3_vae_dir.setEnabled(not busy and is_video and not uses_video_onnx)
        self.choose_vae.setEnabled(not busy and is_video and not uses_video_onnx)
        self.camera_index.setEnabled(not busy and is_video)
        self.port.setEnabled(not busy)
        self.refresh.setEnabled(not busy)
        self.check_fw.setEnabled(not busy and bool(self.port.currentText().strip()))
        self.install_fw.setEnabled(not busy and bool(self.checked_radio and not self.checked_radio.patched))
        self.compute.setEnabled(not busy and self.model_mode in ("kvae", "h3video"))
        for control in (self.rtl_serial, self.rtl_gain, self.rtl_ppm):
            control.setEnabled(not busy and self.rx_source.currentData() == "rtl")
        self.pluto_uri.setEnabled(not busy and "pluto" in (self.rx_source.currentData(), self.tx_source.currentData()))
        self.pluto_rx_gain.setEnabled(not busy and self.rx_source.currentData() == "pluto")
        for control in (self.pluto_tx_gain, self.pluto_tx_correction):
            control.setEnabled(not busy and self.tx_source.currentData() == "pluto")
        self.dm32_pilot_mmse.setEnabled(not busy and self.rx_source.currentData() == "dm32"
                                       and self.mode.currentData() in ("kvae", "h3video"))
        if finishing:
            caption = "Finishing over…"
        elif is_video:
            if self.latch.isChecked():
                caption = "Stop camera" if self.talking else "Start camera"
            else:
                caption = "Release to finish" if self.talking else "Hold for camera"
        elif self.latch.isChecked():
            caption = "Finish over" if self.talking else "Start talking"
        else:
            caption = "Release to finish" if self.talking else "Hold to talk"
        self.talk.setText(caption)
        self.talk.setToolTip(
            "Hold Space for camera transmit. Release to finish the over."
            if is_video else "Hold Space to talk. Release to finish the over."
        )

    def _start(self, action, *, keep_error=False):
        if self.setup_job:
            return
        if self.jobs and not (action == "talk" and set(self.jobs) == {"listen"} and self._independent()):
            return
        if not keep_error:
            self.error.hide()
        try:
            settings = self._settings(action)
        except ValueError as exc:
            self._failed(str(exc))
            return
        if action == "listen":
            self.stats.clear()
            self.station.monitor = ReceiveMonitor(settings)
            self.waterfall.clear()
            self.waterfall.set_ring(self.station.monitor.ring)
            if settings.mode == "h3video":
                self.video_display.clear()
            self.level.setText("RSSI —")
            self.meter_timer.start()
            self.rx_status = "Preparing receiver…"
        self._save()
        job = Job(self, self.station, action, settings, file_path=self.file_over if action == "talk" else None)
        self.jobs[action] = job
        queued = Qt.ConnectionType.QueuedConnection
        job.status.connect(self._show_status, queued)
        job.stats.connect(self._show_stats, queued)
        job.failed.connect(self._failed, queued)
        job.finished.connect(self._finished, queued)
        if action in ("listen", "talk") and settings.mode == "h3video":
            job.frame_ready.connect(self.video_display.enqueue_gop, queued)
        self.status.setText("Preparing transmitter · RX active" if len(self.jobs) == 2 else "Preparing inference…")
        self._controls()
        job.start()

    def _listen(self):
        self._start("listen")

    def _ptt_pressed(self):
        if self.latch.isChecked() and self.talking:
            self._end_over()
        elif not self.talking:
            self._begin_over()

    def _ptt_released(self):
        if not self.latch.isChecked():
            self._end_over()

    def _begin_over(self, file_path=None):
        if self.talking or self.file_over is not None or "talk" in self.jobs or not self.talk.isEnabled():
            return
        try:
            self._settings("talk")
        except ValueError as exc:
            self._failed(str(exc))
            return
        self.talking = file_path is None
        self.file_over = file_path
        rx = self.jobs.get("listen")
        if rx and not self._independent():
            self.return_to_rx = True
            self.next_action = "talk"
            rx.stop.set()
            self.status.setText("Switching to transmit…")
            self._controls()
        else:
            self._start("talk")

    def _end_over(self):
        if not self.talking:
            return
        self.talking = False
        tx = self.jobs.get("talk")
        if tx:
            tx.release.set()
            self.status.setText("Finishing over…")
        elif self.next_action == "talk":
            self.next_action = "listen"
        self._controls()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.WindowDeactivate and watched is self:
            self.space_held = False
            if not self.latch.isChecked() or self._keyboard_ptt:
                self._end_over()
            self._keyboard_ptt = False
        if kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == Qt.Key.Key_Space:
            if self.space_held or (self.isActiveWindow() and self.tabs.currentIndex() == 0
                                  and not isinstance(QApplication.focusWidget(), (QLineEdit, QComboBox))
                                  and QApplication.focusWidget() not in (self.choose_file, self.send_file)
                                  and QApplication.activePopupWidget() is None):
                if not event.isAutoRepeat():
                    if kind == QEvent.Type.KeyPress:
                        self.space_held = True
                        self._keyboard_ptt = not self.talking
                        if self._keyboard_ptt:
                            self._begin_over()
                    elif self.space_held:
                        self.space_held = False
                        if self._keyboard_ptt:
                            self._end_over()
                        self._keyboard_ptt = False
                return True
        return super().eventFilter(watched, event)

    def _stop(self):
        if self.setup_job:
            if self.setup_job.action == "models":
                self.setup_job.cancel.set()
            return
        self.return_to_rx = self.talking = False
        self.next_action = None
        if "talk" not in self.jobs:
            self.file_over = None
        for job in self.jobs.values():
            job.stop.set()
        self.status.setText("Stopping…")
        self._controls()

    @Slot(str)
    def _show_stats(self, text):
        if self.sender() is self.jobs.get("listen"):
            self.stats.setText(text)

    @Slot(str)
    def _show_status(self, text):
        job = self.sender()
        if job not in self.jobs.values() or job.stop.is_set():
            return
        for key, label in PROVIDER_NAMES.items():
            text = text.replace(key, label)
        if job.action == "listen":
            self.rx_status = text
            if "talk" in self.jobs:
                return
        elif job.action == "talk" and "listen" in self.jobs:
            text += " · RX active"
        self.status.setText(text)

    @Slot(str)
    def _failed(self, message):
        self.status.setText("Station needs attention")
        self.error.setText(message)
        self.error.show()
        if not getattr(self.sender(), "media_failed", False):
            self.return_to_rx = False

    @Slot()
    def _finished(self):
        job = self.sender()
        if self.jobs.get(job.action) is not job:
            return
        action = job.action
        del self.jobs[action]
        job.wait()
        job.deleteLater()
        if action == "listen":
            self.meter_timer.stop()
            self.waterfall.set_ring(None)
            self.level.setText("RSSI —")
            if job.rx_failed:
                self.return_to_rx = False
                self.next_action = None
                if "talk" not in self.jobs:
                    self.talking = False
                    self.file_over = None
        elif action == "talk":
            self.talking = False
            self.file_over = None
            if self.return_to_rx:
                self.next_action = "listen"
            self.return_to_rx = False
        if self.closing:
            if not self.jobs:
                self.close()
            return
        following = self.next_action
        self.next_action = None
        if following:
            self._start(following, keep_error=job.media_failed)
        elif not self.error.isVisible():
            if "listen" in self.jobs:
                self.status.setText(self.rx_status)
            elif "talk" not in self.jobs and (job.stop.is_set() or action == "listen"):
                self.status.setText({"listen": "Listening stopped", "talk": "Transmission stopped",
                                     "test": "Inference test stopped"}[action])
        self._controls()


    def closeEvent(self, event: QCloseEvent):
        if self.setup_job:
            if self.setup_job.action == "flash":
                self.status.setText("Keep the station open until firmware verification finishes.")
            else:
                self.closing = True
                self.setup_job.cancel.set()
            event.ignore()
            return
        self._save()
        if self.job:
            self.closing = True
            self._stop()
            event.ignore()
        else:
            self.closing = True
            event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description="AETV BBFM Station")
    parser.add_argument("--model-dir")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--port")
    parser.add_argument("--smoke", action="store_true", help="Create the window without opening radio or audio streams")
    args = parser.parse_args(argv)
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    overrides = {key: value for key, value in vars(args).items() if value and key != "smoke"}
    if args.smoke:
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    window = Window(overrides=overrides, auto_models=not args.smoke)
    window.show()
    if args.smoke:
        app.processEvents()
        return 0
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
