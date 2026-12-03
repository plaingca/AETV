"""Shared GUI widgets: letterboxed video, PTT lamp, log, eliding labels."""

from __future__ import annotations

from collections import deque
import math
import time

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QLayout,
    QPlainTextEdit,
    QProgressBar,
    QSizePolicy,
    QScrollArea,
    QTabWidget,
    QWidget,
)

CANVAS = QColor("#202024")
CANVAS_TEXT = QColor("#888888")


class AdaptiveRow(QWidget):
    """Keep related controls together, wrapping rows at their natural widths."""

    def __init__(self, widgets: list[QWidget], parent=None):
        super().__init__(parent)
        self._widgets = widgets
        self._positions = None
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._arrange()

    def minimumSizeHint(self):  # noqa: N802
        size = self._grid.minimumSize()
        # The whole row must not force the containing window wider than the
        # desktop before resizeEvent has a chance to wrap its controls.
        return QSize(max(w.minimumSizeHint().width() for w in self._widgets), size.height())

    def sizeHint(self):  # noqa: N802
        return self._grid.sizeHint()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def _arrange(self) -> None:
        spacing = max(0, self._grid.horizontalSpacing())
        row, column, used = 0, 0, 0
        positions = []
        for widget in self._widgets:
            width = widget.sizeHint().expandedTo(widget.minimumSizeHint()).width()
            if column and used + spacing + width > self.width():
                row, column, used = row + 1, 0, 0
            positions.append((row, column))
            used += width + (spacing if column else 0)
            column += 1
        if positions == self._positions:
            return
        self._positions = positions
        for widget in self._widgets:
            self._grid.removeWidget(widget)
        for widget, (row, column) in zip(self._widgets, positions):
            self._grid.addWidget(widget, row, column)
        self.updateGeometry()


class ControlTabs(QTabWidget):
    """Scrollable setup pages; transport actions stay outside these tabs."""

    def __init__(self, parent=None, *, compact: bool = False):
        super().__init__(parent)
        self._compact = compact
        self.setMinimumHeight(self.fontMetrics().lineSpacing() * 2 + 36)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def add_controls(self, title: str, widget: QWidget) -> None:
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        widget.layout().setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        scroll.setWidget(widget)
        self.addTab(scroll, title)

    def sizeHint(self):  # noqa: N802
        if self._compact and self.currentWidget() is not None:
            height = self.currentWidget().widget().minimumSizeHint().height()
            return QSize(520, max(self.minimumHeight(), min(320,
                         height + self.tabBar().sizeHint().height() + 4)))
        # Extra desktop space is reserved for video rather than stretched forms.
        return QSize(520, self.fontMetrics().lineSpacing() * 12 + 60)


class AudioLevelMeter(QProgressBar):
    """Compact peak meter with a persistent, unambiguous clipping state."""

    FLOOR_DB = -60.0

    def __init__(self, channel: str, parent=None):
        super().__init__(parent)
        self.channel = channel
        self.setRange(0, 600)
        self.setTextVisible(True)
        self.setMinimumWidth(150)
        self.setToolTip(
            f"{channel} peak level; CLIP stays latched until monitoring restarts"
        )
        self.reset_level()

    def set_level(self, peak: float, clipping: bool = False) -> None:
        peak = max(0.0, float(peak))
        db = 20.0 * math.log10(peak) if peak > 0.0 else float("-inf")
        shown_db = max(self.FLOOR_DB, min(0.0, db))
        self.setValue(int(round((shown_db - self.FLOOR_DB) * 10.0)))
        self._clipped = self._clipped or bool(clipping)
        if self._clipped:
            color = "#d93025"
            text = f"CLIP · {db:.1f} dBFS" if math.isfinite(db) else "CLIP"
        elif db >= -6.0:
            color = "#e0a000"
            text = f"{db:.1f} dBFS"
        elif math.isfinite(db):
            color = "#2e9d50"
            text = f"{db:.1f} dBFS"
        else:
            color = "#687078"
            text = "−∞ dBFS"
        self.setFormat(text)
        self.setStyleSheet(
            "QProgressBar { text-align: center; } "
            f"QProgressBar::chunk {{ background-color: {color}; }}"
        )

    def reset_level(self) -> None:
        self._clipped = False
        self.set_level(0.0, False)


def blend_gop_boundary(
    previous: np.ndarray | None,
    frames: np.ndarray,
    transition_frames: int = 4,
) -> np.ndarray:
    """Fade an independently decoded GOP onto the previous final frame.

    Rather than duplicating or inserting pictures, apply the first-frame
    reconstruction offset to the beginning of the new GOP and taper it to
    zero.  Each new frame keeps its own motion, the stream stays at its native
    frame rate, and the one-second codec boundary becomes a short transition.
    """
    values = np.asarray(frames)
    if (
        previous is None
        or values.ndim != 4
        or values.shape[0] == 0
        or previous.shape != values.shape[1:]
        or transition_frames <= 0
    ):
        return values
    count = min(int(transition_frames), len(values))
    output = values.copy()
    correction = previous.astype(np.float32) - values[0].astype(np.float32)
    # Leave 20% of the new reconstruction visible on its first frame, then
    # smoothly remove the concealment over about one third of a second at 12 fps.
    weights = np.linspace(0.8, 0.0, count, endpoint=True, dtype=np.float32)
    for index, weight in enumerate(weights):
        blended = values[index].astype(np.float32) + weight * correction
        output[index] = np.clip(np.rint(blended), 0, 255).astype(values.dtype)
    return output


class ElidingLabel(QLabel):
    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._full = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text
        self._apply()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply()

    def _apply(self) -> None:
        metrics = self.fontMetrics()
        super().setText(metrics.elidedText(self._full, Qt.TextElideMode.ElideRight, max(1, self.width())))


class VideoView(QWidget):
    """Letterboxed RGB preview. Never rescales with a painter stretch of a tiny pixmap."""

    def __init__(self, placeholder: str = "No video", parent=None):
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap = QPixmap()
        self._frames = deque(maxlen=120)
        self._last_enqueued_frame: np.ndarray | None = None
        self._fps = 12.0
        self._playout_deadline: float | None = None
        self.health = dict(enqueued_frames=0, displayed_frames=0, trimmed_frames=0,
                           queue_high_water=0, empty_events=0, late_ticks=0, late_max_s=0.)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._advance_frame)
        self._prebuffer_timer = QTimer(self)
        self._prebuffer_timer.setSingleShot(True)
        self._prebuffer_timer.timeout.connect(self._start_playout)
        self.setMinimumSize(240, 135)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(False)

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def clear(self) -> None:
        self._timer.stop()
        self._prebuffer_timer.stop()
        self._playout_deadline = None
        self._frames.clear()
        self._last_enqueued_frame = None
        self._pixmap = QPixmap()
        self.update()

    def set_rgb(self, frames: np.ndarray, fps: float | None = None) -> None:
        self._prebuffer_timer.stop()
        if frames is None or frames.size == 0:
            self.clear()
            return
        if fps is not None and fps > 0:
            self._fps = float(fps)
        if frames.ndim == 4:
            # A GOP is a new presentation window. Do not let delayed GUI
            # paints turn into seconds of stale camera or receive playback.
            self._frames.clear()
            self._frames.extend(np.ascontiguousarray(frame).copy() for frame in frames)
            if not self._timer.isActive():
                self._start_playout()
            return
        # A live single-frame preview always supersedes queued GOP playback.
        self._timer.stop()
        self._playout_deadline = None
        self._frames.clear()
        self._show_frame(frames)

    def enqueue_rgb(
        self,
        frames: np.ndarray,
        *,
        fps: float,
        prebuffer_frames: int = 24,
        boundary_blend_frames: int = 0,
        max_queue_frames: int | None = None,
    ) -> None:
        """Queue decoded frames for clocked, jitter-buffered receive playout.

        Boundary concealment is opt-in. Cross-fading independent GOP renders
        hides a luminance jump but also creates the visible multi-frame smearing
        that makes motion look as though it leaked across codec boundaries.
        """
        if frames is None or frames.size == 0:
            return
        if fps > 0:
            self._fps = float(fps)
        values = frames if frames.ndim == 4 else frames[np.newaxis, ...]
        values = blend_gop_boundary(
            self._last_enqueued_frame,
            values,
            transition_frames=boundary_blend_frames,
        )
        self._last_enqueued_frame = np.ascontiguousarray(values[-1]).copy()
        incoming = [np.ascontiguousarray(frame).copy() for frame in values]
        self.health["enqueued_frames"] += len(incoming)
        if max_queue_frames is not None:
            queue_limit = max(len(incoming), int(max_queue_frames))
            stale = max(0, len(self._frames) + len(incoming) - queue_limit)
            for _ in range(min(stale, len(self._frames))):
                self._frames.popleft()
                self.health["trimmed_frames"] += 1
        self.health["trimmed_frames"] += max(0, len(self._frames) + len(incoming) - self._frames.maxlen)
        self._frames.extend(incoming)
        self.health["queue_high_water"] = max(self.health["queue_high_water"], len(self._frames))
        if self._timer.isActive():
            return
        # After startup or an underrun, hold the last picture until enough
        # decoded material is available to ride through the GUI's batched GOP
        # delivery. Playback itself remains locked to the advertised frame rate.
        if len(self._frames) < max(1, int(prebuffer_frames)):
            # A short transmission or final GOP after an underrun must still
            # play when no further GOP arrives to satisfy the prebuffer.
            if not self._prebuffer_timer.isActive():
                self._prebuffer_timer.start(
                    max(1, math.ceil(1000 * prebuffer_frames / self._fps))
                )
            return
        self._start_playout()

    def _start_playout(self) -> None:
        self._prebuffer_timer.stop()
        # Python 3.12 on Windows uses a coarse tick for time.monotonic().
        # Use the performance counter to decide when a display frame is late.
        self._playout_deadline = time.perf_counter()
        self._advance_frame()

    def _advance_frame(self) -> None:
        if not self._frames:
            if self._playout_deadline is not None:
                self.health["empty_events"] += 1
            self._timer.stop()
            self._playout_deadline = None
            return
        now = time.perf_counter()
        period = 1.0 / max(self._fps, 1e-6)
        if self._playout_deadline is not None:
            late = max(0., now - self._playout_deadline)
            skip = min(int(late / period), len(self._frames) - 1)
            for _ in range(skip):
                self._frames.popleft()
            if skip:
                self.health["trimmed_frames"] += skip
                self.health["late_ticks"] += 1
                self.health["late_max_s"] = max(self.health["late_max_s"], late)
                self._playout_deadline += skip * period
        self._show_frame(self._frames.popleft())
        self.health["displayed_frames"] += 1
        deadline = (
            self._playout_deadline + period
            if self._playout_deadline is not None
            else now + period
        )
        # Skip missed presentation instants instead of replaying old pictures
        # slowly after a blocked GUI. Ordinary sub-frame jitter keeps the
        # absolute clock, including fractional 6/12 fps timer intervals.
        if deadline <= now:
            self.health["late_ticks"] += 1
            self.health["late_max_s"] = max(self.health["late_max_s"], now - deadline)
            deadline = now + period
        self._playout_deadline = deadline
        self._timer.start(max(1, math.ceil(1000.0 * (deadline - now))))

    def _show_frame(self, frame: np.ndarray) -> None:
        if frame.ndim != 3 or frame.shape[2] != 3:
            return
        height, width = frame.shape[:2]
        rgb = np.ascontiguousarray(frame)
        image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), CANVAS)
        if self._pixmap.isNull():
            painter.setPen(CANVAS_TEXT)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return
        target = self.rect().adjusted(1, 1, -1, -1)
        scaled = self._pixmap.scaled(
            target.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        x = target.x() + (target.width() - scaled.width()) // 2
        y = target.y() + (target.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)


class PttLamp(QLabel):
    def __init__(self, parent=None):
        super().__init__("PTT idle", parent)
        self.set_keyed(False)

    def set_keyed(self, on: bool) -> None:
        if on:
            self.setText("  PTT  ")
            self.setStyleSheet(
                "QLabel { background: #b3261e; color: #ffffff; font-weight: 700; "
                "padding: 2px 10px; border-radius: 3px; }"
            )
        else:
            self.setText("PTT idle")
            self.setStyleSheet(
                "QLabel { background: transparent; color: palette(mid); padding: 2px 10px; }"
            )


class LogPane(QPlainTextEdit):
    _lineArrived = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lineArrived.connect(self._append_line, Qt.ConnectionType.QueuedConnection)
        self.setReadOnly(True)
        self.setMaximumBlockCount(2000)
        self.setPlaceholderText("Station log")
        metrics = self.fontMetrics()
        self.setMinimumHeight(metrics.lineSpacing() * 2 + 8)

    def append_line(self, text: str) -> None:
        """Accept logs from any thread; only the GUI thread may lay out text."""
        self._lineArrived.emit(text)

    @Slot(str)
    def _append_line(self, text: str) -> None:
        self.appendPlainText(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class HLine(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.HLine)
        self.setFrameShadow(QFrame.Shadow.Sunken)
