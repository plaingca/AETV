"""Interactive geographic KiwiSDR map picker and single-receiver tester."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import threading
import time
import urllib.request

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSplitter,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from aetv.kiwi import (
    KiwiReceiver,
    great_circle_km,
    load_all_receivers,
    check_receiver_connection,
)
from aetv.propagation import initial_bearing_deg
from aetv.settings import config_dir

_MAX_MERCATOR_LAT = 85.05112878
_EARTH_RADIUS_KM = 6371.0
_TILE_LAYERS: tuple[tuple[str, str | None], ...] = (
    # Primary: Esri World Dark Gray Base + Reference labels (no API key required; ArcGIS uses z/y/x).
    (
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    ),
    # Fallback: OpenStreetMap standard tiles.
    ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", None),
)
_USER_AGENT = "AETV/0.1 (amateur-radio KiwiSDR picker; https://github.com/plaingca/AETV)"

# Coarse continent outlines (lat, lon) rendered immediately behind or without tiles.
_WORLD_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    # North & Central America
    (
        (71.0, -156.0), (69.0, -138.0), (70.0, -120.0), (68.0, -95.0),
        (63.0, -90.0), (55.0, -82.0), (62.0, -75.0), (58.0, -64.0),
        (47.0, -53.0), (44.0, -66.0), (41.0, -70.0), (35.0, -76.0),
        (25.0, -80.0), (29.0, -85.0), (29.0, -95.0), (21.0, -97.0),
        (21.0, -87.0), (15.0, -84.0), (9.0, -78.0), (8.0, -82.0),
        (14.0, -92.0), (19.0, -104.0), (24.0, -110.0), (32.0, -117.0),
        (38.0, -123.0), (48.0, -124.5), (50.5, -127.5), (55.0, -133.0),
        (60.0, -149.0), (56.0, -158.0), (61.0, -166.0), (66.0, -166.0),
    ),
    # Greenland
    (
        (60.0, -44.0), (66.0, -37.0), (75.0, -20.0), (82.0, -30.0),
        (81.0, -55.0), (73.0, -56.0), (64.0, -52.0),
    ),
    # South America
    (
        (11.0, -74.0), (10.0, -62.0), (5.0, -52.0), (-2.0, -44.0),
        (-6.0, -35.0), (-15.0, -39.0), (-23.0, -43.0), (-34.0, -53.0),
        (-42.0, -64.0), (-54.0, -68.0), (-52.0, -74.0), (-41.0, -74.0),
        (-20.0, -70.0), (-12.0, -77.0), (-5.0, -81.0), (2.0, -78.0),
    ),
    # UK & Ireland
    (
        (50.2, -5.2), (51.5, 1.3), (55.5, -1.6), (58.5, -3.1),
        (58.0, -6.2), (54.0, -3.2),
    ),
    (
        (51.5, -10.0), (54.3, -9.8), (55.2, -6.2), (52.2, -6.4),
    ),
    # Continental Europe
    (
        (36.1, -5.6), (37.0, -9.0), (43.5, -9.2), (43.5, -1.8),
        (48.4, -4.7), (51.0, 2.0), (54.0, 8.5), (58.0, 8.0),
        (63.0, 5.5), (71.0, 26.0), (69.5, 31.0), (60.0, 30.0),
        (55.0, 21.0), (54.0, 14.0), (45.5, 29.0), (41.0, 29.0),
        (38.0, 24.0), (40.5, 18.0), (38.0, 15.5), (44.0, 9.5),
        (41.0, 2.0),
    ),
    # Africa
    (
        (35.8, -5.8), (37.0, 10.0), (31.5, 32.0), (22.0, 37.0),
        (12.0, 51.0), (2.0, 45.0), (-11.0, 40.5), (-26.0, 33.0),
        (-34.8, 20.0), (-22.0, 14.0), (-6.0, 12.0), (4.5, 9.0),
        (5.0, -8.0), (14.5, -17.5), (27.0, -13.5),
    ),
    # Madagascar
    (
        (-12.0, 49.3), (-16.0, 50.2), (-25.3, 47.0), (-25.0, 44.0), (-16.0, 44.5),
    ),
    # Eurasia / Asia
    (
        (41.0, 29.0), (36.5, 36.0), (31.0, 34.5), (28.0, 34.5),
        (13.0, 43.5), (22.0, 59.5), (25.0, 62.0), (23.0, 69.0),
        (8.0, 77.5), (21.5, 87.5), (16.5, 97.5), (2.0, 103.5),
        (13.5, 101.0), (10.0, 105.0), (21.0, 108.0), (31.0, 121.5),
        (39.0, 121.5), (35.0, 129.0), (43.0, 134.0), (54.0, 140.0),
        (61.0, 163.0), (66.0, 179.5), (71.0, 150.0), (74.0, 110.0),
        (73.0, 70.0), (69.0, 50.0), (69.0, 31.0), (59.5, 28.0),
        (47.0, 38.0), (43.5, 40.0),
    ),
    # Japan
    (
        (31.5, 130.5), (34.5, 137.0), (41.0, 141.5), (45.0, 144.0),
        (43.5, 140.0), (36.5, 136.5), (33.5, 130.0),
    ),
    # Australia & New Zealand
    (
        (-12.0, 131.0), (-11.0, 142.5), (-25.0, 153.2), (-37.5, 150.0),
        (-38.5, 141.0), (-34.0, 135.0), (-34.5, 115.0), (-22.0, 114.0),
        (-15.0, 125.0),
    ),
    (
        (-35.0, 173.0), (-38.0, 178.0), (-46.5, 168.0), (-44.0, 168.5), (-39.0, 174.0),
    ),
)


def latlon_to_mercator(lat: float, lon: float) -> tuple[float, float]:
    """Convert geographic (lat, lon) in degrees to normalized Web Mercator [0, 1]."""
    clamped_lat = max(-_MAX_MERCATOR_LAT, min(_MAX_MERCATOR_LAT, float(lat)))
    sin_lat = math.sin(math.radians(clamped_lat))
    x = ((float(lon) + 180.0) / 360.0) % 1.0
    if math.isclose(float(lon), 180.0) and x == 0.0:
        x = 1.0
    y = 0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)
    return x, max(0.0, min(1.0, y))


def mercator_to_latlon(x: float, y: float) -> tuple[float, float]:
    """Convert normalized Web Mercator [0, 1] back to (lat, lon) degrees."""
    lon = ((float(x) % 1.0) * 360.0) - 180.0
    clamped_y = max(0.0, min(1.0, float(y)))
    lat = math.degrees(2.0 * math.atan(math.exp(math.pi * (1.0 - 2.0 * clamped_y))) - math.pi / 2.0)
    return lat, lon


def _to_unit_vec(lat: float, lon: float) -> tuple[float, float, float]:
    p = math.radians(lat)
    l = math.radians(lon)
    cp = math.cos(p)
    return (cp * math.cos(l), cp * math.sin(l), math.sin(p))


def great_circle_points(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    steps: int = 48,
) -> list[list[tuple[float, float]]]:
    """Sample great-circle path segments, splitting at the +-180 deg meridian."""
    a = _to_unit_vec(lat1, lon1)
    b = _to_unit_vec(lat2, lon2)
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    omega = math.acos(dot)
    if omega < 1e-6:
        return [[(float(lat1), float(lon1)), (float(lat2), float(lon2))]]
    sin_omega = math.sin(omega)
    segments: list[list[tuple[float, float]]] = [[]]
    prev_lon = None
    for idx in range(steps + 1):
        t = idx / steps
        w1 = math.sin((1.0 - t) * omega) / sin_omega
        w2 = math.sin(t * omega) / sin_omega
        vx = w1 * a[0] + w2 * b[0]
        vy = w1 * a[1] + w2 * b[1]
        vz = w1 * a[2] + w2 * b[2]
        lat = math.degrees(math.atan2(vz, math.hypot(vx, vy)))
        lon = math.degrees(math.atan2(vy, vx))
        if prev_lon is not None and abs(lon - prev_lon) > 180.0:
            segments.append([])
        segments[-1].append((lat, lon))
        prev_lon = lon
    return [seg for seg in segments if len(seg) >= 2]


def range_ring_points(
    lat: float,
    lon: float,
    radius_km: float,
    steps: int = 72,
) -> list[tuple[float, float]]:
    """Sample a closed great-circle radius ring around (lat, lon)."""
    ang = float(radius_km) / _EARTH_RADIUS_KM
    p1 = math.radians(lat)
    l1 = math.radians(lon)
    sin_p1 = math.sin(p1)
    cos_p1 = math.cos(p1)
    sin_d = math.sin(ang)
    cos_d = math.cos(ang)
    points: list[tuple[float, float]] = []
    for idx in range(steps + 1):
        brng = 2.0 * math.pi * idx / steps
        p2 = math.asin(max(-1.0, min(1.0, sin_p1 * cos_d + cos_p1 * sin_d * math.cos(brng))))
        l2 = l1 + math.atan2(math.sin(brng) * sin_d * cos_p1, cos_d - sin_p1 * math.sin(p2))
        lon_deg = ((math.degrees(l2) + 180.0) % 360.0) - 180.0
        points.append((math.degrees(p2), lon_deg))
    return points


class _TileManager(QWidget):
    """Lightweight disk + memory Web Mercator PNG tile cache."""

    tileReady = Signal()

    def __init__(self, enabled: bool = True, parent=None):
        super().__init__(parent)
        self.hide()
        self.enabled = bool(enabled)
        self._cache_dir = Path(config_dir()) / "map_tiles_v2"
        self._pixmaps: OrderedDict[tuple[int, int, int], QPixmap] = OrderedDict()
        self._ready_images: dict[tuple[int, int, int], QImage] = {}
        self._pending: set[tuple[int, int, int]] = set()
        self._failed: dict[tuple[int, int, int], float] = {}
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=4, thread_name_prefix="kiwi-tile")
            if self.enabled
            else None
        )

    def get_tile(self, z: int, x: int, y: int) -> QPixmap | None:
        if not self.enabled:
            return None
        key = (z, x, y)
        with self._lock:
            pix = self._pixmaps.get(key)
            if pix is not None:
                self._pixmaps.move_to_end(key)
                return pix
            ready_img = self._ready_images.pop(key, None)
            if ready_img is not None:
                pix = QPixmap.fromImage(ready_img)
                if not pix.isNull():
                    self._store_pixmap_locked(key, pix)
                    return pix
            failed_at = self._failed.get(key)
            if failed_at is not None and (time.monotonic() - failed_at) < 45.0:
                return None
            if key in self._pending or self._pool is None:
                return None
            disk_path = self._cache_dir / f"{z}_{x}_{y}.png"
            if disk_path.is_file():
                loaded = QPixmap(str(disk_path))
                if not loaded.isNull():
                    self._store_pixmap_locked(key, loaded)
                    return loaded
            self._pending.add(key)
            self._pool.submit(self._fetch_worker, key, disk_path)
        return None

    def _store_pixmap_locked(self, key: tuple[int, int, int], pix: QPixmap) -> None:
        self._pixmaps[key] = pix
        self._pixmaps.move_to_end(key)
        while len(self._pixmaps) > 256:
            self._pixmaps.popitem(last=False)

    @staticmethod
    def _download_bytes(url: str) -> bytes | None:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    return resp.read()
        except Exception:
            return None
        return None

    def _fetch_worker(self, key: tuple[int, int, int], disk_path: Path) -> None:
        z, x, y = key
        image: QImage | None = None
        for base_tpl, overlay_tpl in _TILE_LAYERS:
            raw_base = self._download_bytes(base_tpl.format(z=z, x=x, y=y))
            if not raw_base:
                continue
            base_img = QImage.fromData(raw_base)
            if base_img.isNull():
                continue
            if overlay_tpl is not None:
                comp = base_img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
                raw_overlay = self._download_bytes(overlay_tpl.format(z=z, x=x, y=y))
                if raw_overlay:
                    overlay_img = QImage.fromData(raw_overlay)
                    if not overlay_img.isNull():
                        painter = QPainter(comp)
                        painter.drawImage(0, 0, overlay_img)
                        painter.end()
                image = comp
            else:
                image = base_img
            break
        if image is not None and not image.isNull():
            try:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(str(disk_path), "PNG")
            except Exception:
                pass
            with self._lock:
                self._pending.discard(key)
                self._failed.pop(key, None)
                self._ready_images[key] = image
            self.tileReady.emit()
            return
        with self._lock:
            self._pending.discard(key)
            self._failed[key] = time.monotonic()

    def shutdown(self) -> None:
        pool = self._pool
        self._pool = None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


class KiwiMapWidget(QWidget):
    """Zoomable, pannable dark-theme receiver map with TX QTH & skip paths."""

    receiverSelected = Signal(str)
    receiverActivated = Signal(str)

    def __init__(
        self,
        tx_lat: float,
        tx_lon: float,
        callsign: str = "TX",
        *,
        enable_tiles: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self.tx_lat = float(tx_lat)
        self.tx_lon = float(tx_lon)
        self.callsign = str(callsign or "TX")
        self._receivers: list[KiwiReceiver] = []
        self._selected_host: str = ""
        self._hovered_host: str = ""
        self._center_x, self._center_y = latlon_to_mercator(self.tx_lat, self.tx_lon)
        self._zoom = 4.2
        self._drag_origin: QPointF | None = None
        self._drag_center: tuple[float, float] = (self._center_x, self._center_y)
        self._dragging = False
        self.setMouseTracking(True)
        self.setMinimumSize(460, 360)
        self._tiles = _TileManager(enabled=enable_tiles, parent=self)
        self._tiles.tileReady.connect(self.update)

    def shutdown(self) -> None:
        self._tiles.shutdown()

    def set_receivers(self, receivers: list[KiwiReceiver]) -> None:
        self._receivers = list(receivers)
        if self._hovered_host and not any(r.host == self._hovered_host for r in self._receivers):
            self._hovered_host = ""
        self.update()

    def set_selected_host(self, host: str) -> None:
        self._selected_host = str(host or "")
        self.update()

    def center_on_qth(self) -> None:
        self._center_x, self._center_y = latlon_to_mercator(self.tx_lat, self.tx_lon)
        self._zoom = 4.5
        self.update()

    def show_world(self) -> None:
        self._center_x, self._center_y = 0.5, 0.45
        self._zoom = 1.6
        self.update()

    def zoom_by(self, delta: float, anchor: QPointF | None = None) -> None:
        old_zoom = self._zoom
        new_zoom = max(1.3, min(11.0, old_zoom + delta))
        if math.isclose(new_zoom, old_zoom):
            return
        if anchor is not None and self.width() > 0 and self.height() > 0:
            lat_a, lon_a = self.screen_to_latlon(anchor.x(), anchor.y())
            ax, ay = latlon_to_mercator(lat_a, lon_a)
            dx = ((ax - self._center_x + 0.5) % 1.0) - 0.5
            dy = ay - self._center_y
            scale = (2.0 ** old_zoom) / (2.0 ** new_zoom)
            self._center_x = (ax - dx * scale) % 1.0
            self._center_y = max(0.05, min(0.95, ay - dy * scale))
        self._zoom = new_zoom
        self.update()

    def _world_px(self) -> float:
        return 256.0 * (2.0 ** self._zoom)

    def latlon_to_screen(self, lat: float, lon: float) -> tuple[float, float]:
        x, y = latlon_to_mercator(lat, lon)
        dx = ((x - self._center_x + 0.5) % 1.0) - 0.5
        dy = y - self._center_y
        world = self._world_px()
        return (self.width() * 0.5 + dx * world, self.height() * 0.5 + dy * world)

    def screen_to_latlon(self, px: float, py: float) -> tuple[float, float]:
        world = self._world_px()
        x = (self._center_x + (float(px) - self.width() * 0.5) / world) % 1.0
        y = max(0.0, min(1.0, self._center_y + (float(py) - self.height() * 0.5) / world))
        return mercator_to_latlon(x, y)

    @staticmethod
    def _pin_priority(receiver: KiwiReceiver) -> int:
        if receiver.usable and not receiver.is_proxy:
            return 4
        if receiver.usable:
            return 3
        if receiver.offline == "no" and (receiver.ext_api is None or receiver.ext_api > 0):
            return 2
        return 1

    def pin_at(self, pos: QPointF) -> KiwiReceiver | None:
        best: tuple[int, float, KiwiReceiver] | None = None
        for receiver in self._receivers:
            sx, sy = self.latlon_to_screen(receiver.lat, receiver.lon)
            dist = math.hypot(pos.x() - sx, pos.y() - sy)
            if dist <= 11.0:
                prio = self._pin_priority(receiver)
                if receiver.host == self._selected_host:
                    prio += 10
                cand = (prio, -dist)
                if best is None or cand > (best[0], best[1]):
                    best = (prio, -dist, receiver)
        return best[2] if best is not None else None

    def _draw_tiles(self, painter: QPainter, world: float) -> bool:
        if not self._tiles.enabled:
            return False
        tile_z = max(1, min(11, int(math.floor(self._zoom))))
        n_tiles = 1 << tile_z
        tile_px = world / n_tiles
        half_w = self.width() * 0.5
        half_h = self.height() * 0.5
        x0 = self._center_x - half_w / world
        x1 = self._center_x + half_w / world
        y0 = max(0.0, self._center_y - half_h / world)
        y1 = min(0.999999, self._center_y + half_h / world)
        tx_min = math.floor(x0 * n_tiles)
        tx_max = math.floor(x1 * n_tiles)
        ty_min = max(0, math.floor(y0 * n_tiles))
        ty_max = min(n_tiles - 1, math.floor(y1 * n_tiles))
        any_tile = False
        for tx in range(tx_min, tx_max + 1):
            wrapped_tx = tx % n_tiles
            px = half_w + (tx / n_tiles - self._center_x) * world
            for ty in range(ty_min, ty_max + 1):
                py = half_h + (ty / n_tiles - self._center_y) * world
                pix = self._tiles.get_tile(tile_z, wrapped_tx, ty)
                if pix is not None:
                    any_tile = True
                    painter.drawPixmap(QRectF(px, py, tile_px + 0.7, tile_px + 0.7), pix, QRectF(pix.rect()))
        return any_tile

    def _draw_fallback_world(self, painter: QPainter, world: float) -> None:
        # Graticule
        painter.setPen(QPen(QColor("#1c2735"), 1.0))
        for lon in range(-150, 181, 30):
            x, _ = self.latlon_to_screen(0.0, float(lon))
            if 0 <= x <= self.width():
                painter.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        for lat in range(-60, 61, 30):
            _, y = self.latlon_to_screen(float(lat), self.tx_lon)
            if 0 <= y <= self.height():
                painter.drawLine(QPointF(0, y), QPointF(self.width(), y))

        painter.setBrush(QColor("#1c2836"))
        painter.setPen(QPen(QColor("#33475c"), 1.1))
        for poly in _WORLD_POLYGONS:
            pts = [self.latlon_to_screen(lat, lon) for lat, lon in poly]
            if any(
                abs(pts[i][0] - pts[i - 1][0]) > world * 0.45
                for i in range(len(pts))
            ):
                continue
            painter.drawPolygon(QPolygonF([QPointF(px, py) for px, py in pts]))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#101720"))
        world = self._world_px()
        tiles_ok = self._draw_tiles(painter, world)
        if not tiles_ok:
            self._draw_fallback_world(painter, world)

        # Range rings around TX QTH
        ring_pen = QPen(QColor(130, 175, 220, 75), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(ring_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        small_font = QFont(painter.font())
        small_font.setPointSize(max(7, small_font.pointSize() - 1))
        painter.setFont(small_font)
        for radius_km in (500, 1000, 2000):
            pts = [self.latlon_to_screen(lat, lon) for lat, lon in range_ring_points(self.tx_lat, self.tx_lon, radius_km)]
            path = QPainterPath()
            for idx, (px, py) in enumerate(pts):
                if idx == 0 or abs(px - pts[idx - 1][0]) > world * 0.4:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            painter.drawPath(path)
            rx, ry = self.latlon_to_screen(
                min(84.0, self.tx_lat + radius_km / 111.0), self.tx_lon
            )
            if 10 <= rx <= self.width() - 50 and 12 <= ry <= self.height() - 12:
                painter.drawText(QPointF(rx + 4, ry + 4), f"{radius_km} km")

        # Great-circle path to active/hovered receiver
        focus_host = self._hovered_host or self._selected_host
        focus = next((r for r in self._receivers if r.host == focus_host), None)
        if focus is not None:
            arc_pen = QPen(QColor("#f5c542"), 1.8)
            painter.setPen(arc_pen)
            for seg in great_circle_points(self.tx_lat, self.tx_lon, focus.lat, focus.lon):
                seg_pts = [self.latlon_to_screen(lat, lon) for lat, lon in seg]
                path = QPainterPath()
                for idx, (px, py) in enumerate(seg_pts):
                    if idx == 0 or abs(px - seg_pts[idx - 1][0]) > world * 0.4:
                        path.moveTo(px, py)
                    else:
                        path.lineTo(px, py)
                painter.drawPath(path)

        # Draw receiver pins ordered by priority so direct/usable pins sit on top
        ordered = sorted(
            self._receivers,
            key=lambda r: (
                r.host == self._selected_host,
                r.host == self._hovered_host,
                self._pin_priority(r),
            ),
        )
        for receiver in ordered:
            sx, sy = self.latlon_to_screen(receiver.lat, receiver.lon)
            if not (-20 <= sx <= self.width() + 20 and -20 <= sy <= self.height() + 20):
                continue
            selected = receiver.host == self._selected_host
            hovered = receiver.host == self._hovered_host
            if receiver.usable and not receiver.is_proxy:
                fill = QColor("#3ad66b")
            elif receiver.usable:
                fill = QColor("#38b6ff")
            elif receiver.offline == "no" and (receiver.ext_api is None or receiver.ext_api > 0):
                fill = QColor("#e5b84b")
            else:
                fill = QColor("#6c7682")

            radius = 7.5 if selected else (6.5 if hovered else (5.0 if receiver.usable else 4.0))
            if selected:
                painter.setPen(QPen(QColor("#ffffff"), 2.2))
            elif hovered:
                painter.setPen(QPen(QColor("#f5c542"), 1.8))
            else:
                painter.setPen(QPen(QColor("#0c1118"), 1.1))
            painter.setBrush(fill)
            painter.drawEllipse(QPointF(sx, sy), radius, radius)

        # Draw TX QTH gold diamond
        tx_x, tx_y = self.latlon_to_screen(self.tx_lat, self.tx_lon)
        diamond = QPolygonF([
            QPointF(tx_x, tx_y - 8),
            QPointF(tx_x + 7, tx_y),
            QPointF(tx_x, tx_y + 8),
            QPointF(tx_x - 7, tx_y),
        ])
        painter.setPen(QPen(QColor("#11161d"), 1.5))
        painter.setBrush(QColor("#f5c542"))
        painter.drawPolygon(diamond)
        painter.setPen(QPen(QColor("#f5c542"), 1.0))
        painter.drawText(QPointF(tx_x + 10, tx_y + 4), self.callsign)

        # Legend
        legend_rect = QRectF(10, self.height() - 62, 232, 52)
        painter.setPen(QPen(QColor("#334558"), 1.0))
        painter.setBrush(QColor(16, 23, 32, 215))
        painter.drawRoundedRect(legend_rect, 5, 5)
        items = (
            ("#3ad66b", "Direct open", 18, self.height() - 42),
            ("#38b6ff", "Proxy open", 122, self.height() - 42),
            ("#e5b84b", "Full", 18, self.height() - 20),
            ("#6c7682", "Browser/Off", 122, self.height() - 20),
        )
        for color, label, lx, ly in items:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(QPointF(lx + 4, ly - 4), 4.2, 4.2)
            painter.setPen(QPen(QColor("#dce3ec"), 1.0))
            painter.drawText(QPointF(lx + 14, ly), label)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position()
            self._drag_center = (self._center_x, self._center_y)
            self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_origin is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = pos - self._drag_origin
            if self._dragging or delta.manhattanLength() >= 4.0:
                self._dragging = True
                world = self._world_px()
                self._center_x = (self._drag_center[0] - delta.x() / world) % 1.0
                self._center_y = max(0.05, min(0.95, self._drag_center[1] - delta.y() / world))
                self.update()
                return
        hit = self.pin_at(pos)
        new_hover = hit.host if hit is not None else ""
        if new_hover != self._hovered_host:
            self._hovered_host = new_hover
            self.update()
        if hit is not None:
            km = hit.km if hit.km is not None else great_circle_km(self.tx_lat, self.tx_lon, hit.lat, hit.lon)
            brg = initial_bearing_deg(self.tx_lat, self.tx_lon, hit.lat, hit.lon)
            kind = "Proxy (proxy.kiwisdr.com)" if hit.is_proxy else "Direct"
            api = "legacy" if hit.ext_api is None else ("browser-only" if hit.ext_api == 0 else f"API {hit.ext_api}")
            place = hit.loc or hit.name or hit.host
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{place}\n{hit.host} · {kind}\n"
                f"{km:.0f} km @ {brg:.0f}° · {hit.free}/{hit.users_max} free · {api}",
                self,
            )
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_drag = self._dragging
            self._drag_origin = None
            self._dragging = False
            if not was_drag:
                hit = self.pin_at(event.position())
                if hit is not None:
                    self._selected_host = hit.host
                    self.receiverSelected.emit(hit.host)
                    self.update()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self.pin_at(event.position())
            if hit is not None:
                self._selected_host = hit.host
                self.receiverSelected.emit(hit.host)
                self.receiverActivated.emit(hit.host)
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoom_by(0.45 * steps, event.position())
        event.accept()


class _DirectoryLoadThread(QThread):
    finished_load = Signal(object, str)

    def __init__(self, lat: float, lon: float, parent=None):
        super().__init__(parent)
        self.lat = float(lat)
        self.lon = float(lon)

    def run(self) -> None:
        try:
            receivers = load_all_receivers(self.lat, self.lon)
            self.finished_load.emit(receivers, "")
        except Exception as error:
            self.finished_load.emit([], str(error))


class _ConnectionTestThread(QThread):
    finished_test = Signal(str, bool, str)

    def __init__(self, host: str, password: str, parent=None):
        super().__init__(parent)
        self.host = host
        self.password = password

    def run(self) -> None:
        ok, message = check_receiver_connection(self.host, password=self.password, timeout=5.0)
        self.finished_test.emit(self.host, ok, message)


class KiwiMapDialog(QDialog):
    """Interactive world map picker for choosing a public KiwiSDR directly."""

    def __init__(
        self,
        station,
        receive_panel,
        parent=None,
        *,
        enable_tiles: bool = True,
        preload_receivers: list[KiwiReceiver] | None = None,
    ):
        super().__init__(parent)
        self.station = station
        self.receive_panel = receive_panel
        self._all_receivers: list[KiwiReceiver] = []
        self._filtered: list[KiwiReceiver] = []
        self._selected_host: str = str(station.settings.kiwi_host or "")
        self._load_thread: _DirectoryLoadThread | None = None
        self._test_thread: _ConnectionTestThread | None = None
        self.setWindowTitle("KiwiSDR receiver map")
        self.resize(1040, 660)

        lat = float(station.settings.kiwi_lat)
        lon = float(station.settings.kiwi_lon)
        callsign = str(station.settings.callsign or "TX")

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search place, host, callsign…")
        self.search_box.textChanged.connect(self._apply_filters)
        self.usable_only = QCheckBox("Open slots & API")
        self.usable_only.setChecked(True)
        self.usable_only.toggled.connect(self._apply_filters)
        self.direct_only = QCheckBox("Direct only (no proxy)")
        self.direct_only.setToolTip(
            "Hide *.proxy.kiwisdr.com receivers and show direct-hosted SDRs only"
        )
        self.direct_only.toggled.connect(self._apply_filters)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        zoom_in = QPushButton("+")
        zoom_in.setFixedWidth(30)
        zoom_in.clicked.connect(lambda: self.map_widget.zoom_by(0.6))
        zoom_out = QPushButton("−")
        zoom_out.setFixedWidth(30)
        zoom_out.clicked.connect(lambda: self.map_widget.zoom_by(-0.6))
        qth_button = QPushButton("My QTH")
        qth_button.clicked.connect(lambda: self.map_widget.center_on_qth())
        world_button = QPushButton("World")
        world_button.clicked.connect(lambda: self.map_widget.show_world())

        top = QHBoxLayout()
        top.addWidget(self.search_box, 1)
        top.addWidget(self.usable_only)
        top.addWidget(self.direct_only)
        top.addWidget(self.refresh_button)
        top.addWidget(zoom_in)
        top.addWidget(zoom_out)
        top.addWidget(qth_button)
        top.addWidget(world_button)

        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setMaximumHeight(4)
        self.busy.setTextVisible(False)
        self.busy.hide()

        self.map_widget = KiwiMapWidget(
            lat, lon, callsign, enable_tiles=enable_tiles, parent=self
        )
        self.map_widget.receiverSelected.connect(self._on_pin_selected)
        self.map_widget.receiverActivated.connect(self._on_pin_activated)

        self.receiver_list = QListWidget()
        self.receiver_list.currentRowChanged.connect(self._on_list_row_changed)
        self.receiver_list.itemDoubleClicked.connect(lambda _item: self.use_selected())

        detail_frame = QFrame()
        detail_frame.setStyleSheet(
            "QFrame { border: 1px solid #444; border-radius: 5px; padding: 6px; }"
        )
        detail_layout = QVBoxLayout(detail_frame)
        self.detail_title = QLabel("Click a receiver pin on the map")
        title_font = QFont(self.detail_title.font())
        title_font.setBold(True)
        self.detail_title.setFont(title_font)
        self.detail_title.setWordWrap(True)
        self.detail_body = QLabel(
            "Green pins are direct-hosted receivers; blue pins use proxy.kiwisdr.com."
        )
        self.detail_body.setWordWrap(True)
        self.test_button = QPushButton("Test connection")
        self.test_button.setEnabled(False)
        self.test_button.clicked.connect(self._run_connection_test)
        self.test_status = QLabel("")
        self.test_status.setWordWrap(True)
        detail_layout.addWidget(self.detail_title)
        detail_layout.addWidget(self.detail_body)
        detail_layout.addWidget(self.test_button)
        detail_layout.addWidget(self.test_status)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.addWidget(QLabel("Visible receivers (nearest direct first)"))
        side_layout.addWidget(self.receiver_list, 1)
        side_layout.addWidget(detail_frame)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.map_widget)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([700, 320])

        self.status_label = QLabel("Loading KiwiSDR directory…")
        self.use_button = QPushButton("Use selected receiver")
        self.use_button.setDefault(True)
        self.use_button.setEnabled(False)
        self.use_button.clicked.connect(self.use_selected)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)

        bottom = QHBoxLayout()
        bottom.addWidget(self.status_label, 1)
        bottom.addWidget(self.use_button)
        bottom.addWidget(close_button)

        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.busy)
        layout.addWidget(splitter, 1)
        layout.addLayout(bottom)

        if preload_receivers is not None:
            self._on_loaded(list(preload_receivers), "")
        else:
            self.refresh()

    def refresh(self) -> None:
        if self._load_thread is not None and self._load_thread.isRunning():
            return
        self.refresh_button.setEnabled(False)
        self.busy.show()
        self.status_label.setText("Loading live KiwiSDR map directory…")
        self._load_thread = _DirectoryLoadThread(
            self.station.settings.kiwi_lat, self.station.settings.kiwi_lon, self
        )
        self._load_thread.finished_load.connect(self._on_loaded)
        self._load_thread.start()

    def _on_loaded(self, receivers: list[KiwiReceiver], error: str) -> None:
        self.refresh_button.setEnabled(True)
        self.busy.hide()
        if error:
            self.status_label.setText(f"Could not load directory: {error}")
            return
        lat = float(self.station.settings.kiwi_lat)
        lon = float(self.station.settings.kiwi_lon)
        for item in receivers:
            if item.km is None:
                item.km = great_circle_km(lat, lon, item.lat, item.lon)
        receivers.sort(
            key=lambda item: (not item.usable, item.is_proxy, item.km if item.km is not None else 1e9)
        )
        self._all_receivers = receivers
        self._apply_filters()

    def _apply_filters(self) -> None:
        query = self.search_box.text().strip().lower()
        usable_only = self.usable_only.isChecked()
        direct_only = self.direct_only.isChecked()
        filtered: list[KiwiReceiver] = []
        for item in self._all_receivers:
            if usable_only and not item.usable:
                continue
            if direct_only and item.is_proxy:
                continue
            if query:
                haystack = f"{item.host} {item.loc} {item.name} {item.antenna}".lower()
                if query not in haystack:
                    continue
            filtered.append(item)
        self._filtered = filtered
        self.map_widget.set_receivers(filtered)
        self.receiver_list.blockSignals(True)
        self.receiver_list.clear()
        for item in filtered[:300]:
            km = item.km or 0.0
            kind = "Proxy" if item.is_proxy else "Direct"
            place = item.loc or item.name or item.host
            row_text = f"{km:5.0f} km · {kind} · {item.free}/{item.users_max} · {place}"
            list_item = QListWidgetItem(row_text)
            list_item.setData(Qt.ItemDataRole.UserRole, item.host)
            self.receiver_list.addItem(list_item)
        self.receiver_list.blockSignals(False)

        direct_n = sum(1 for item in filtered if not item.is_proxy)
        self.status_label.setText(
            f"Showing {len(filtered)} of {len(self._all_receivers)} receivers ({direct_n} direct)"
        )
        target = next((item for item in filtered if item.host == self._selected_host), None)
        if target is None and filtered:
            target = filtered[0]
        if target is not None:
            self._select_receiver(target)
        else:
            self._update_details(None)

    def _on_pin_selected(self, host: str) -> None:
        receiver = next((item for item in self._filtered if item.host == host), None)
        if receiver is not None:
            self._select_receiver(receiver)

    def _on_pin_activated(self, host: str) -> None:
        self._on_pin_selected(host)
        self.use_selected()

    def _on_list_row_changed(self, row: int) -> None:
        if row < 0:
            return
        item = self.receiver_list.item(row)
        host = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if host:
            self._on_pin_selected(str(host))

    def _select_receiver(self, receiver: KiwiReceiver) -> None:
        self._selected_host = receiver.host
        self.map_widget.set_selected_host(receiver.host)
        self.receiver_list.blockSignals(True)
        for idx in range(self.receiver_list.count()):
            if self.receiver_list.item(idx).data(Qt.ItemDataRole.UserRole) == receiver.host:
                self.receiver_list.setCurrentRow(idx)
                break
        self.receiver_list.blockSignals(False)
        self._update_details(receiver)

    def _update_details(self, receiver: KiwiReceiver | None) -> None:
        self.test_status.setText("")
        if receiver is None:
            self.detail_title.setText("No matching receivers")
            self.detail_body.setText("Adjust the search or filter checkboxes.")
            self.test_button.setEnabled(False)
            self.use_button.setEnabled(False)
            return
        km = receiver.km or great_circle_km(
            self.station.settings.kiwi_lat, self.station.settings.kiwi_lon, receiver.lat, receiver.lon
        )
        brg = initial_bearing_deg(
            self.station.settings.kiwi_lat, self.station.settings.kiwi_lon, receiver.lat, receiver.lon
        )
        kind = "Proxy (proxy.kiwisdr.com)" if receiver.is_proxy else "Direct host"
        api = "legacy" if receiver.ext_api is None else ("browser-only (ext_api=0)" if receiver.ext_api == 0 else f"API {receiver.ext_api}")
        place = receiver.loc or receiver.name or receiver.host
        lines = [
            f"Host: {receiver.host} ({kind})",
            f"Path: {km:.0f} km @ {brg:.0f}°",
            f"Slots: {receiver.free}/{receiver.users_max} free · {api}",
        ]
        if receiver.antenna:
            lines.append(f"Antenna: {receiver.antenna}")
        if receiver.bands:
            lines.append(f"Bands: {receiver.bands}")
        self.detail_title.setText(place)
        self.detail_body.setText("\n".join(lines))
        self.test_button.setEnabled(True)
        self.use_button.setEnabled(True)

    def _run_connection_test(self) -> None:
        host = self._selected_host
        if not host:
            return
        if self._test_thread is not None and self._test_thread.isRunning():
            return
        self.test_button.setEnabled(False)
        self.test_status.setStyleSheet("QLabel { color: #d0d7e2; }")
        self.test_status.setText(f"Testing {host}…")
        self._test_thread = _ConnectionTestThread(
            host, self.station.settings.kiwi_password, self
        )
        self._test_thread.finished_test.connect(self._on_test_finished)
        self._test_thread.start()

    def _on_test_finished(self, host: str, ok: bool, message: str) -> None:
        self.test_button.setEnabled(True)
        if host != self._selected_host:
            return
        color = "#78d78a" if ok else "#ef8d8d"
        self.test_status.setStyleSheet(f"QLabel {{ color: {color}; }}")
        self.test_status.setText(message)

    def use_selected(self) -> None:
        receiver = next((item for item in self._filtered if item.host == self._selected_host), None)
        if receiver is None:
            return
        self.receive_panel.select_kiwi_receiver(receiver)
        self.accept()

    def closeEvent(self, event) -> None:
        self.map_widget.shutdown()
        for thread in (self._load_thread, self._test_thread):
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait(500)
        super().closeEvent(event)
