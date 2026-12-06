from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.dicom_engine import CTVolume, DicomEngine
from ui.theme import numpy_to_qpixmap
from ui.viewer_2d import _ImageLoadThread


class CTLoadWorker(QThread):
    progress = pyqtSignal(int, int)
    finished_vol = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, engine: DicomEngine, series_item: dict[str, Any]):
        super().__init__()
        self.engine = engine
        self.series_item = series_item

    def run(self) -> None:
        try:
            vol = self.engine.load_ct_volume(
                self.series_item,
                progress_cb=lambda done, total: self.progress.emit(done, total),
            )
            self.finished_vol.emit(vol)
        except Exception as e:
            self.failed.emit(str(e))


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        return arr
    return arr / norm


_CENTER_HIT = 12.0
_AXIS_HIT = 12.0


def _ray_to_rect(cx: float, cy: float, dx: float, dy: float, rect: QRectF) -> float:
    """Distance from (cx, cy) along (dx, dy) until the image rectangle edge."""
    hits: list[float] = []
    if abs(dx) > 1e-8:
        for edge in (rect.left(), rect.right()):
            t = (edge - cx) / dx
            y = cy + t * dy
            if t > 1 and rect.top() - 1 <= y <= rect.bottom() + 1:
                hits.append(t)
    if abs(dy) > 1e-8:
        for edge in (rect.top(), rect.bottom()):
            t = (edge - cy) / dy
            x = cx + t * dx
            if t > 1 and rect.left() - 1 <= x <= rect.right() + 1:
                hits.append(t)
    if hits:
        return min(hits)
    return min(rect.width(), rect.height()) * 0.5


class CTSliceView(QWidget):
    """Zero-copy QPixmap CT slice canvas with wheel scrolling and crosshair drag."""

    scrolled = pyqtSignal(int)
    crosshair_moved = pyqtSignal(float, float)
    axis_rotated = pyqtSignal(float)
    expand_clicked = pyqtSignal()
    restore_clicked = pyqtSignal()
    measure_done = pyqtSignal(float, float, float, float)

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.subtitle = "-"
        self._pixmap: QPixmap | None = None
        self.cross_norm: tuple[float, float] | None = None
        self.axis_angle = 0.0
        self.show_crosshair = True

        self._drag = ""
        self._rotate_offset = 0.0
        self._slide_normal = (0.0, 1.0)
        self._slide_anchor = (0.0, 0.0)
        self._slide_mouse = (0.0, 0.0)
        self._img_rect = QRectF()
        self.setMinimumSize(96, 96)
        self.setMouseTracking(True)
        self._btn_expand = self._header_button("확대")
        self._btn_restore = self._header_button("복원")
        self._btn_expand.clicked.connect(self.expand_clicked.emit)
        self._btn_restore.clicked.connect(self.restore_clicked.emit)
        self._btn_restore.setEnabled(False)
        self.measure_mode = False
        self._measures: list[dict[str, Any]] = []
        self._draft: tuple[tuple[float, float], tuple[float, float]] | None = None

    def _header_button(self, text: str) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setFixedSize(40, 18)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { background:#1e3a5f; color:#e5edf8; border:1px solid #2563eb;"
            " border-radius:3px; font-size:10px; padding:0; }"
            "QPushButton:hover { background:#2563eb; }"
            "QPushButton:disabled { color:#64748b; background:#121c2d; border-color:#1e2d45; }"
        )
        return btn

    def set_layout_buttons(self, expanded: bool, any_expanded: bool) -> None:
        self._btn_expand.setEnabled(not expanded)
        self._btn_restore.setEnabled(any_expanded)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        right = self.width() - 6
        self._btn_restore.move(right - self._btn_restore.width(), 2)
        self._btn_expand.move(self._btn_restore.x() - self._btn_expand.width() - 4, 2)
        self._btn_expand.raise_()
        self._btn_restore.raise_()

    def set_measure_mode(self, enabled: bool) -> None:
        self.measure_mode = enabled
        self._draft = None
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        self.update()

    def set_measures(self, measures: list[dict[str, Any]]) -> None:
        self._measures = measures
        self.update()

    def _event_to_image(self, mx: float, my: float) -> tuple[float, float] | None:
        rect = self._img_rect
        pix = self._pixmap
        if pix is None or pix.isNull() or rect.width() <= 1 or rect.height() <= 1:
            return None
        if mx < rect.left() or mx > rect.right() or my < rect.top() or my > rect.bottom():
            return None
        return (
            (mx - rect.x()) / rect.width() * pix.width(),
            (my - rect.y()) / rect.height() * pix.height(),
        )

    def _image_to_screen(self, ix: float, iy: float) -> QPointF:
        rect = self._img_rect
        pix = self._pixmap
        width = pix.width() if pix is not None else 1
        height = pix.height() if pix is not None else 1
        return QPointF(
            rect.x() + ix / max(width, 1) * rect.width(),
            rect.y() + iy / max(height, 1) * rect.height(),
        )

    def set_slice(
        self,
        arr_u8: np.ndarray,
        subtitle: str = "",
        cross_norm: tuple[float, float] | None = None,
        axis_angle: float = 0.0,
    ) -> None:
        self._pixmap = numpy_to_qpixmap(arr_u8)
        self.subtitle = subtitle
        self.cross_norm = cross_norm
        self.axis_angle = axis_angle
        self.update()

    def wheelEvent(self, ev) -> None:
        self.scrolled.emit(1 if ev.angleDelta().y() < 0 else -1)

    def mousePressEvent(self, ev) -> None:
        if ev.button() != Qt.LeftButton or self._img_rect.isEmpty():
            return
        mx, my = ev.x(), ev.y()
        if self.measure_mode:
            pt = self._event_to_image(mx, my)
            if pt is not None:
                self._draft = (pt, pt)
                self.update()
            return
        kind, info = self._hit_handle(mx, my)
        if kind == "center":
            self._drag = "move"
            self._emit_cross(mx, my)
        elif kind == "slide":
            center = self._cross_center()
            if center is None:
                return
            dx, dy = info
            self._slide_normal = (-dy, dx)
            self._slide_anchor = center
            self._slide_mouse = (mx, my)
            self._drag = "slide"
        elif kind == "rotate":
            center = self._cross_center()
            if center is None:
                return
            pointer = math.atan2(my - center[1], mx - center[0])
            self._rotate_offset = pointer - self.axis_angle
            self._drag = "rotate"

    def mouseMoveEvent(self, ev) -> None:
        if self._img_rect.isEmpty():
            return
        if self.measure_mode:
            self.setCursor(Qt.CrossCursor)
            if self._draft is not None and (ev.buttons() & Qt.LeftButton):
                pt = self._event_to_image(ev.x(), ev.y())
                if pt is None:
                    rect = self._img_rect
                    pix = self._pixmap
                    mx = min(max(ev.x(), rect.left()), rect.right())
                    my = min(max(ev.y(), rect.top()), rect.bottom())
                    pt = (
                        (mx - rect.x()) / rect.width() * pix.width(),
                        (my - rect.y()) / rect.height() * pix.height(),
                    )
                self._draft = (self._draft[0], pt)
                self.update()
            return
        if not (ev.buttons() & Qt.LeftButton):
            kind, info = self._hit_handle(ev.x(), ev.y())
            if kind == "center":
                self.setCursor(Qt.SizeAllCursor)
            elif kind == "slide":
                dx, dy = info
                self.setCursor(Qt.SizeVerCursor if abs(dx) >= abs(dy) else Qt.SizeHorCursor)
            elif kind == "rotate":
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            return
        if self._drag == "move":
            self._emit_cross(ev.x(), ev.y())
        elif self._drag == "slide":
            self._slide_cross(ev.x(), ev.y())
        elif self._drag == "rotate":
            center = self._cross_center()
            if center is None:
                return
            pointer = math.atan2(ev.y() - center[1], ev.x() - center[0])
            self.axis_rotated.emit(pointer - self._rotate_offset)

    def mouseReleaseEvent(self, ev) -> None:
        if self.measure_mode and self._draft is not None:
            p0, p1 = self._draft
            self._draft = None
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 2:
                self.measure_done.emit(p0[0], p0[1], p1[0], p1[1])
            self.update()
            return
        self._drag = ""

    def _slide_cross(self, mx: float, my: float) -> None:
        nx, ny = self._slide_normal
        shift = (mx - self._slide_mouse[0]) * nx + (my - self._slide_mouse[1]) * ny
        px = self._slide_anchor[0] + nx * shift
        py = self._slide_anchor[1] + ny * shift
        rect = self._img_rect
        px = min(max(px, rect.left()), rect.right())
        py = min(max(py, rect.top()), rect.bottom())
        self._emit_cross(px, py)

    def _emit_cross(self, mx: float, my: float) -> None:
        if self._img_rect.width() <= 0 or self._img_rect.height() <= 0:
            return
        nx = max(0.0, min(1.0, (mx - self._img_rect.x()) / self._img_rect.width()))
        ny = max(0.0, min(1.0, (my - self._img_rect.y()) / self._img_rect.height()))
        self.crosshair_moved.emit(nx, ny)

    def _cross_center(self) -> tuple[float, float] | None:
        if self.cross_norm is None or self._img_rect.isEmpty():
            return None
        return (
            self._img_rect.x() + self.cross_norm[0] * self._img_rect.width(),
            self._img_rect.y() + self.cross_norm[1] * self._img_rect.height(),
        )

    def _axis_dirs(self) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]] | None:
        center = self._cross_center()
        if center is None:
            return None
        ang = self.axis_angle
        dirs = (
            (math.cos(ang), math.sin(ang)),
            (-math.sin(ang), math.cos(ang)),
        )
        return center, dirs

    def _arm_reach(self, cx: float, cy: float, dx: float, dy: float) -> float:
        return _ray_to_rect(cx, cy, dx, dy, self._img_rect)

    def _hit_handle(self, mx: float, my: float) -> tuple[str, tuple[float, float]]:
        """Center moves the intersection. Inside a mark slides that axis. Outside it rotates."""
        if not self.show_crosshair:
            return "", (0.0, 0.0)
        geom = self._axis_dirs()
        if geom is None:
            return "", (0.0, 0.0)
        (cx, cy), dirs = geom
        if math.hypot(mx - cx, my - cy) <= _CENTER_HIT:
            return "center", (cx, cy)
        best_kind = ""
        best_dir = (0.0, 0.0)
        best_perp = _AXIS_HIT
        for dx, dy in dirs:
            along = (mx - cx) * dx + (my - cy) * dy
            perp = abs((mx - cx) * -dy + (my - cy) * dx)
            if perp > best_perp or abs(along) <= _CENTER_HIT:
                continue
            sign = 1.0 if along >= 0 else -1.0
            reach = self._arm_reach(cx, cy, dx * sign, dy * sign)
            if abs(along) > reach + _AXIS_HIT:
                continue
            best_perp = perp
            best_dir = (dx, dy)
            best_kind = "slide" if abs(along) <= reach * 0.5 else "rotate"
        return best_kind, best_dir

    def _paint_axes(self, p: QPainter) -> None:
        geom = self._axis_dirs()
        if geom is None:
            return
        (cx, cy), dirs = geom
        p.setBrush(Qt.NoBrush)
        for (dx, dy), color in zip(dirs, (QColor("#f43f5e"), QColor("#38bdf8"))):
            span = self._arm_reach(cx, cy, dx, dy)
            back = self._arm_reach(cx, cy, -dx, -dy)
            p.setPen(QPen(color, 1.4, Qt.DashLine))
            p.drawLine(QPointF(cx - dx * back, cy - dy * back), QPointF(cx + dx * span, cy + dy * span))
            for sign, reach in ((1.0, span), (-1.0, back)):
                if reach < 28:
                    continue
                dist = reach * 0.5
                p.setPen(QPen(QColor("#e5edf8"), 1.2))
                p.setBrush(color)
                p.drawEllipse(QPointF(cx + dx * sign * dist, cy + dy * sign * dist), 5.0, 5.0)
        p.setPen(QPen(QColor("#e5edf8"), 1.5))
        p.setBrush(QColor(7, 11, 18, 210))
        p.drawEllipse(QPointF(cx, cy), 7.0, 7.0)
        p.setBrush(Qt.NoBrush)

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#000000"))

        # Header strip
        p.fillRect(0, 0, self.width(), 22, QColor("#0d1421"))
        p.setPen(QColor("#93c5fd"))
        title_width = max(40, self.width() - 108)
        p.drawText(QRectF(8, 0, title_width, 22), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        if self.width() > 260:
            p.setPen(QColor("#8aa0be"))
            p.drawText(QRectF(0, 0, self.width() - 100, 22), Qt.AlignRight | Qt.AlignVCenter, self.subtitle)

        avail = QRectF(2, 24, max(1, self.width() - 4), max(1, self.height() - 26))
        if self._pixmap and not self._pixmap.isNull():
            scale = min(avail.width() / self._pixmap.width(), avail.height() / self._pixmap.height())
            w, h = self._pixmap.width() * scale, self._pixmap.height() * scale
            x, y = avail.x() + (avail.width() - w) / 2.0, avail.y() + (avail.height() - h) / 2.0
            self._img_rect = QRectF(x, y, w, h)
            p.drawPixmap(self._img_rect.toRect(), self._pixmap)

            if self.show_crosshair and self.cross_norm is not None:
                self._paint_axes(p)
            self._paint_measures(p)
        else:
            self._img_rect = QRectF()
            p.setPen(QColor("#475569"))
            p.drawText(avail, Qt.AlignCenter, "CT 로딩 대기")

        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#1e2d45"), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _paint_measures(self, p: QPainter) -> None:
        rows = list(self._measures)
        if self._draft is not None:
            rows.append({"p0": self._draft[0], "p1": self._draft[1], "label": "", "color": QColor("#facc15")})
        for row in rows:
            color = row.get("color") or QColor("#facc15")
            a = self._image_to_screen(*row["p0"])
            b = self._image_to_screen(*row["p1"])
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(color, 2))
            p.drawLine(a, b)
            label = row.get("label") or ""
            if not label:
                continue
            mid = QPointF((a.x() + b.x()) / 2.0 + 6, (a.y() + b.y()) / 2.0 - 6)
            p.setFont(QFont("Malgun Gothic", 10, QFont.Bold))
            rect = p.fontMetrics().boundingRect(label)
            box = QRectF(mid.x(), mid.y() - rect.height(), rect.width() + 10, rect.height() + 6)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(7, 11, 18, 220))
            p.drawRoundedRect(box, 3, 3)
            p.setPen(color)
            p.drawText(box, Qt.AlignCenter, label)
        p.setBrush(Qt.NoBrush)


class CTViewerWidget(QWidget):
    """MPR viewer for a loaded CT volume."""

    def __init__(self, dicom_engine: DicomEngine, parent=None):
        super().__init__(parent)
        self.engine = dicom_engine
        self.series_list: list[dict[str, Any]] = []
        self.ct_vol: CTVolume | None = None
        self._worker: CTLoadWorker | None = None

        self.ww = 2500.0
        self.wl = 600.0
        self.invert = False
        self.pos = {"z": 0.0, "y": 0.0, "x": 0.0}
        self.mpr_u = np.array([1.0, 0.0, 0.0])
        self.mpr_v = np.array([0.0, 1.0, 0.0])
        self.mpr_w = np.array([0.0, 0.0, 1.0])
        self._plane_frames: dict[str, dict[str, Any]] = {}
        self._capture_thread: _ImageLoadThread | None = None
        self._focused: str | None = None
        self._measures: list[dict[str, Any]] = []
        self._measure_color = QColor("#facc15")
        self.measure_mode = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(6)

        bar = QHBoxLayout()
        self.lbl_info = QLabel("CT 시리즈를 선택하고 [로딩 불러오기]를 클릭하세요.")
        self.lbl_info.setStyleSheet("color:#8aa0be;")
        bar.addStretch(1)
        bar.addWidget(self.lbl_info)

        self.prog = QProgressBar()
        self.prog.setFixedWidth(220)
        self.prog.hide()
        bar.addWidget(self.prog)
        root.addLayout(bar)

        mpr_page = QWidget()
        self._grid = QGridLayout(mpr_page)
        self._grid.setSpacing(6)
        self.v_coronal = CTSliceView("관상면 · CORONAL")
        self.v_sagittal = CTSliceView("시상면 · SAGITTAL")
        self.v_axial = CTSliceView("횡단면 · AXIAL")
        self._views = {
            "coronal": self.v_coronal,
            "sagittal": self.v_sagittal,
            "axial": self.v_axial,
        }
        self.v_coronal.scrolled.connect(lambda d: self._scroll_plane("coronal", d))
        self.v_sagittal.scrolled.connect(lambda d: self._scroll_plane("sagittal", d))
        self.v_axial.scrolled.connect(lambda d: self._scroll_plane("axial", d))
        self.v_axial.crosshair_moved.connect(lambda nx, ny: self._move_on_plane("axial", nx, ny))
        self.v_coronal.crosshair_moved.connect(lambda nx, ny: self._move_on_plane("coronal", nx, ny))
        self.v_sagittal.crosshair_moved.connect(lambda nx, ny: self._move_on_plane("sagittal", nx, ny))
        self.v_axial.axis_rotated.connect(lambda angle: self._on_axis_rotated("axial", angle))
        self.v_coronal.axis_rotated.connect(lambda angle: self._on_axis_rotated("coronal", angle))
        self.v_sagittal.axis_rotated.connect(lambda angle: self._on_axis_rotated("sagittal", angle))
        for name, view in self._views.items():
            view.expand_clicked.connect(lambda n=name: self._focus_view(n))
            view.restore_clicked.connect(self._restore_layout)
            view.measure_done.connect(lambda x0, y0, x1, y1, n=name: self._add_measure(n, x0, y0, x1, y1))

        self._control = self._build_control_card()
        self._apply_mpr_layout()
        root.addWidget(mpr_page, stretch=1)

        self._load_card = QFrame(self)
        self._load_card.setObjectName("LoadCard")
        self._load_card.setStyleSheet(
            "QFrame#LoadCard { background:#121c2d; border:1px solid #2563eb; border-radius:12px; }"
        )
        card_lay = QVBoxLayout(self._load_card)
        card_lay.setContentsMargins(22, 18, 22, 18)
        self._load_title = QLabel("CT 볼륨을 불러오는 중")
        self._load_title.setStyleSheet("font-size:15px; font-weight:700; color:#ffffff; background:transparent;")
        self._load_sub = QLabel("")
        self._load_sub.setStyleSheet("color:#8aa0be; background:transparent;")
        self._load_bar = QProgressBar()
        card_lay.addWidget(self._load_title)
        card_lay.addWidget(self._load_sub)
        card_lay.addWidget(self._load_bar)
        self._load_card.hide()

    def _apply_mpr_layout(self) -> None:
        grid = self._grid
        for widget in (*self._views.values(), self._control):
            grid.removeWidget(widget)
        wide = 16777215
        if self._focused is None:
            for view in self._views.values():
                view.setMinimumWidth(96)
                view.setMaximumWidth(wide)
            self._control.setMinimumWidth(0)
            self._control.setMaximumWidth(wide)
            grid.addWidget(self.v_coronal, 0, 0)
            grid.addWidget(self.v_sagittal, 0, 1)
            grid.addWidget(self.v_axial, 1, 0)
            grid.addWidget(self._control, 1, 1)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            grid.setRowStretch(0, 1)
            grid.setRowStretch(1, 1)
            grid.setRowStretch(2, 0)
        else:
            main = self._views[self._focused]
            rest = [view for name, view in self._views.items() if name != self._focused]
            rest.append(self._control)
            main.setMinimumWidth(96)
            main.setMaximumWidth(wide)
            for widget in rest:
                widget.setMinimumWidth(280)
                widget.setMaximumWidth(280)
            grid.addWidget(main, 0, 0, 3, 1)
            for row, widget in enumerate(rest):
                grid.addWidget(widget, row, 1)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 0)
            grid.setRowStretch(0, 1)
            grid.setRowStretch(1, 1)
            grid.setRowStretch(2, 1)
        for name, view in self._views.items():
            view.set_layout_buttons(name == self._focused, self._focused is not None)

    def _focus_view(self, name: str) -> None:
        self._focused = name
        self._apply_mpr_layout()

    def _restore_layout(self) -> None:
        self._focused = None
        self._apply_mpr_layout()

    def _build_control_card(self) -> QFrame:
        card = QFrame()
        card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        card.setStyleSheet("QFrame { background:#0d1421; border:1px solid #1e2d45; border-radius:6px; }")
        lay = QVBoxLayout(card)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("CT 촬영 목록"))
        hdr.addStretch(1)
        self.btn_load = QPushButton("⬇ 로딩 불러오기")
        self.btn_load.setObjectName("AccentBtn")
        self.btn_load.clicked.connect(self.load_selected_series)
        hdr.addWidget(self.btn_load)
        lay.addLayout(hdr)

        self.lst_series = QListWidget()
        self.lst_series.itemDoubleClicked.connect(lambda _: self.load_selected_series())
        lay.addWidget(self.lst_series, stretch=1)

        p_row = QHBoxLayout()
        for name, ww, wl in [("치조골", 2500, 600), ("치아", 3500, 1200), ("상악동", 1500, -300), ("연조직", 400, 40), ("원본", 4000, 500)]:
            b = QPushButton(name)
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            b.clicked.connect(lambda _c, w=ww, l=wl: self._set_ww_wl(w, l))
            p_row.addWidget(b)
        lay.addLayout(p_row)

        self.lbl_ww = QLabel("WW (대비): 2500")
        self.sld_ww = QSlider(Qt.Horizontal)
        self.sld_ww.setRange(200, 5000)
        self.sld_ww.setValue(2500)
        self.sld_ww.valueChanged.connect(self._on_slider_ww_wl)
        lay.addWidget(self.lbl_ww)
        lay.addWidget(self.sld_ww)

        self.lbl_wl = QLabel("WL (밝기): 600")
        self.sld_wl = QSlider(Qt.Horizontal)
        self.sld_wl.setRange(-1000, 2500)
        self.sld_wl.setValue(600)
        self.sld_wl.valueChanged.connect(self._on_slider_ww_wl)
        lay.addWidget(self.lbl_wl)
        lay.addWidget(self.sld_wl)

        t_row = QHBoxLayout()
        self.chk_cross = QCheckBox("십자선")
        self.chk_cross.setChecked(True)
        self.chk_cross.stateChanged.connect(self._on_toggles)
        self.chk_inv = QCheckBox("흑백반전")
        self.chk_inv.stateChanged.connect(self._on_toggles)
        btn_center = QPushButton("십자선 정렬")
        btn_center.clicked.connect(self._center_crosshair)
        btn_axis = QPushButton("축 초기화")
        btn_axis.clicked.connect(self._reset_axes)
        btn_all = QPushButton("전체 초기화")
        btn_all.clicked.connect(self.reset_view)
        for btn in (btn_center, btn_axis, btn_all):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        t_row.addWidget(self.chk_cross)
        t_row.addWidget(self.chk_inv)
        t_row.addStretch(1)
        t_row.addWidget(btn_center)
        t_row.addWidget(btn_axis)
        t_row.addWidget(btn_all)
        lay.addLayout(t_row)
        return card

    def set_measure_mode(self, enabled: bool) -> None:
        self.measure_mode = enabled
        for view in self._views.values():
            view.set_measure_mode(enabled)

    def set_measure_color(self, hex_color: str) -> None:
        self._measure_color = QColor(hex_color)

    def clear_measures(self) -> None:
        self._measures.clear()
        self._sync_measures()

    def undo_measure(self) -> None:
        if self._measures:
            self._measures.pop()
            self._sync_measures()

    def set_series_list(self, series: list[dict[str, Any]]) -> None:
        self.series_list = [s for s in (series or []) if s.get("kind") != "capture"]
        self.ct_vol = None
        self._measures.clear()
        self.lst_series.clear()
        for s in self.series_list:
            txt = f"{s.get('datetime', '')} · {s.get('description', '')} ({s.get('slices', 0)}장 {s.get('fov', '')})"
            li = QListWidgetItem(txt)
            li.setData(Qt.UserRole, s)
            self.lst_series.addItem(li)
        if self.series_list:
            self.lst_series.setCurrentRow(0)
        self._sync_measures()

    def load_selected_series(self) -> None:
        self._load_from(self.lst_series)

    def _load_from(self, lst: QListWidget) -> None:
        li = lst.currentItem()
        if not li:
            return
        series_item = li.data(Qt.UserRole)
        if series_item.get("kind") == "capture":
            self._load_capture(series_item)
            return
        self._measures.clear()
        self._sync_measures()
        self.btn_load.setEnabled(False)
        total = int(series_item.get("slices") or 0)
        self._show_loading(series_item.get("description") or "CBCT", f"0/{total} 슬라이스 읽는 중", total)
        self.lbl_info.setText(f"CT 볼륨 로딩 중... ({total}장)")

        self._worker = CTLoadWorker(self.engine, series_item)
        self._worker.progress.connect(self._on_load_progress)
        self._worker.finished_vol.connect(self._on_vol_loaded)
        self._worker.failed.connect(self._on_vol_failed)
        self._worker.start()

    def _load_capture(self, item: dict[str, Any]) -> None:
        self._show_loading(item.get("description") or "CT 캡처", "영상 여는 중", 0)
        thread = _ImageLoadThread(self.engine, item)
        thread.loaded.connect(self._on_capture_loaded)
        thread.failed.connect(lambda _i, err: self._on_vol_failed(err))
        self._capture_thread = thread
        thread.start()

    def _on_capture_loaded(self, _image_id: str, item: dict[str, Any], arr: np.ndarray) -> None:
        self._hide_loading()
        self.ct_vol = None
        self.v_axial.set_slice(arr, item.get("datetime") or "CT 캡처")
        blank = np.zeros((32, 32), dtype=np.uint8)
        self.v_coronal.set_slice(blank, "")
        self.v_sagittal.set_slice(blank, "")
        self.lbl_info.setText(item.get("description") or "CT 캡처")

    def _on_load_progress(self, done: int, total: int) -> None:
        self._load_bar.setMaximum(max(total, 1))
        self._load_bar.setValue(done)
        pct = int(done * 100 / max(total, 1))
        self._load_sub.setText(f"{done}/{total} 슬라이스 읽는 중    {pct}%")
        self.prog.setMaximum(max(total, 1))
        self.prog.setValue(done)

    def _show_loading(self, title: str, subtitle: str, total: int) -> None:
        self._load_title.setText("CT 볼륨을 불러오는 중")
        self._load_sub.setText(f"{title}\n{subtitle}")
        self._load_bar.setMaximum(max(total, 1))
        self._load_bar.setValue(0)
        self._load_card.show()
        self._load_card.raise_()
        self._place_load_card()
        self.prog.show()

    def _hide_loading(self) -> None:
        self._load_card.hide()
        self.prog.hide()
        self.btn_load.setEnabled(True)

    def _place_load_card(self) -> None:
        card_w, card_h = 420, 140
        self._load_card.setGeometry(
            max(0, (self.width() - card_w) // 2),
            max(0, (self.height() - card_h) // 2),
            card_w,
            card_h,
        )

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self._load_card.isVisible():
            self._place_load_card()

    def _on_vol_loaded(self, vol: CTVolume) -> None:
        self.ct_vol = vol
        self._hide_loading()
        self.pos = {"z": vol.slices / 2.0, "y": vol.rows / 2.0, "x": vol.cols / 2.0}
        self._reset_axes(refresh=False)
        self.lbl_info.setText(f"볼륨 {vol.cols}×{vol.rows}×{vol.slices} ({vol.pixel_spacing[0]}mm)")
        self._refresh_views()

    def _on_vol_failed(self, err: str) -> None:
        self._hide_loading()
        self.lbl_info.setText(f"CT 로딩 오류: {err}")

    def _screen_axes(self, view: str, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = _unit(normal)
        if view == "sagittal":
            seed = np.array([0.0, 1.0, 0.0])
        else:
            seed = np.array([1.0, 0.0, 0.0])
        right = seed - n * float(np.dot(seed, n))
        if float(np.linalg.norm(right)) < 1e-4:
            seed = np.array([0.0, 0.0, 1.0]) if view != "axial" else np.array([0.0, 1.0, 0.0])
            right = seed - n * float(np.dot(seed, n))
        right = _unit(right)
        down = np.cross(n, right)
        if view == "sagittal":
            down = -down
        return right, _unit(down)

    def _plane_window(self, view: str) -> tuple[int, int, float, float]:
        """Fixed pixel size and the intersection's pixel, so rotation does not zoom."""
        vol = self.ct_vol
        if view == "axial":
            return vol.cols, vol.rows, float(self.pos["x"]), float(self.pos["y"])
        if view == "coronal":
            return vol.cols, vol.slices, float(self.pos["x"]), float(vol.slices - 1) - float(self.pos["z"])
        return vol.rows, vol.slices, float(self.pos["y"]), float(vol.slices - 1) - float(self.pos["z"])

    def _plane_angle(self, view: str) -> float:
        if view == "axial":
            normal, horizontal = self.mpr_w, self.mpr_u
        elif view == "coronal":
            normal, horizontal = self.mpr_v, self.mpr_u
        else:
            normal, horizontal = self.mpr_u, self.mpr_v
        right, down = self._screen_axes(view, normal)
        return math.atan2(float(np.dot(horizontal, down)), float(np.dot(horizontal, right)))

    def _scroll_plane(self, view: str, delta: int) -> None:
        if not self.ct_vol:
            return
        normal = {"axial": self.mpr_w, "coronal": self.mpr_v, "sagittal": self.mpr_u}[view]
        self.pos["x"] = float(self.pos["x"]) + float(normal[0]) * delta
        self.pos["y"] = float(self.pos["y"]) + float(normal[1]) * delta
        self.pos["z"] = float(self.pos["z"]) + float(normal[2]) * delta
        self._clamp_pos()
        self._refresh_views()

    def _clamp_pos(self) -> None:
        if not self.ct_vol:
            return
        self.pos["x"] = max(0.0, min(self.ct_vol.cols - 1.0, float(self.pos["x"])))
        self.pos["y"] = max(0.0, min(self.ct_vol.rows - 1.0, float(self.pos["y"])))
        self.pos["z"] = max(0.0, min(self.ct_vol.slices - 1.0, float(self.pos["z"])))

    def _move_on_plane(self, view: str, nx: float, ny: float) -> None:
        frame = self._plane_frames.get(view)
        if not frame:
            return
        origin = np.array([self.pos["x"], self.pos["y"], self.pos["z"]], dtype=np.float64)
        right = frame["right"]
        down = frame["down"]
        r = frame["r0"] + nx * (frame["r1"] - frame["r0"])
        d = frame["d0"] + ny * (frame["d1"] - frame["d0"])
        pr = float(origin @ right)
        pd = float(origin @ down)
        point = origin + (r - pr) * right + (d - pd) * down
        self.pos["x"], self.pos["y"], self.pos["z"] = float(point[0]), float(point[1]), float(point[2])
        self._clamp_pos()
        self._refresh_views()

    def _on_axis_rotated(self, view: str, angle: float) -> None:
        if view == "axial":
            normal = _unit(self.mpr_w)
            right, down = self._screen_axes(view, normal)
            horizontal = right * math.cos(angle) + down * math.sin(angle)
            self.mpr_u = _unit(horizontal)
            self.mpr_v = _unit(np.cross(normal, self.mpr_u))
            self.mpr_w = normal
        elif view == "coronal":
            normal = _unit(self.mpr_v)
            right, down = self._screen_axes(view, normal)
            horizontal = right * math.cos(angle) + down * math.sin(angle)
            self.mpr_u = _unit(horizontal)
            self.mpr_w = _unit(np.cross(self.mpr_u, normal))
            self.mpr_v = normal
        else:
            normal = _unit(self.mpr_u)
            right, down = self._screen_axes(view, normal)
            horizontal = right * math.cos(angle) + down * math.sin(angle)
            self.mpr_v = _unit(horizontal)
            self.mpr_w = _unit(np.cross(normal, self.mpr_v))
            self.mpr_u = normal
        self._refresh_views()

    def _set_ww_wl(self, ww: int, wl: int) -> None:
        self.sld_ww.blockSignals(True)
        self.sld_wl.blockSignals(True)
        self.sld_ww.setValue(ww)
        self.sld_wl.setValue(wl)
        self.sld_ww.blockSignals(False)
        self.sld_wl.blockSignals(False)
        self._on_slider_ww_wl()

    def _on_slider_ww_wl(self) -> None:
        self.ww = float(self.sld_ww.value())
        self.wl = float(self.sld_wl.value())
        self.lbl_ww.setText(f"WW (대비): {int(self.ww)}")
        self.lbl_wl.setText(f"WL (밝기): {int(self.wl)}")
        self._refresh_views()

    def _on_toggles(self) -> None:
        show_ch = self.chk_cross.isChecked()
        for v in (self.v_axial, self.v_coronal, self.v_sagittal):
            v.show_crosshair = show_ch
        self.invert = self.chk_inv.isChecked()
        self._refresh_views()

    def _center_crosshair(self) -> None:
        if not self.ct_vol:
            return
        self.pos = {
            "z": self.ct_vol.slices / 2.0,
            "y": self.ct_vol.rows / 2.0,
            "x": self.ct_vol.cols / 2.0,
        }
        self._refresh_views()

    def _reset_axes(self, refresh: bool = True) -> None:
        self.mpr_u = np.array([1.0, 0.0, 0.0])
        self.mpr_v = np.array([0.0, 1.0, 0.0])
        self.mpr_w = np.array([0.0, 0.0, 1.0])
        if refresh:
            self._refresh_views()

    def reset_view(self) -> None:
        """단면 배치, 창 폭/레벨, 축, 십자선을 처음 상태로 되돌린다."""
        self._focused = None
        self._apply_mpr_layout()
        self._set_ww_wl(2500, 600)
        self.chk_inv.setChecked(False)
        self.chk_cross.setChecked(True)
        self._reset_axes(refresh=False)
        self._center_crosshair()

    def _plane_state(self, view: str) -> dict[str, np.ndarray]:
        normal = {"axial": self.mpr_w, "coronal": self.mpr_v, "sagittal": self.mpr_u}[view]
        return {
            "normal": _unit(np.asarray(normal, dtype=np.float64)),
            "origin": np.array([self.pos["x"], self.pos["y"], self.pos["z"]], dtype=np.float64),
        }

    def _image_to_index(self, view: str, ix: float, iy: float) -> np.ndarray:
        frame = self._plane_frames[view]
        right = np.asarray(frame["right"], dtype=np.float64)
        down = np.asarray(frame["down"], dtype=np.float64)
        _, _, anchor_x, anchor_y = self._plane_window(view)
        origin = np.array([self.pos["x"], self.pos["y"], self.pos["z"]], dtype=np.float64)
        return origin + (ix - anchor_x) * right + (iy - anchor_y) * down

    def _index_to_image(self, view: str, pt: np.ndarray) -> tuple[float, float]:
        frame = self._plane_frames[view]
        right = np.asarray(frame["right"], dtype=np.float64)
        down = np.asarray(frame["down"], dtype=np.float64)
        _, _, anchor_x, anchor_y = self._plane_window(view)
        origin = np.array([self.pos["x"], self.pos["y"], self.pos["z"]], dtype=np.float64)
        rel = np.asarray(pt, dtype=np.float64) - origin
        return float(np.dot(rel, right) + anchor_x), float(np.dot(rel, down) + anchor_y)

    def _index_mm(self, a: np.ndarray, b: np.ndarray) -> float:
        delta = b - a
        row, col = self.ct_vol.pixel_spacing
        thickness = self.ct_vol.slice_thickness or row
        return math.hypot(delta[0] * col, delta[1] * row, delta[2] * thickness)

    def _add_measure(self, view: str, x0: float, y0: float, x1: float, y1: float) -> None:
        if not self.ct_vol or view not in self._plane_frames:
            return
        start = self._image_to_index(view, x0, y0)
        end = self._image_to_index(view, x1, y1)
        if float(np.linalg.norm(end - start)) < 0.5:
            return
        self._measures.append(
            {
                "view": view,
                "normal": self._plane_state(view)["normal"].copy(),
                "a": start,
                "b": end,
                "label": f"{self._index_mm(start, end):.1f} mm",
                "color": QColor(self._measure_color),
            }
        )
        self._sync_measures()

    def _sync_measures(self) -> None:
        if not self.ct_vol:
            for widget in self._views.values():
                widget.set_measures([])
            return
        for name, widget in self._views.items():
            state = self._plane_state(name)
            shown = []
            for item in self._measures:
                if item["view"] != name:
                    continue
                if float(np.dot(item["normal"], state["normal"])) < 0.999:
                    continue
                if abs(float(np.dot(item["a"] - state["origin"], state["normal"]))) > 0.75:
                    continue
                if abs(float(np.dot(item["b"] - state["origin"], state["normal"]))) > 0.75:
                    continue
                shown.append(
                    {
                        "p0": self._index_to_image(name, item["a"]),
                        "p1": self._index_to_image(name, item["b"]),
                        "label": item["label"],
                        "color": item["color"],
                    }
                )
            widget.set_measures(shown)

    def _refresh_views(self) -> None:
        if not self.ct_vol:
            return
        v = self.ct_vol
        origin = np.array([self.pos["x"], self.pos["y"], self.pos["z"]], dtype=np.float64)
        aligned = np.allclose(np.stack([self.mpr_u, self.mpr_v, self.mpr_w]), np.eye(3), atol=1e-3)
        planes = (
            ("axial", self.v_axial, self.mpr_w, f"{int(round(self.pos['z']))+1}/{v.slices}"),
            ("coronal", self.v_coronal, self.mpr_v, f"{int(round(self.pos['y']))+1}/{v.rows}"),
            ("sagittal", self.v_sagittal, self.mpr_u, f"{int(round(self.pos['x']))+1}/{v.cols}"),
        )
        for name, widget, normal, subtitle in planes:
            right, down = self._screen_axes(name, normal)
            if aligned and name == "axial":
                image = self.engine.get_mpr_slice(v, "axial", int(round(self.pos["z"])), self.ww, self.wl, self.invert)
                frame = {"right": right, "down": down, "r0": 0.0, "r1": float(v.cols - 1), "d0": 0.0, "d1": float(v.rows - 1)}
                cross = (self.pos["x"] / max(v.cols - 1, 1), self.pos["y"] / max(v.rows - 1, 1))
            elif aligned and name == "coronal":
                image = self.engine.get_mpr_slice(v, "coronal", int(round(self.pos["y"])), self.ww, self.wl, self.invert)
                frame = {"right": right, "down": down, "r0": 0.0, "r1": float(v.cols - 1), "d0": float(1 - v.slices), "d1": 0.0}
                cross = (self.pos["x"] / max(v.cols - 1, 1), 1.0 - self.pos["z"] / max(v.slices - 1, 1))
            elif aligned and name == "sagittal":
                image = self.engine.get_mpr_slice(v, "sagittal", int(round(self.pos["x"])), self.ww, self.wl, self.invert)
                frame = {"right": right, "down": down, "r0": 0.0, "r1": float(v.rows - 1), "d0": float(1 - v.slices), "d1": 0.0}
                cross = (self.pos["y"] / max(v.rows - 1, 1), 1.0 - self.pos["z"] / max(v.slices - 1, 1))
            else:
                out_w, out_h, anchor_x, anchor_y = self._plane_window(name)
                image, frame, cross = self.engine.sample_oriented_slice(
                    v, origin, right, down, self.ww, self.wl, self.invert,
                    out_w, out_h, anchor_x, anchor_y,
                )
            self._plane_frames[name] = frame
            widget.set_slice(image, subtitle, cross, self._plane_angle(name))
        self._sync_measures()
