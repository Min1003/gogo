from __future__ import annotations

import math
from typing import Any

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF, QTransform
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.dicom_engine import DicomEngine
from ui.theme import numpy_to_qpixmap

try:
    import cv2
except ImportError:
    cv2 = None


def spacing_pair(pixel_spacing) -> tuple[float, float]:
    """Return (row_mm, col_mm). A single known axis is used for both."""
    row = col = 0.0
    if pixel_spacing and len(pixel_spacing) >= 2:
        try:
            row, col = float(pixel_spacing[0]), float(pixel_spacing[1])
        except (TypeError, ValueError):
            row = col = 0.0
    if row <= 0 < col:
        row = col
    elif col <= 0 < row:
        col = row
    return row, col


def measurement_label(dx: float, dy: float, pixel_spacing) -> str:
    """Length from image pixels. Calibrated images use mm; others stay in px."""
    row, col = spacing_pair(pixel_spacing)
    if row > 0 and col > 0:
        return f"{math.hypot(dx * col, dy * row):.1f} mm"
    return f"{math.hypot(dx, dy):.0f} px"


class _ImageLoadThread(QThread):
    loaded = pyqtSignal(str, object, object)
    failed = pyqtSignal(str, str)

    def __init__(self, engine: DicomEngine, item: dict[str, Any]):
        super().__init__()
        self.engine = engine
        self.item = item

    def run(self) -> None:
        try:
            arr = self.engine.load_2d_array(self.item)
            self.loaded.emit(self.item["id"], self.item, arr)
        except Exception as exc:
            self.failed.emit(self.item["id"], str(exc))


class _ThumbThread(QThread):
    ready = pyqtSignal(int, str, str)

    def __init__(self, engine: DicomEngine, items: list[dict[str, Any]], generation: int):
        super().__init__()
        self.engine = engine
        self.items = items
        self.generation = generation
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        for item in self.items:
            if self._stop:
                return
            if self.engine.peek_thumbnail(item):
                continue
            try:
                path = self.engine.ensure_thumbnail(item)
            except Exception:
                continue
            self.ready.emit(self.generation, item["id"], path)


class Canvas2D(QWidget):
    """High-speed native QPainter 2D medical viewport with Pan/Zoom/W-L/Filters & mm Measurements."""

    activated = pyqtSignal(object)
    filters_changed = pyqtSignal(bool, bool)
    navigate_requested = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)

        self.item: dict[str, Any] | None = None
        self._raw_arr: np.ndarray | None = None
        self._pixmap: QPixmap | None = None

        self.scale = 1.0
        self.tx = 0.0
        self.ty = 0.0
        self.rotate = 0
        self.flip_h = False
        self.flip_v = False
        self.invert = False
        self.sharpen = False
        self.brightness = 0.0   # -100 .. +100
        self.contrast = 1.0     # 0.2 .. 3.0

        self.tool = "pan"
        self.color = QColor("#facc15")
        self.annotations: list[dict[str, Any]] = []
        self._active_anno: dict[str, Any] | None = None
        self._dragging = False
        self._last_pos = QPointF()
        self.is_active_vp = False
        self.pending_id = ""
        self._follow_resize = True
        self._preserve_filters = False
        self._scroll_navigates = False
        self._wheel_acc = 0
        self.set_tool("pan")

    def set_scroll_navigates(self, enabled: bool) -> None:
        self._scroll_navigates = enabled

    def set_tool(self, tool: str) -> None:
        if tool != self.tool:
            self._active_anno = None
            self._dragging = False
        self.tool = tool
        cursors = {
            "pan": Qt.OpenHandCursor,
            "zoom": Qt.SizeVerCursor,
            "wl": Qt.SizeAllCursor,
        }
        self.setCursor(cursors.get(tool, Qt.CrossCursor))
        self.update()

    def set_image(self, item: dict[str, Any] | None, arr: np.ndarray | None) -> None:
        preserve = self._preserve_filters
        saved = (self.sharpen, self.invert, self.brightness, self.contrast)
        self._preserve_filters = False
        self.item = item
        self._raw_arr = arr
        self.annotations.clear()
        self._active_anno = None
        self.reset_state(fit_now=False)
        if preserve:
            self.sharpen, self.invert, self.brightness, self.contrast = saved
            self._rebuild_pixmap()
            self.filters_changed.emit(self.sharpen, self.invert)
        self.fit()

    def reset_state(self, fit_now: bool = True) -> None:
        self.rotate = 0
        self.flip_h = False
        self.flip_v = False
        self.invert = False
        self.sharpen = False
        self.brightness = 0.0
        self.contrast = 1.0
        self._rebuild_pixmap()
        self.filters_changed.emit(self.sharpen, self.invert)
        if fit_now:
            self.fit()
        else:
            self.update()

    def fit(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            self.update()
            return
        w, h = self.width(), self.height()
        iw = self._pixmap.width() if self.rotate % 180 == 0 else self._pixmap.height()
        ih = self._pixmap.height() if self.rotate % 180 == 0 else self._pixmap.width()
        self.scale = min(w / max(iw, 1), h / max(ih, 1)) * 0.96
        self.tx = w / 2.0
        self.ty = h / 2.0
        self._follow_resize = True
        self.update()

    def apply_action(self, action: str, checked: bool | None = None) -> None:
        if action == "fit":
            self.fit()
        elif action == "rotL":
            self.rotate = (self.rotate - 90) % 360
            self.update()
        elif action == "rotR":
            self.rotate = (self.rotate + 90) % 360
            self.update()
        elif action == "flipH":
            self.flip_h = not self.flip_h
            self.update()
        elif action == "flipV":
            self.flip_v = not self.flip_v
            self.update()
        elif action == "invert":
            self.invert = (not self.invert) if checked is None else bool(checked)
            self._rebuild_pixmap()
            self.filters_changed.emit(self.sharpen, self.invert)
            self.update()
        elif action == "sharpen":
            self.sharpen = (not self.sharpen) if checked is None else bool(checked)
            self._rebuild_pixmap()
            self.filters_changed.emit(self.sharpen, self.invert)
            self.update()
        elif action == "resetImg":
            self.reset_state(True)
        elif action == "undo":
            if self.annotations:
                self.annotations.pop()
                self.update()
        elif action == "clearAnno":
            self.annotations.clear()
            self._active_anno = None
            self.update()

    def _rebuild_pixmap(self) -> None:
        if self._raw_arr is None:
            self._pixmap = None
            return
        arr = self._raw_arr
        if self.contrast != 1.0 or self.brightness != 0.0 or self.invert or self.sharpen:
            # Fast vectorized LUT for 8-bit brightness/contrast/invert
            lut = np.arange(256, dtype=np.float32)
            lut = (lut - 127.5) * self.contrast + 127.5 + self.brightness
            lut = np.clip(lut, 0, 255).astype(np.uint8)
            if self.invert:
                lut = 255 - lut
            proc = lut[arr]
            if self.sharpen and cv2 is not None:
                blur = cv2.GaussianBlur(proc, (0, 0), 1.2)
                proc = cv2.addWeighted(proc, 1.85, blur, -0.85, 0)
            self._pixmap = numpy_to_qpixmap(proc)
        else:
            self._pixmap = numpy_to_qpixmap(arr)

    def _screen_to_img(self, sx: float, sy: float) -> QPointF:
        if self._pixmap is None:
            return QPointF(0, 0)
        x = (sx - self.tx) / max(self.scale, 1e-5)
        y = (sy - self.ty) / max(self.scale, 1e-5)
        rad = math.radians(-self.rotate)
        c, s = math.cos(rad), math.sin(rad)
        rx = x * c - y * s
        ry = x * s + y * c
        if self.flip_h:
            rx = -rx
        if self.flip_v:
            ry = -ry
        return QPointF(rx + self._pixmap.width() / 2.0, ry + self._pixmap.height() / 2.0)

    def _img_to_screen(self, pt: QPointF) -> QPointF:
        if self._pixmap is None:
            return QPointF(0, 0)
        x = pt.x() - self._pixmap.width() / 2.0
        y = pt.y() - self._pixmap.height() / 2.0
        if self.flip_h:
            x = -x
        if self.flip_v:
            y = -y
        rad = math.radians(self.rotate)
        c, s = math.cos(rad), math.sin(rad)
        rx = x * c - y * s
        ry = x * s + y * c
        return QPointF(rx * self.scale + self.tx, ry * self.scale + self.ty)

    def wheelEvent(self, ev) -> None:
        if self._scroll_navigates:
            self._wheel_acc += ev.angleDelta().y()
            step = 0
            while self._wheel_acc >= 120:
                self._wheel_acc -= 120
                step -= 1
            while self._wheel_acc <= -120:
                self._wheel_acc += 120
                step += 1
            if step:
                self.navigate_requested.emit(step)
            ev.accept()
            return
        if self._pixmap is None:
            return
        pos = ev.pos()
        factor = 1.12 if ev.angleDelta().y() > 0 else 0.89
        nxt = max(0.08, min(25.0, self.scale * factor))
        ratio = nxt / self.scale
        self.tx = pos.x() - (pos.x() - self.tx) * ratio
        self.ty = pos.y() - (pos.y() - self.ty) * ratio
        self.scale = nxt
        self._follow_resize = False
        self.update()

    def mousePressEvent(self, ev) -> None:
        self.activated.emit(self)
        if self._pixmap is None or ev.button() != Qt.LeftButton:
            return
        self._dragging = True
        self._last_pos = QPointF(ev.pos())

        if self.tool == "pan":
            self.setCursor(Qt.ClosedHandCursor)
        if self.tool in ("freehand", "line", "arrow", "circle", "ruler", "angle"):
            self.grabMouse()
            pt = self._screen_to_img(ev.x(), ev.y())
            if self.tool == "angle" and self._active_anno and len(self._active_anno["pts"]) == 2:
                self._active_anno["pts"].append(pt)
                self.annotations.append(self._active_anno)
                self._active_anno = None
                self._dragging = False
                self.update()
                return
            self._active_anno = {"type": self.tool, "color": QColor(self.color), "pts": [pt]}
            if self.tool != "freehand":
                self._active_anno["pts"].append(pt)
            self.update()

    def mouseMoveEvent(self, ev) -> None:
        if not self._dragging or self._pixmap is None:
            return
        cur = QPointF(ev.pos())
        dx = cur.x() - self._last_pos.x()
        dy = cur.y() - self._last_pos.y()
        self._last_pos = cur

        if self.tool == "pan":
            self.tx += dx
            self.ty += dy
            self._follow_resize = False
        elif self.tool == "zoom":
            self.scale = max(0.08, min(25.0, self.scale * (1.0 - dy * 0.006)))
            self._follow_resize = False
        elif self.tool == "wl":
            self.contrast = max(0.2, min(3.0, self.contrast + dx * 0.008))
            self.brightness = max(-100.0, min(100.0, self.brightness - dy * 0.5))
            self._rebuild_pixmap()
        elif self._active_anno is not None:
            pt = self._screen_to_img(cur.x(), cur.y())
            if self._active_anno["type"] == "freehand":
                self._active_anno["pts"].append(pt)
            else:
                self._active_anno["pts"][-1] = pt
        self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if self.mouseGrabber() is self:
            self.releaseMouse()
        if self.tool == "pan":
            self.setCursor(Qt.OpenHandCursor)
        if not self._dragging:
            return
        self._dragging = False
        if self._active_anno and self._active_anno["type"] != "angle":
            pts = self._active_anno["pts"]
            if len(pts) >= 2 and (self._active_anno["type"] == "freehand" or abs(pts[-1].x() - pts[0].x()) + abs(pts[-1].y() - pts[0].y()) > 0.5):
                self.annotations.append(self._active_anno)
            self._active_anno = None
            self.update()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self._pixmap is None or self._pixmap.isNull():
            return
        old = ev.oldSize()
        if self._follow_resize or old.width() <= 1 or old.height() <= 1:
            self.fit()
            return
        sx = self.width() / float(old.width())
        sy = self.height() / float(old.height())
        factor = min(sx, sy)
        if factor <= 0:
            return
        self.scale = max(0.08, min(25.0, self.scale * factor))
        self.tx = self.width() / 2.0 - (old.width() / 2.0 - self.tx) * factor
        self.ty = self.height() / 2.0 - (old.height() / 2.0 - self.ty) * factor
        self.update()

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#000000"))

        border_col = QColor("#2563eb") if self.is_active_vp else QColor("#1e2d45")
        if self._pixmap is None or self._pixmap.isNull():
            p.setPen(QColor("#8aa0be"))
            p.drawText(self.rect(), Qt.AlignCenter, "차트번호를 검색하거나 덴트웹에서 환자를 선택하세요.")
            p.setPen(QPen(border_col, 1))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
            return

        p.save()
        tf = QTransform()
        tf.translate(self.tx, self.ty)
        tf.rotate(self.rotate)
        tf.scale(-self.scale if self.flip_h else self.scale, -self.scale if self.flip_v else self.scale)
        p.setTransform(tf)
        p.drawPixmap(int(-self._pixmap.width() / 2), int(-self._pixmap.height() / 2), self._pixmap)
        p.restore()

        # Draw annotations
        all_annos = self.annotations + ([self._active_anno] if self._active_anno else [])
        for a in all_annos:
            self._draw_annotation(p, a)

        # HUD Overlays
        p.setFont(QFont("Malgun Gothic", 9))
        p.setPen(QColor("#cbd5e1"))
        if self.item:
            tl = f"{self.item.get('description') or self.item.get('modality', '').upper()} · {self.item.get('datetime', '')}"
            p.drawText(10, 20, tl)
            row_mm, col_mm = spacing_pair(self.item.get("pixel_spacing"))
            ps_txt = f" · {row_mm:.4f} mm/px" if row_mm > 0 else ""
            bl = f"{self._pixmap.width()}×{self._pixmap.height()}{ps_txt}"
            p.setPen(QColor("#8aa0be"))
            p.drawText(10, self.height() - 10, bl)
            extra = []
            if self.item.get("kvp"):
                extra.append(f"{self.item['kvp']} kV")
            if self.item.get("ma"):
                extra.append(f"{self.item['ma']} mA")
            if extra:
                p.drawText(10, self.height() - 26, " · ".join(extra))
            if self.item.get("modality") == "panorama":
                p.setPen(QColor("#e5edf8"))
                p.setFont(QFont("Malgun Gothic", 16, QFont.Bold))
                p.drawText(12, self.height() - 36, "R")
        p.setPen(QColor("#cbd5e1"))
        p.setFont(QFont("Malgun Gothic", 9))
        p.drawText(self.width() - 55, 20, f"{int(self.scale * 100)}%")

        p.setPen(QPen(border_col, 2 if self.is_active_vp else 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    def _draw_annotation(self, p: QPainter, a: dict[str, Any]) -> None:
        pts = a["pts"]
        if len(pts) < 2:
            return
        spts = [self._img_to_screen(pt) for pt in pts]
        p.setPen(QPen(a["color"], 2))
        p.setBrush(Qt.NoBrush)
        t = a["type"]
        if t == "freehand":
            for i in range(1, len(spts)):
                p.drawLine(spts[i - 1], spts[i])
        elif t in ("line", "ruler"):
            p.drawLine(spts[0], spts[1])
            if t == "ruler":
                dx, dy = pts[1].x() - pts[0].x(), pts[1].y() - pts[0].y()
                label = measurement_label(dx, dy, (self.item or {}).get("pixel_spacing"))
                mid = (spts[0] + spts[1]) / 2.0
                self._draw_label(p, QPointF(mid.x() + 6, mid.y() - 6), label, a["color"])
        elif t == "arrow":
            p.drawLine(spts[0], spts[1])
            ang = math.atan2(spts[1].y() - spts[0].y(), spts[1].x() - spts[0].x())
            hl = 12
            poly = QPolygonF(
                [
                    spts[1],
                    QPointF(spts[1].x() - hl * math.cos(ang - 0.45), spts[1].y() - hl * math.sin(ang - 0.45)),
                    QPointF(spts[1].x() - hl * math.cos(ang + 0.45), spts[1].y() - hl * math.sin(ang + 0.45)),
                ]
            )
            p.save()
            p.setBrush(a["color"])
            p.drawPolygon(poly)
            p.restore()
        elif t == "circle":
            r = math.hypot(spts[1].x() - spts[0].x(), spts[1].y() - spts[0].y())
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QRectF(spts[0].x() - r, spts[0].y() - r, r * 2, r * 2))
        elif t == "angle":
            for i in range(1, len(spts)):
                p.drawLine(spts[i - 1], spts[i])
            if len(pts) == 3:
                v1 = (pts[0].x() - pts[1].x(), pts[0].y() - pts[1].y())
                v2 = (pts[2].x() - pts[1].x(), pts[2].y() - pts[1].y())
                dot = v1[0] * v2[0] + v1[1] * v2[1]
                mag = (math.hypot(*v1) * math.hypot(*v2)) or 1.0
                deg = math.degrees(math.acos(max(-1.0, min(1.0, dot / mag))))
                self._draw_label(p, QPointF(spts[1].x() + 8, spts[1].y() - 8), f"{deg:.1f}°", a["color"])

    def _draw_label(self, p: QPainter, pos: QPointF, text: str, color: QColor) -> None:
        p.save()
        p.setFont(QFont("Malgun Gothic", 10, QFont.Bold))
        rect = p.fontMetrics().boundingRect(text)
        box = QRectF(pos.x(), pos.y() - rect.height(), rect.width() + 10, rect.height() + 6)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(7, 11, 18, 220))
        p.drawRoundedRect(box, 3, 3)
        p.setPen(color)
        p.drawText(box, Qt.AlignCenter, text)
        p.restore()


class Viewer2DPanel(QWidget):
    """2D Viewer Panel with primary/secondary split compare + bottom thumbnail strip."""

    filters_changed = pyqtSignal(bool, bool)

    def __init__(self, dicom_engine: DicomEngine, parent=None):
        super().__init__(parent)
        self.engine = dicom_engine
        self.items: list[dict[str, Any]] = []
        self.compare_mode = False
        self._thumb_gen = 0
        self._thumb_thread: _ThumbThread | None = None
        self._image_threads: list[_ImageLoadThread] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.splitter = QSplitter(Qt.Horizontal)
        self.vp_primary = Canvas2D()
        self.vp_secondary = Canvas2D()
        self.vp_primary.is_active_vp = True
        self.active_vp = self.vp_primary

        self.vp_primary.activated.connect(self._set_active_vp)
        self.vp_secondary.activated.connect(self._set_active_vp)
        self.vp_primary.filters_changed.connect(self.filters_changed)
        self.vp_secondary.filters_changed.connect(self.filters_changed)
        self.vp_primary.navigate_requested.connect(lambda step: self._step_item(self.vp_primary, step))
        self.vp_secondary.navigate_requested.connect(lambda step: self._step_item(self.vp_secondary, step))

        self.splitter.addWidget(self.vp_primary)
        self.splitter.addWidget(self.vp_secondary)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.vp_secondary.hide()
        layout.addWidget(self.splitter, stretch=1)

        # Bottom thumbnail strip
        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListWidget.IconMode)
        self.thumb_list.setFlow(QListWidget.LeftToRight)
        self.thumb_list.setWrapping(False)
        self.thumb_list.setResizeMode(QListWidget.Adjust)
        self.thumb_list.setIconSize(QSize(116, 72))
        self.thumb_list.setGridSize(QSize(130, 96))
        self.thumb_list.setFixedHeight(112)
        self.thumb_list.setMovement(QListWidget.Static)
        self.thumb_list.setStyleSheet(
            "QListWidget { background:#070b12; border:none; }"
            "QListWidget::item { color:#8aa0be; padding:2px; }"
            "QListWidget::item:selected { background:#121c2d; color:#e5edf8; border:2px solid #2563eb; border-radius:4px; }"
        )
        self.thumb_list.itemClicked.connect(self._on_thumb_clicked)
        layout.addWidget(self.thumb_list)

    def _set_active_vp(self, vp: Canvas2D) -> None:
        self.active_vp = vp
        self.vp_primary.is_active_vp = vp is self.vp_primary
        self.vp_secondary.is_active_vp = vp is self.vp_secondary
        self.vp_primary.update()
        self.vp_secondary.update()

    def set_compare_mode(self, enabled: bool) -> None:
        self.compare_mode = enabled
        self.vp_secondary.setVisible(enabled)
        total = max(self.splitter.width(), 2)
        if enabled:
            half = total // 2
            self.splitter.setSizes([half, total - half])
            if len(self.items) > 1 and self.vp_secondary.item is None:
                self.load_item_into(self.items[1], self.vp_secondary)
        else:
            self.splitter.setSizes([total, 0])
        QTimer.singleShot(0, self._fit_visible)

    def _fit_visible(self) -> None:
        self.vp_primary.fit()
        if self.compare_mode:
            self.vp_secondary.fit()

    def set_scroll_navigates(self, enabled: bool) -> None:
        self.vp_primary.set_scroll_navigates(enabled)
        self.vp_secondary.set_scroll_navigates(enabled)

    def _step_item(self, vp: Canvas2D, step: int) -> None:
        if not self.items or not step:
            return
        current_id = (vp.item or {}).get("id")
        idx = next((i for i, it in enumerate(self.items) if it.get("id") == current_id), 0)
        nxt = max(0, min(len(self.items) - 1, idx + step))
        if self.items[nxt].get("id") == current_id:
            return
        self.thumb_list.blockSignals(True)
        self.thumb_list.setCurrentRow(nxt)
        self.thumb_list.blockSignals(False)
        self.load_item_into(self.items[nxt], vp)

    def set_tool(self, tool: str) -> None:
        self.vp_primary.set_tool(tool)
        self.vp_secondary.set_tool(tool)

    def set_color(self, hex_color: str) -> None:
        self.vp_primary.color = QColor(hex_color)
        self.vp_secondary.color = QColor(hex_color)

    def apply_action(self, action: str, checked: bool | None = None) -> None:
        self.active_vp.apply_action(action, checked)

    def set_items(self, items: list[dict[str, Any]], select_item: dict[str, Any] | None = None) -> None:
        self.items = items or []
        self.thumb_list.clear()
        for it in self.items:
            li = QListWidgetItem(it.get("datetime") or it.get("date") or "")
            li.setData(Qt.UserRole, it)
            tp = self.engine.peek_thumbnail(it)
            if tp:
                li.setIcon(QIcon(tp))
            self.thumb_list.addItem(li)
        self._start_thumb_fill()

        if select_item:
            self.load_item_into(select_item, self.vp_primary)
        elif self.items:
            self.thumb_list.setCurrentRow(0)
            self.load_item_into(self.items[0], self.vp_primary)
            if self.compare_mode and len(self.items) > 1:
                self.load_item_into(self.items[1], self.vp_secondary)
        else:
            self.vp_primary.set_image(None, None)
            self.vp_secondary.set_image(None, None)

    def _start_thumb_fill(self) -> None:
        if self._thumb_thread is not None:
            self._thumb_thread.stop()
        self._thumb_gen += 1
        missing = [it for it in self.items if not self.engine.peek_thumbnail(it)]
        if not missing:
            return
        thread = _ThumbThread(self.engine, missing, self._thumb_gen)
        thread.ready.connect(self._on_thumb_ready)
        self._thumb_thread = thread
        thread.start()

    def _on_thumb_ready(self, generation: int, image_id: str, path: str) -> None:
        if generation != self._thumb_gen or not path:
            return
        icon = QIcon(path)
        for row in range(self.thumb_list.count()):
            li = self.thumb_list.item(row)
            data = li.data(Qt.UserRole) or {}
            if data.get("id") == image_id:
                li.setIcon(icon)
                break

    def _on_thumb_clicked(self, li: QListWidgetItem) -> None:
        it = li.data(Qt.UserRole)
        if it:
            target = self.active_vp if self.compare_mode else self.vp_primary
            self.load_item_into(it, target)

    def load_item_into(self, item: dict[str, Any], vp: Canvas2D) -> None:
        vp.pending_id = item.get("id", "")
        thread = _ImageLoadThread(self.engine, item)
        thread.loaded.connect(lambda image_id, loaded_item, arr, target=vp: self._on_image_loaded(target, image_id, loaded_item, arr))
        thread.failed.connect(lambda image_id, err, target=vp: self._on_image_failed(target, image_id, err))
        self._image_threads.append(thread)
        self._image_threads = [th for th in self._image_threads if th.isRunning() or th is thread]
        thread.start()

    def _on_image_loaded(self, vp: Canvas2D, image_id: str, item: dict[str, Any], arr: np.ndarray) -> None:
        if vp.pending_id != image_id:
            return
        vp.set_image(item, arr)

    def _on_image_failed(self, vp: Canvas2D, image_id: str, err: str) -> None:
        if vp.pending_id != image_id:
            return
        vp.set_image(None, None)
