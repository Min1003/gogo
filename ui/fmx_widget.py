from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from PyQt5.QtGui import QIcon, QPixmap, QTransform
from core.dicom_engine import DicomEngine
from core.fmx_store import FMXStore
from core.tooth_slot import FMX_SLOTS, classify_tooth_slot, slot_label
from ui.viewer_2d import _ThumbThread

# 0 = 전치(치열 끝), 1 = 구치(교합 쪽). 7칸: 양 끝 대구치, 가운데 전치.
_ARCH_DEPTH = (1.0, 0.68, 0.34, 0.0, 0.34, 0.68, 1.0)
_COLUMNS = 7


class FMXSlotWidget(QFrame):
    pressed = pyqtSignal(str)
    double_clicked = pyqtSignal(dict)

    def __init__(self, slot_name: str, parent=None):
        super().__init__(parent)
        self.slot_name = slot_name
        self.top_item: dict[str, Any] | None = None
        self._pix: QPixmap | None = None
        self._selected = False
        self.setAcceptDrops(False)
        self.setMinimumSize(72, 64)
        self._apply_chrome(False)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 3, 4, 3)
        lay.setSpacing(1)

        top = QHBoxLayout()
        top.setSpacing(2)
        self.hdr = QLabel(slot_label(slot_name))
        self.hdr.setStyleSheet("color:#8aa0be; font-size:11px; font-weight:600; border:none; background:transparent;")
        top.addWidget(self.hdr, stretch=1)
        self.badge = QLabel("")
        self.badge.setStyleSheet(
            "color:#e5edf8; background:#1e3a5f; border:none; border-radius:6px; padding:0px 4px; font-size:10px;"
        )
        self.badge.hide()
        top.addWidget(self.badge)
        lay.addLayout(top)

        self.img_lbl = QLabel()
        self.img_lbl.setAlignment(Qt.AlignCenter)
        self.img_lbl.setStyleSheet("border:none; background:transparent;")
        self.img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.img_lbl, stretch=1)

        self.sub = QLabel("")
        self.sub.setAlignment(Qt.AlignHCenter)
        self.sub.setStyleSheet("color:#64748b; font-size:10px; border:none; background:transparent;")
        lay.addWidget(self.sub)

        for widget in (self.hdr, self.badge, self.img_lbl, self.sub):
            widget.setAttribute(Qt.WA_TransparentForMouseEvents, True)

    def _apply_chrome(self, selected: bool) -> None:
        if selected:
            self.setStyleSheet("QFrame { background:#121c2d; border:2px solid #38bdf8; border-radius:8px; }")
        else:
            self.setStyleSheet(
                "QFrame { background:#0d1421; border:1px solid #1e2d45; border-radius:8px; }"
                "QFrame:hover { border-color:#2563eb; background:#142033; }"
            )

    def set_content(self, item: dict[str, Any] | None, count: int, pixmap: QPixmap | None, selected: bool) -> None:
        self.top_item = item
        self.hdr.setText(slot_label(self.slot_name))
        if count > 0:
            self.badge.setText(f"{count}장")
            self.badge.show()
        else:
            self.badge.hide()
        self.sub.setText((item.get("date") or "") if item else "")
        self._pix = pixmap if pixmap is not None and not pixmap.isNull() else None
        self._selected = selected
        self._rescale()
        self._apply_chrome(selected)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._rescale()

    def _rescale(self) -> None:
        if self._pix is None:
            self.img_lbl.clear()
            return
        box = self.img_lbl.size()
        width = max(box.width(), self.width() - 10)
        height = max(box.height(), 36)
        self.img_lbl.setPixmap(self._pix.scaled(width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.LeftButton:
            self.pressed.emit(self.slot_name)

    def mouseDoubleClickEvent(self, ev) -> None:
        if self.top_item and ev.button() == Qt.LeftButton:
            self.double_clicked.emit(self.top_item)


class ArchMount(QWidget):
    """14칸을 상·하악 7위치 높낮이로 배치한다."""

    def __init__(self, slots: dict[str, FMXSlotWidget], parent=None):
        super().__init__(parent)
        self.slot_widgets = slots
        self.setMinimumHeight(300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self.place()

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self.place()

    def place(self) -> None:
        width = max(self.width(), 1)
        height = max(self.height(), 1)
        margin = 8
        gap_x = 10
        gap_mid = max(18, int(height * 0.045))
        card_w = int((width - margin * 2 - gap_x * (_COLUMNS - 1)) / _COLUMNS)
        card_w = max(84, min(180, card_w))
        band = max(70, (height - margin * 2 - gap_mid) // 2)
        card_h = max(68, min(132, int(band * 0.62)))
        drop = max(0, band - card_h)
        row_w = card_w * _COLUMNS + gap_x * (_COLUMNS - 1)
        origin_x = max(margin, (width - row_w) // 2)
        upper_top = margin
        lower_top = margin + band + gap_mid
        for index, slot in enumerate(FMX_SLOTS):
            widget = self.slot_widgets[slot]
            column = index % _COLUMNS
            depth = _ARCH_DEPTH[column]
            x = origin_x + column * (card_w + gap_x)
            if index < _COLUMNS:
                y = int(upper_top + drop * depth)
            else:
                y = int(lower_top + drop * (1.0 - depth))
            y = max(0, min(y, height - card_h))
            widget.setGeometry(x, y, card_w, card_h)


class FMXWidget(QWidget):
    """상·하악 7위치. 촬영 때 붙인 분류로 장수를 세고, 썸네일 클릭은 확대만 한다."""

    open_single_requested = pyqtSignal(dict)
    pa_requested = pyqtSignal()

    def __init__(self, dicom_engine: DicomEngine, fmx_store: FMXStore, parent=None):
        super().__init__(parent)
        self.engine = dicom_engine
        self.store = fmx_store
        self.chart_no = ""
        self.items: list[dict[str, Any]] = []
        self.fmx_state: dict[str, Any] = {"assignments": {}, "transforms": {}}
        self.selected_image_id: str | None = None
        self.filter_slot: str | None = None
        self._thumb_gen = 0
        self._thumb_thread: _ThumbThread | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(8)

        head = QHBoxLayout()
        hint = QLabel("촬영 위치(#17,18 · #12-22 등)로 장수를 셉니다 · 칸을 누르면 그 위치만 · 썸네일을 누르면 확대")
        hint.setStyleSheet("color:#8aa0be; font-size:11px; padding:2px 4px;")
        head.addWidget(hint, stretch=1)
        btn_pa = QPushButton("PA 촬영")
        btn_pa.setObjectName("AccentBtn")
        btn_pa.clicked.connect(self.pa_requested.emit)
        head.addWidget(btn_pa)
        lay.addLayout(head)

        self.slot_widgets: dict[str, FMXSlotWidget] = {}
        for slot in FMX_SLOTS:
            sw = FMXSlotWidget(slot)
            sw.pressed.connect(self._on_slot_pressed)
            sw.double_clicked.connect(self._emit_open)
            self.slot_widgets[slot] = sw
        self.mount = ArchMount(self.slot_widgets, self)
        for sw in self.slot_widgets.values():
            sw.setParent(self.mount)
        lay.addWidget(self.mount, stretch=1)

        self.thumb_bar = QWidget()
        self.thumb_bar.setAutoFillBackground(True)
        thumb_row = QHBoxLayout(self.thumb_bar)
        thumb_row.setContentsMargins(0, 0, 0, 0)
        thumb_row.setSpacing(6)
        self.btn_clear_filter = QPushButton("필터해제")
        self.btn_clear_filter.setObjectName("ToolBtn")
        self.btn_clear_filter.setFixedWidth(72)
        self.btn_clear_filter.setFixedHeight(96)
        self.btn_clear_filter.hide()
        self.btn_clear_filter.clicked.connect(self._clear_filter)
        thumb_row.addWidget(self.btn_clear_filter)

        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListWidget.IconMode)
        self.thumb_list.setFlow(QListWidget.LeftToRight)
        self.thumb_list.setWrapping(False)
        self.thumb_list.setMovement(QListWidget.Static)
        self.thumb_list.setDragEnabled(False)
        self.thumb_list.setDragDropMode(QAbstractItemView.NoDragDrop)
        self.thumb_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.thumb_list.setIconSize(QSize(110, 70))
        self.thumb_list.setGridSize(QSize(130, 96))
        self.thumb_list.setFixedHeight(110)
        self.thumb_list.setStyleSheet(
            "QListWidget { background:#070b12; border:none; }"
            "QListWidget::item { color:#8aa0be; padding:2px; }"
            "QListWidget::item:selected { background:#121c2d; color:#e5edf8; border:2px solid #2563eb; border-radius:4px; }"
        )
        self.thumb_list.itemClicked.connect(self._on_thumb_clicked)
        thumb_row.addWidget(self.thumb_list, stretch=1)
        lay.addWidget(self.thumb_bar)

    def set_data(self, chart_no: str, items: list[dict[str, Any]]) -> None:
        keep_filter = self.filter_slot if chart_no == self.chart_no else None
        self.chart_no = chart_no
        self.items = items or []
        self.fmx_state = self.store.get_patient_fmx(chart_no) if chart_no else {"assignments": {}, "transforms": {}}
        self.selected_image_id = None
        self.filter_slot = keep_filter if keep_filter in FMX_SLOTS else None
        self._render(fill_missing=True)
        self.mount.place()
        self.thumb_bar.raise_()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self.thumb_bar.raise_()

    def selected_item(self) -> dict[str, Any] | None:
        by_id = {it["id"]: it for it in self.items}
        if self.selected_image_id and self.selected_image_id in by_id:
            return by_id[self.selected_image_id]
        if self.filter_slot:
            group = self._items_in_slot(self.filter_slot)
            if group:
                return group[0]
        for slot in FMX_SLOTS:
            group = self._items_in_slot(slot)
            if group:
                return group[0]
        return self.items[0] if self.items else None

    def apply_transform(self, action: str) -> None:
        if not self.selected_image_id or not self.chart_no:
            return
        cur = dict(self.fmx_state.get("transforms", {}).get(self.selected_image_id) or {"rotate": 0, "flip_h": False, "flip_v": False})
        if action == "rotL":
            cur["rotate"] = (cur["rotate"] - 90) % 360
        elif action == "rotR":
            cur["rotate"] = (cur["rotate"] + 90) % 360
        elif action == "flipH":
            cur["flip_h"] = not cur["flip_h"]
        elif action == "flipV":
            cur["flip_v"] = not cur["flip_v"]
        elif action == "resetImg":
            cur = {"rotate": 0, "flip_h": False, "flip_v": False}
        else:
            return
        self.store.save_transform(self.chart_no, self.selected_image_id, cur["rotate"], cur["flip_h"], cur["flip_v"])
        self.fmx_state = self.store.get_patient_fmx(self.chart_no)
        self._render(fill_missing=False)

    def _emit_open(self, item: dict[str, Any]) -> None:
        if isinstance(item, dict) and item.get("id"):
            self.open_single_requested.emit(item)

    def _on_thumb_clicked(self, li: QListWidgetItem) -> None:
        data = li.data(Qt.UserRole) if li is not None else None
        if isinstance(data, dict):
            self._emit_open(data)

    def _on_slot_pressed(self, slot: str) -> None:
        self.filter_slot = slot
        group = self._items_in_slot(slot)
        self.selected_image_id = group[0]["id"] if group else None
        self._render(fill_missing=False)

    def _clear_filter(self) -> None:
        self.filter_slot = None
        self._render(fill_missing=False)

    def _slot_of(self, item: dict[str, Any]) -> str:
        slot = item.get("tooth_slot") or ""
        if slot in FMX_SLOTS:
            return slot
        name = Path(str(item.get("file_path") or "")).name
        found = classify_tooth_slot(
            item.get("description") or "",
            item.get("series_desc") or "",
            item.get("comments") or "",
            name,
        )
        return found if found in FMX_SLOTS else ""

    def _items_in_slot(self, slot: str) -> list[dict[str, Any]]:
        return [it for it in self.items if self._slot_of(it) == slot]

    def _visible_items(self) -> list[dict[str, Any]]:
        if not self.filter_slot:
            return list(self.items)
        return self._items_in_slot(self.filter_slot)

    def _render(self, fill_missing: bool = False) -> None:
        transforms = self.fmx_state.get("transforms") or {}

        for slot, sw in self.slot_widgets.items():
            group = self._items_in_slot(slot)
            if group:
                top = group[0]
                pix = None
                try:
                    thumb = self.engine.peek_thumbnail(top)
                    pix = QPixmap(thumb) if thumb else None
                    tf_info = transforms.get(top["id"])
                    if tf_info and pix is not None and not pix.isNull():
                        tf = QTransform()
                        tf.rotate(tf_info.get("rotate", 0))
                        tf.scale(-1 if tf_info.get("flip_h") else 1, -1 if tf_info.get("flip_v") else 1)
                        pix = pix.transformed(tf, Qt.FastTransformation)
                except Exception:
                    pass
                sw.set_content(top, len(group), pix, selected=(self.filter_slot == slot))
            else:
                sw.set_content(None, 0, None, selected=(self.filter_slot == slot))

        self.btn_clear_filter.setVisible(self.filter_slot is not None)
        self.thumb_list.clear()
        for it in self._visible_items():
            li = QListWidgetItem(it.get("datetime") or it.get("date") or slot_label(self._slot_of(it)))
            li.setData(Qt.UserRole, it)
            thumb = ""
            try:
                thumb = self.engine.peek_thumbnail(it)
            except Exception:
                thumb = ""
            if thumb:
                li.setIcon(QIcon(thumb))
            self.thumb_list.addItem(li)
        self.thumb_bar.raise_()
        if fill_missing:
            self._start_thumb_fill()

    def _start_thumb_fill(self) -> None:
        if self._thumb_thread is not None:
            self._thumb_thread.stop()
        missing = [it for it in self.items if not self.engine.peek_thumbnail(it)]
        if not missing:
            return
        self._thumb_gen += 1
        thread = _ThumbThread(self.engine, missing, self._thumb_gen)
        thread.ready.connect(self._on_thumb_ready)
        self._thumb_thread = thread
        thread.start()

    def _on_thumb_ready(self, generation: int, _image_id: str, _path: str) -> None:
        if generation != self._thumb_gen:
            return
        self._render(fill_missing=False)
