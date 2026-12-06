from __future__ import annotations

from typing import Any

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.dentweb_watcher import DentWebWatcherThread
from core.dicom_engine import DicomEngine, normalize_chart_no
from core.fmx_store import FMXStore
from core.willmaster_bridge import launch_willcamera, launch_willmaster
from ui.ct_widget import CTViewerWidget
from ui.fmx_widget import FMXWidget
from ui.viewer_2d import Viewer2DPanel


class PatientLoadWorker(QThread):
    loaded = pyqtSignal(int, dict)
    failed = pyqtSignal(int, str)

    def __init__(self, engine: DicomEngine, chart_no: str, generation: int):
        super().__init__()
        self.engine = engine
        self.chart_no = chart_no
        self.generation = generation

    def run(self) -> None:
        try:
            data = self.engine.get_patient_studies(self.chart_no)
            self.loaded.emit(self.generation, data)
        except Exception as e:
            self.failed.emit(self.generation, str(e))


class MainWindow(QMainWindow):
    """Hanseoul native image viewer."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("Hanseoul")
        self.resize(1520, 920)

        self.engine = DicomEngine(
            root_path=cfg["dicom"]["root_path"],
            enable_cache=bool(cfg["dicom"].get("enable_local_cache", True)),
        )
        self.fmx_store = FMXStore()

        self.current_patient: dict[str, str] | None = None
        self.current_studies: dict[str, Any] | None = None
        self.active_tab = "panorama"
        self.fmx_mode = False
        self._load_gen = 0
        self._load_worker: PatientLoadWorker | None = None

        self._build_ui()

        # Background indexing & DentWeb auto-sync thread
        self.engine.build_index_async()
        self.watcher = DentWebWatcherThread(cfg.get("dentweb") or {}, self)
        self.watcher.patient_changed.connect(self._on_dentweb_patient)
        self.watcher.status_changed.connect(self._on_dentweb_status)
        self.btn_sync.toggled.connect(self.watcher.set_enabled)
        self.watcher.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Create stage widgets first so topbar/sidebar signals can connect safely
        self.stage_stack = QStackedWidget()
        self.viewer_2d = Viewer2DPanel(self.engine)
        self.fmx_widget = FMXWidget(self.engine, self.fmx_store)
        self.fmx_widget.open_single_requested.connect(self._open_single_pa)
        self.fmx_widget.pa_requested.connect(self._open_willmaster)
        self.ct_widget = CTViewerWidget(self.engine)

        self.stage_stack.addWidget(self.viewer_2d)   # 0: 2D Viewer
        self.stage_stack.addWidget(self.fmx_widget)  # 1: 7+7 position FMX
        self.stage_stack.addWidget(self.ct_widget)   # 2: CT MPR / Dental

        root.addWidget(self._build_topbar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_sidebar())
        body.addWidget(self.stage_stack, stretch=1)

        root.addLayout(body, stretch=1)

        self.toast = QLabel(central)
        self.toast.setStyleSheet(
            "background:#121c2d; color:#e5edf8; border:1px solid #2563eb; "
            "border-radius:8px; padding:8px 14px;"
        )
        self.toast.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self.toast.hide)

        self._update_stage_visibility()

    def _build_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(52)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)

        logo = QLabel("Hanseoul")
        logo.setObjectName("BrandLogo")
        lay.addWidget(logo)

        # Patient Badge
        pill = QFrame()
        pill.setObjectName("PatientPill")
        pl = QHBoxLayout(pill)
        pl.setContentsMargins(10, 4, 12, 4)
        pl.setSpacing(8)
        self.lbl_sync_dot = QLabel("●")
        self.lbl_sync_dot.setStyleSheet("color:#64748b; font-size:10px;")
        self.lbl_patient_name = QLabel("환자 미선택")
        self.lbl_patient_name.setObjectName("PatientName")
        self.lbl_patient_meta = QLabel("차트번호 검색 또는 덴트웹 선택")
        self.lbl_patient_meta.setObjectName("PatientMeta")
        pl.addWidget(self.lbl_sync_dot)
        pl.addWidget(self.lbl_patient_name)
        pl.addWidget(self.lbl_patient_meta)
        lay.addWidget(pill)

        btn_refresh = QPushButton("↻")
        btn_refresh.setFixedWidth(32)
        btn_refresh.setToolTip("현재 환자 새로고침")
        btn_refresh.clicked.connect(self._reload_current_patient)
        lay.addWidget(btn_refresh)

        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("차트번호 / 환자명 검색 (Enter)")
        self.edt_search.setFixedWidth(220)
        self.edt_search.returnPressed.connect(self._on_search_enter)
        lay.addWidget(self.edt_search)

        lay.addStretch(1)

        # Center 5 Modality Tabs
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tab_btns: dict[str, QPushButton] = {}
        tab_defs = [
            ("panorama", "파노라마"),
            ("cephalo", "세팔로"),
            ("intraoral", "구강센서"),
            ("camera", "구강카메라"),
            ("ct", "CT"),
            ("ct_capture", "CT 캡쳐"),
        ]
        for key, label in tab_defs:
            btn = QPushButton(f"{label}  0")
            btn.setObjectName("TabBtn")
            btn.setCheckable(True)
            btn.setProperty("base_label", label)
            if key == "panorama":
                btn.setChecked(True)
            btn.clicked.connect(lambda _c, k=key: self._select_tab(k))
            self.tab_group.addButton(btn)
            self.tab_btns[key] = btn
            lay.addWidget(btn)

        lay.addStretch(1)

        # Right Controls
        self.btn_compare = QPushButton("2분할 비교")
        self.btn_compare.setCheckable(True)
        self.btn_compare.toggled.connect(self.viewer_2d.set_compare_mode)
        lay.addWidget(self.btn_compare)

        self.btn_camera = QPushButton("📷 카메라 촬영")
        self.btn_camera.setObjectName("AccentBtn")
        self.btn_camera.clicked.connect(self._open_willcamera)
        lay.addWidget(self.btn_camera)

        self.btn_sync = QPushButton("● 자동연동")
        self.btn_sync.setObjectName("SyncBtn")
        self.btn_sync.setCheckable(True)
        sync_on = bool(self.cfg.get("dentweb", {}).get("enabled", True))
        self.btn_sync.setChecked(sync_on)
        self.btn_sync.setText("● 자동연동" if sync_on else "연동꺼짐")
        self.btn_sync.toggled.connect(self._on_sync_toggled)
        lay.addWidget(self.btn_sync)

        btn_wm = QPushButton("↗ Will-Master 열기")
        btn_wm.clicked.connect(self._open_willmaster)
        lay.addWidget(btn_wm)
        return bar

    def _build_sidebar(self) -> QFrame:
        side = QFrame()
        side.setObjectName("SideBar")
        side.setFixedWidth(76)
        outer = QVBoxLayout(side)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(4, 8, 4, 8)
        lay.setSpacing(3)

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self._current_tool = "pan"

        self._action_btns: dict[str, QPushButton] = {}

        def add_tool(key: str, icon: str, text: str, checked: bool = False):
            b = QPushButton(f"{icon}\n{text}")
            b.setObjectName("ToolBtn")
            b.setCheckable(True)
            b.setChecked(checked)
            b.clicked.connect(lambda _checked=False, k=key: self._set_tool(k))
            self.tool_group.addButton(b)
            lay.addWidget(b)

        def add_action(act: str, icon: str, text: str, checkable: bool = False):
            b = QPushButton(f"{icon}\n{text}")
            b.setObjectName("ToolBtn")
            b.setCheckable(checkable)
            if checkable:
                b.clicked.connect(lambda checked, a=act: self._dispatch_action(a, bool(checked)))
            else:
                b.clicked.connect(lambda _checked=False, a=act: self._dispatch_action(a))
            self._action_btns[act] = b
            lay.addWidget(b)

        add_tool("pan", "✋", "이동", True)
        add_tool("zoom", "🔍", "확대")
        add_tool("wl", "◑", "명암")
        add_action("fit", "⛶", "맞춤")

        lay.addSpacing(6)
        add_action("rotL", "↺", "좌회전")
        add_action("rotR", "↻", "우회전")
        add_action("flipH", "⇄", "좌우반전")
        add_action("flipV", "⇅", "상하반전")
        add_action("invert", "◐", "흑백반전", True)
        add_action("sharpen", "△", "선명화", True)
        add_action("resetImg", "⟲", "초기화")

        lay.addSpacing(6)
        add_tool("freehand", "✎", "자유선")
        add_tool("line", "／", "직선")
        add_tool("arrow", "↗", "화살표")
        add_tool("circle", "◯", "원")
        add_tool("ruler", "📏", "거리mm")
        add_tool("angle", "∠", "각도°")

        # 4-color palette
        c_row = QHBoxLayout()
        c_row.setSpacing(3)
        for hex_c in ("#facc15", "#ef4444", "#22d3ee", "#4ade80"):
            cb = QPushButton()
            cb.setFixedSize(12, 12)
            cb.setStyleSheet(f"background:{hex_c}; border-radius:6px; border:none;")
            cb.clicked.connect(lambda _c, hc=hex_c: self._set_anno_color(hc))
            c_row.addWidget(cb)
        lay.addLayout(c_row)

        add_action("undo", "↶", "취소")
        add_action("clearAnno", "✕", "선초기화")
        lay.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self.viewer_2d.filters_changed.connect(self._sync_filter_buttons)
        return side

    def _set_tool(self, key: str) -> None:
        self._current_tool = key
        if key in ("freehand", "line", "arrow", "circle", "ruler", "angle") and self._fmx_grid_open():
            item = self.fmx_widget.selected_item()
            if item is not None:
                self._open_single_pa(item)
        self.viewer_2d.set_tool(key)
        self._sync_ct_measure()

    def _set_anno_color(self, hex_color: str) -> None:
        self.viewer_2d.set_color(hex_color)
        self.ct_widget.set_measure_color(hex_color)

    def _sync_ct_measure(self) -> None:
        self.ct_widget.set_measure_mode(self.active_tab == "ct" and self._current_tool == "ruler")

    def _fmx_grid_open(self) -> bool:
        return self.active_tab == "intraoral" and self.fmx_mode

    def _sync_filter_buttons(self, sharpen: bool, invert: bool) -> None:
        for act, on in (("sharpen", sharpen), ("invert", invert)):
            btn = self._action_btns.get(act)
            if btn is None or btn.isChecked() == on:
                continue
            btn.blockSignals(True)
            btn.setChecked(on)
            btn.blockSignals(False)

    def _dispatch_action(self, act: str, checked: bool | None = None) -> None:
        if self.active_tab == "ct" and act == "resetImg":
            self.ct_widget.reset_view()
            return
        if self.active_tab == "ct" and act == "undo":
            self.ct_widget.undo_measure()
            return
        if self.active_tab == "ct" and act == "clearAnno":
            self.ct_widget.clear_measures()
            return
        if self._fmx_grid_open() and act in ("rotL", "rotR", "flipH", "flipV", "resetImg"):
            self.fmx_widget.apply_transform(act)
            return
        if self._fmx_grid_open() and act in ("sharpen", "invert", "fit", "undo", "clearAnno"):
            item = self.fmx_widget.selected_item()
            if item is None:
                return
            if act in ("sharpen", "invert"):
                vp = self.viewer_2d.vp_primary
                if act == "sharpen":
                    vp.sharpen = bool(checked)
                else:
                    vp.invert = bool(checked)
                vp._preserve_filters = True
            self._open_single_pa(item)
            if act not in ("sharpen", "invert"):
                self.viewer_2d.apply_action(act, checked)
            return
        self.viewer_2d.apply_action(act, checked)

    def _select_tab(self, tab: str) -> None:
        self.active_tab = tab
        self._render_active_tab()

    def _open_single_pa(self, item: dict[str, Any]) -> None:
        if not isinstance(item, dict):
            return
        self.fmx_mode = False
        self._update_stage_visibility()
        items = (self.current_studies or {}).get("items", {}).get("intraoral", [])
        chosen = item
        item_id = item.get("id")
        for it in items:
            if it.get("id") == item_id:
                chosen = it
                break
        self.viewer_2d.set_items(items or [chosen], select_item=chosen)

    def _update_stage_visibility(self) -> None:
        is_ct = self.active_tab == "ct"
        is_fmx = self.active_tab == "intraoral" and self.fmx_mode
        is_2d = not is_ct and not is_fmx

        if is_ct:
            self.stage_stack.setCurrentIndex(2)
        elif is_fmx:
            self.stage_stack.setCurrentIndex(1)
        else:
            self.stage_stack.setCurrentIndex(0)

        self.btn_compare.setVisible(is_2d)
        self.btn_camera.setVisible(self.active_tab in ("panorama", "cephalo", "intraoral", "camera"))
        self.viewer_2d.set_scroll_navigates(self.active_tab == "camera")
        self._sync_ct_measure()

    def _render_active_tab(self) -> None:
        for k, btn in self.tab_btns.items():
            btn.setChecked(k == self.active_tab)
        self._update_stage_visibility()

        if not self.current_studies:
            return
        if self.active_tab == "ct":
            return
        items = self.current_studies["items"].get(self.active_tab, [])
        if self.active_tab == "intraoral" and self.fmx_mode:
            self.fmx_widget.set_data(self.current_patient["chart_no"], items)
        else:
            self.viewer_2d.set_items(items)

    def load_patient(self, chart_no: str, fallback_name: str = "") -> None:
        chart_clean = normalize_chart_no(chart_no)
        if not chart_clean:
            return
        self.lbl_patient_name.setText(fallback_name or f"환자 {chart_clean}")
        self.lbl_patient_meta.setText(f"{chart_clean} · 불러오는 중...")

        self._load_gen += 1
        generation = self._load_gen
        self._load_worker = PatientLoadWorker(self.engine, chart_clean, generation)
        self._load_worker.loaded.connect(lambda gen, data, fb=fallback_name: self._on_patient_loaded(gen, data, fb))
        self._load_worker.failed.connect(self._on_patient_failed)
        self._load_worker.start()

    def _on_patient_failed(self, generation: int, err: str) -> None:
        if generation != self._load_gen:
            return
        QMessageBox.warning(self, "로딩 오류", err)

    def _on_patient_loaded(self, generation: int, data: dict[str, Any], fallback_name: str) -> None:
        if generation != self._load_gen:
            return
        self.current_studies = data
        pat = data["patient"]
        if fallback_name:
            pat["name"] = fallback_name
        elif not pat.get("name") or str(pat["name"]).startswith("환자 "):
            pat["name"] = f"환자 {pat.get('chart_no', '')}"
        self.current_patient = pat

        self.lbl_patient_name.setText(pat["name"])
        bits = [pat["chart_no"]]
        if pat.get("sex"):
            bits.append(pat["sex"])
        if pat.get("birth_date"):
            bits.append(pat["birth_date"])
        elif pat.get("age"):
            bits.append(str(pat["age"]))
        self.lbl_patient_meta.setText(" · ".join(bits))

        counts = data["counts"]
        for key, btn in self.tab_btns.items():
            base = btn.property("base_label")
            btn.setText(f"{base}  {counts.get(key, 0)}")

        if counts.get(self.active_tab, 0) == 0:
            avail = next((t for t in ("panorama", "cephalo", "intraoral", "camera", "ct", "ct_capture") if counts.get(t, 0) > 0), None)
            if avail:
                self.active_tab = avail

        self.ct_widget.set_series_list(data["items"].get("ct", []))
        self._render_active_tab()

    def _on_search_enter(self) -> None:
        q = self.edt_search.text().strip()
        if q:
            self.load_patient(q)

    def _reload_current_patient(self) -> None:
        if self.current_patient:
            self.load_patient(self.current_patient["chart_no"], self.current_patient.get("name", ""))

    def _on_dentweb_patient(self, info: dict[str, str]) -> None:
        if not self.btn_sync.isChecked():
            return
        chart_no = info.get("chart_no", "")
        if chart_no and (not self.current_patient or chart_no != self.current_patient.get("chart_no")):
            name = info.get("name", "")
            self._show_toast(f"덴트웹 선택: {name} ({chart_no})".strip())
            self.load_patient(chart_no, name)

    def _on_sync_toggled(self, enabled: bool) -> None:
        self.btn_sync.setText("● 자동연동" if enabled else "연동꺼짐")

    def _show_toast(self, text: str) -> None:
        self.toast.setText(text)
        self.toast.adjustSize()
        self._place_toast()
        self.toast.show()
        self.toast.raise_()
        self._toast_timer.start(2400)

    def _place_toast(self) -> None:
        self.toast.adjustSize()
        x = max(8, (self.width() - self.toast.width()) // 2)
        y = self.height() - self.toast.height() - 28
        self.toast.move(x, y)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        if self.toast.isVisible():
            self._place_toast()

    def _on_dentweb_status(self, status: str) -> None:
        if status == "connected":
            self.lbl_sync_dot.setStyleSheet("color:#22c55e; font-size:10px;")
        else:
            self.lbl_sync_dot.setStyleSheet("color:#64748b; font-size:10px;")

    def _open_willcamera(self) -> None:
        if not self.current_patient:
            QMessageBox.information(self, "환자 미선택", "먼저 환자를 선택해 주세요.")
            return
        ok, msg = launch_willcamera(self.cfg, self.current_patient)
        if not ok:
            QMessageBox.warning(self, "WillCamera 실행 실패", msg)

    def _open_willmaster(self) -> None:
        ok, msg = launch_willmaster(self.cfg)
        if not ok:
            QMessageBox.warning(self, "Will-Master 실행 실패", msg)

    def closeEvent(self, ev) -> None:
        self._load_gen += 1
        self.watcher.stop()
        self.engine.shutdown()
        super().closeEvent(ev)
