from __future__ import annotations

import ctypes
import re
import time
from ctypes import wintypes
from typing import Any

from PyQt5.QtCore import QThread, pyqtSignal

try:
    import uiautomation as auto
except ImportError:
    auto = None

# 덴트웹 왼쪽 위 현재환자 칸. 목록에서 환자를 더블클릭하면
# 이 칸이 "이름(차트번호-순번)" 으로 바뀌고, 차트도 그 환자로 열린다.
_PATIENT_BOX_RE = re.compile(r"([가-힣]{1,12})\s*[\(（]\s*(\d{4,10}(?:-\d{2})?)")

_user32 = ctypes.windll.user32
_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
_WM_GETTEXT = 0x000D
_SMTO_ABORTIFHUNG = 0x0002


def _class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    _user32.GetClassNameW(hwnd, buf, 256)
    return buf.value or ""


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = wintypes.RECT()
    _user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect.left, rect.top, rect.right, rect.bottom


def _control_text(hwnd: int) -> str:
    """다른 프로세스의 Edit 글자. GetWindowText 는 이 칸에서 비어 있다."""
    buf = ctypes.create_unicode_buffer(256)
    _user32.SendMessageTimeoutW(
        hwnd,
        _WM_GETTEXT,
        256,
        buf,
        _SMTO_ABORTIFHUNG,
        80,
        ctypes.byref(wintypes.DWORD()),
    )
    return (buf.value or "").strip()


def _enum_child_windows(hwnd: int) -> list[int]:
    found: list[int] = []

    def _callback(child, _lp):
        found.append(int(child))
        return True

    proc = _WNDENUMPROC(_callback)
    _user32.EnumChildWindows(hwnd, proc, 0)
    return found


def _dentweb_windows() -> list[int]:
    found: list[int] = []

    def _callback(hwnd, _lp):
        if not _user32.IsWindowVisible(hwnd):
            return True
        title = ctypes.create_unicode_buffer(512)
        _user32.GetWindowTextW(hwnd, title, 512)
        cls = _class_name(hwnd)
        if "덴트웹" not in title.value and "DentWeb" not in title.value and "DentWeb" not in cls:
            return True
        left, top, right, bottom = _window_rect(hwnd)
        if (right - left) > 500 and (bottom - top) > 300:
            found.append(int(hwnd))
        return True

    proc = _WNDENUMPROC(_callback)
    _user32.EnumWindows(proc, 0)
    found.sort(key=lambda hwnd: _window_area(hwnd), reverse=True)
    return found


def _window_area(hwnd: int) -> int:
    left, top, right, bottom = _window_rect(hwnd)
    return max(0, right - left) * max(0, bottom - top)


def _parse_patient_box(text: str) -> tuple[str, str]:
    match = _PATIENT_BOX_RE.search(text or "")
    if not match or match.start() > 2:
        return "", ""
    return match.group(2), match.group(1)


def read_current_dentweb_patient() -> dict[str, str] | None:
    """덴트웹이 지금 열어 둔 환자. 창이 없으면 None."""
    windows = _dentweb_windows()
    if not windows:
        return None

    best: tuple[int, int, str, str] | None = None
    for hwnd in windows:
        origin_x, origin_y, _, _ = _window_rect(hwnd)
        for child in _enum_child_windows(hwnd):
            cls = _class_name(child).upper()
            if "EDIT" not in cls and "COMBOBOX" not in cls:
                continue
            chart_no, name = _parse_patient_box(_control_text(child))
            if not chart_no:
                continue
            left, top, _, _ = _window_rect(child)
            cand = (top - origin_y, left - origin_x, chart_no, name)
            if best is None or cand[:2] < best[:2]:
                best = cand
        if best is not None:
            break

    if best is None:
        return {"chart_no": "", "name": ""}
    return {"chart_no": best[2], "name": best[3]}


class DentWebWatcherThread(QThread):
    """덴트웹 현재환자 칸을 보다가, 목록 더블클릭으로 환자가 바뀌면 알린다."""

    patient_changed = pyqtSignal(dict)  # {"chart_no": str, "name": str}
    status_changed = pyqtSignal(str)  # "connected" | "dentweb_not_found" | "paused" | ...

    def __init__(self, cfg: dict[str, Any], parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.enabled = bool(cfg.get("enabled", True))
        self._running = True
        self._last_chart_no = ""
        self._last_status = ""

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self._emit_status("watching" if enabled else "paused")

    def stop(self) -> None:
        self._running = False
        self.wait(1500)

    def _emit_status(self, st: str) -> None:
        if st != self._last_status:
            self._last_status = st
            self.status_changed.emit(st)

    def run(self) -> None:
        chart_id = (self.cfg.get("chart_no_automation_id") or "").strip()
        if chart_id and auto is not None:
            with auto.UIAutomationInitializerInThread():
                self._loop()
            return
        self._loop()

    def _loop(self) -> None:
        poll_sec = max(0.15, float(self.cfg.get("poll_interval_ms", 1000)) / 1000.0)
        while self._running:
            if not self.enabled:
                self._emit_status("paused")
                time.sleep(0.25)
                continue
            try:
                info = self._read_dentweb_patient()
                if info is None:
                    self._emit_status("dentweb_not_found")
                else:
                    self._emit_status("connected")
                    chart_no = info.get("chart_no", "")
                    if chart_no and chart_no != self._last_chart_no:
                        self._last_chart_no = chart_no
                        self.patient_changed.emit(info)
            except Exception as e:
                self._emit_status(f"error:{type(e).__name__}")
            time.sleep(poll_sec)

    def _read_dentweb_patient(self) -> dict[str, str] | None:
        chart_id = (self.cfg.get("chart_no_automation_id") or "").strip()
        if chart_id and auto is not None:
            return self._read_by_automation_id(chart_id)
        return read_current_dentweb_patient()

    def _read_by_automation_id(self, chart_id: str) -> dict[str, str] | None:
        win = self._find_dentweb_window()
        if win is None:
            return None
        chart_ctrl = win.Control(AutomationId=chart_id, searchDepth=8)
        chart_txt = self._extract_text(chart_ctrl) if chart_ctrl.Exists(0, 0) else ""
        name_txt = ""
        name_id = (self.cfg.get("patient_name_automation_id") or "").strip()
        if name_id:
            name_ctrl = win.Control(AutomationId=name_id, searchDepth=8)
            name_txt = self._extract_text(name_ctrl) if name_ctrl.Exists(0, 0) else ""
        chart_no, parsed_name = _parse_patient_box(chart_txt)
        if not chart_no:
            chart_no = self._parse_chart_no(chart_txt)
        return {
            "chart_no": chart_no,
            "name": (name_txt or parsed_name).strip(),
        }

    def _find_dentweb_window(self):
        root = auto.GetRootControl()
        for win in root.GetChildren():
            try:
                name = win.Name or ""
                cls = win.ClassName or ""
                if "덴트웹" in name or "DentWeb" in name or "DentWeb" in cls:
                    rect = win.BoundingRectangle
                    if rect and (rect.right - rect.left) > 500:
                        return win
            except Exception:
                continue
        return None

    @staticmethod
    def _extract_text(ctrl) -> str:
        val = ""
        try:
            vp = ctrl.GetValuePattern()
            if vp:
                val = (vp.Value or "").strip()
        except Exception:
            pass
        return val or (ctrl.Name or "").strip()

    def _parse_chart_no(self, text: str) -> str:
        matched = re.search(self.cfg.get("chart_no_regex") or r"\b(\d{4,10})\b", text or "")
        return matched.group(1) if matched else ""
