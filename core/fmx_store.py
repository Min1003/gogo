from __future__ import annotations

import json
import threading
from typing import Any

from core.config import get_local_app_dir
from core.tooth_slot import FMX_SLOTS

__all__ = ["FMX_SLOTS", "FMXStore"]


class FMXStore:
    def __init__(self):
        self.path = get_local_app_dir() / "fmx_state.json"
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _view_unlocked(self, chart_no: str) -> dict[str, Any]:
        entry = self._data.get(chart_no) or {"slots": {}, "transforms": {}}
        slots = {key: list(ids) for key, ids in (entry.get("slots") or {}).items()}
        transforms = {key: dict(val) for key, val in (entry.get("transforms") or {}).items()}
        return {"assignments": slots, "transforms": transforms}

    def get_patient_fmx(self, chart_no: str) -> dict[str, Any]:
        with self._lock:
            return self._view_unlocked(chart_no)

    def assign_slot(self, chart_no: str, image_id: str, slot: str) -> dict[str, Any]:
        with self._lock:
            entry = self._data.setdefault(chart_no, {"slots": {}, "transforms": {}})
            slots: dict[str, list[str]] = entry["slots"]
            for ids in slots.values():
                if image_id in ids:
                    ids.remove(image_id)
            if slot in FMX_SLOTS:
                slots.setdefault(slot, [])
                if image_id not in slots[slot]:
                    slots[slot].insert(0, image_id)
            self._save()
            return self._view_unlocked(chart_no)

    def save_transform(self, chart_no: str, image_id: str, rotate: int, flip_h: bool, flip_v: bool) -> dict[str, Any]:
        with self._lock:
            entry = self._data.setdefault(chart_no, {"slots": {}, "transforms": {}})
            entry["transforms"][image_id] = {
                "rotate": rotate % 360,
                "flip_h": bool(flip_h),
                "flip_v": bool(flip_v),
            }
            self._save()
            return entry["transforms"][image_id]
