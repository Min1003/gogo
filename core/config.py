from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def _bundle_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


def _runtime_dir() -> Path:
    """Directory beside the exe when frozen, otherwise the project root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = _runtime_dir()
CONFIG_PATH = PROJECT_ROOT / "config.json"
EXAMPLE_CONFIG_PATH = _bundle_dir() / "config.example.json"


def get_local_app_dir() -> Path:
    """Return local non-Dropbox directory for caches, FMX state, and camera captures."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    app_dir = Path(base) / "DentImageViewer"
    (app_dir / "cache").mkdir(parents=True, exist_ok=True)
    (app_dir / "captures").mkdir(parents=True, exist_ok=True)
    return app_dir


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists() and EXAMPLE_CONFIG_PATH.exists():
        try:
            shutil.copyfile(EXAMPLE_CONFIG_PATH, CONFIG_PATH)
        except Exception:
            pass
    path = CONFIG_PATH if CONFIG_PATH.exists() else EXAMPLE_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict[str, Any]) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
