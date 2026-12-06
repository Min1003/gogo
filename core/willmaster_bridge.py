from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def launch_willmaster(cfg: dict[str, Any]) -> tuple[bool, str]:
    wm_cfg = cfg.get("willmaster") or {}
    exe = Path(wm_cfg.get("exe_path") or r"C:\Will-Master\WillMaster.exe")
    if not exe.exists():
        exe = Path(wm_cfg.get("main_exe_path") or r"C:\Will-Master\Will-Master.exe")
    if not exe.exists():
        return False, f"Will-Master 실행 파일을 찾을 수 없습니다: {exe}"
    try:
        subprocess.Popen([str(exe)], cwd=str(exe.parent))
        return True, str(exe)
    except Exception as e:
        return False, str(e)


def launch_willcamera(cfg: dict[str, Any], patient: dict[str, Any] | None = None) -> tuple[bool, str]:
    wm_cfg = cfg.get("willmaster") or {}
    exe = Path(wm_cfg.get("camera_exe_path") or r"C:\Will-Master\WillCamera.exe")
    if not exe.exists():
        return False, f"WillCamera 실행 파일을 찾을 수 없습니다: {exe}"
    if patient:
        try:
            _stamp_willcamera_patient(exe.parent / "Argument.ini", patient)
        except (OSError, UnicodeEncodeError) as e:
            return False, f"현재 환자 정보를 WillCamera에 넘기지 못했습니다: {e}"
    try:
        subprocess.Popen([str(exe)], cwd=str(exe.parent))
        return True, str(exe)
    except Exception as e:
        return False, str(e)


def _stamp_willcamera_patient(path: Path, patient: dict[str, Any]) -> None:
    """WillCamera shows whoever is in its local Argument.ini, not the open chart."""
    if not path.is_file():
        return
    original = path.read_bytes()
    text = _decode_ini(original)
    chart = str(patient.get("chart_no") or "").strip()
    name = str(patient.get("name") or "").strip()
    if not name or name.startswith("환자 "):
        name = chart
    birth = "".join(ch for ch in str(patient.get("birth_date") or "") if ch.isdigit())
    updates = {
        "ChartNo": chart,
        "Name": name,
        "Sex": str(patient.get("sex") or ""),
        "Age": str(patient.get("age") or ""),
        "BirthDate": birth,
    }
    path.write_bytes(_encode_ini(original, _replace_ini(text, updates)))


def _decode_ini(raw: bytes) -> str:
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16")
    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16-be")
    return raw.decode("cp949", errors="replace")


def _encode_ini(original: bytes, text: str) -> bytes:
    if original.startswith(b"\xff\xfe"):
        return b"\xff\xfe" + text.encode("utf-16le")
    if original.startswith(b"\xfe\xff"):
        return b"\xfe\xff" + text.encode("utf-16-be")
    return text.encode("cp949")


def _replace_ini(text: str, updates: dict[str, str]) -> str:
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    out = []
    for line in lines:
        if "=" in line:
            key = line.split("=", 1)[0]
            if key in updates:
                out.append(f"{key}={updates[key]}")
                continue
        out.append(line)
    return newline.join(out) + (newline if text.endswith(("\n", "\r")) else "")
