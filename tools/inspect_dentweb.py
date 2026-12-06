"""
DentWeb UI Control Inspector
----------------------------
Run via run_dentweb_inspector.bat on your desktop session (while DentWeb is open
with a test patient). Prints top-left UI controls so you can lock exact
AutomationId values in config.json for 100% reliable auto-sync.
"""
from __future__ import annotations

import json
import sys

try:
    import uiautomation as auto
except ImportError:
    print("uiautomation 패키지가 필요합니다: pip install uiautomation")
    sys.exit(1)


def find_dentweb_window():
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


def extract_text(ctrl) -> str:
    val = ""
    try:
        vp = ctrl.GetValuePattern()
        if vp:
            val = (vp.Value or "").strip()
    except Exception:
        pass
    name = (ctrl.Name or "").strip()
    return val or name


def walk_top_left(ctrl, base_x: int, base_y: int, out: list, depth: int = 0, max_depth: int = 7):
    if depth > max_depth:
        return
    for child in ctrl.GetChildren():
        try:
            r = child.BoundingRectangle
            if r:
                rx = r.left - base_x
                ry = r.top - base_y
                rw = r.right - r.left
                rh = r.bottom - r.top
                if -10 <= rx <= 700 and -10 <= ry <= 240 and rw > 0 and rh > 0:
                    txt = extract_text(child)
                    if txt or child.AutomationId:
                        out.append(
                            {
                                "pos": f"({rx},{ry}) {rw}x{rh}",
                                "type": child.ControlTypeName,
                                "auto_id": child.AutomationId or "",
                                "class": child.ClassName or "",
                                "text": txt[:60],
                            }
                        )
            walk_top_left(child, base_x, base_y, out, depth + 1, max_depth)
        except Exception:
            continue


def main():
    win = find_dentweb_window()
    if not win:
        print("[!] 실행 중인 덴트웹 창을 찾지 못했습니다.")
        print("    - 덴트웹이 열려 있는지 확인하세요.")
        print("    - 덴트웹이 관리자 권한으로 실행 중이라면, 이 스크립트도 관리자 권한으로 실행하세요.")
        return

    r = win.BoundingRectangle
    print(f"[OK] DentWeb 창 발견: Name='{win.Name}' Class='{win.ClassName}' Size={r.right-r.left}x{r.bottom-r.top}")
    print("\n--- 왼쪽 위 영역(700x240) 컨트롤 목록 ---")
    items: list[dict] = []
    walk_top_left(win, r.left, r.top, items)

    for idx, it in enumerate(items, 1):
        print(
            f"{idx:2d}. {it['pos']:<20} | {it['type']:<16} | AutoId='{it['auto_id']}' | Class='{it['class']}' | Text='{it['text']}'"
        )

    print("\n--- config.json 반영 가이드 ---")
    print("위 목록에서 차트번호와 환자명이 보이는 컨트롤의 AutoId 값을 config.json의")
    print("dentweb.chart_no_automation_id / dentweb.patient_name_automation_id 에 입력하면 됩니다.")
    print(
        json.dumps(
            {
                "dentweb": {
                    "chart_no_automation_id": "<차트번호 컨트롤의 AutoId>",
                    "patient_name_automation_id": "<환자명 컨트롤의 AutoId>",
                }
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
