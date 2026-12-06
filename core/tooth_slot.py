"""Intraoral capture positions: 7 upper + 7 lower, read from the image text."""

from __future__ import annotations

import re

# 화면 왼쪽이 환자 오른쪽. 촬영 시 붙는 표기 그대로 7칸.
UPPER_SLOTS = ["17,18", "15,16", "13,14", "12-22", "23,24", "25,26", "27,28"]
LOWER_SLOTS = ["47,48", "45,46", "43,44", "42-32", "33,34", "35,36", "37,38"]
FMX_SLOTS = UPPER_SLOTS + LOWER_SLOTS

_SLOT_TEETH: dict[str, frozenset[int]] = {
    "17,18": frozenset({17, 18}),
    "15,16": frozenset({15, 16}),
    "13,14": frozenset({13, 14}),
    "12-22": frozenset({12, 11, 21, 22}),
    "23,24": frozenset({23, 24}),
    "25,26": frozenset({25, 26}),
    "27,28": frozenset({27, 28}),
    "47,48": frozenset({47, 48}),
    "45,46": frozenset({45, 46}),
    "43,44": frozenset({43, 44}),
    "42-32": frozenset({42, 41, 31, 32}),
    "33,34": frozenset({33, 34}),
    "35,36": frozenset({35, 36}),
    "37,38": frozenset({37, 38}),
}
_TOOTH_TO_SLOT = {tooth: slot for slot, teeth in _SLOT_TEETH.items() for tooth in teeth}

_FDI = r"(?:1[1-8]|2[1-8]|3[1-8]|4[1-8])"
_PAIR = re.compile(rf"(?<!\d)#?\s*({_FDI})\s*[,，/~\-–—]\s*#?\s*({_FDI})(?!\d)")
_LONE = re.compile(rf"(?<!\d)#\s*({_FDI})(?!\d)")
_TEXT_VRS = {"LO", "LT", "SH", "ST", "UT", "UC", "CS"}
_SKIP_KEYWORDS = {
    "PatientName",
    "PatientID",
    "OtherPatientIDs",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "IssuerOfPatientID",
}


def slot_label(slot: str) -> str:
    return f"#{slot}" if slot else ""


def classify_tooth_slot(*texts: str) -> str:
    """Map capture text such as '#17,18' or '#12-22' to one of the 14 slots."""
    found: list[str] = []
    lone: list[str] = []
    for raw in texts:
        if not raw:
            continue
        text = str(raw).replace("＃", "#").replace("，", ",")
        for match in _PAIR.finditer(text):
            a = int(match.group(1))
            b = int(match.group(2))
            slot_a = _TOOTH_TO_SLOT.get(a)
            slot_b = _TOOTH_TO_SLOT.get(b)
            if slot_a and slot_a == slot_b and b in _SLOT_TEETH[slot_a] and a in _SLOT_TEETH[slot_a]:
                found.append(slot_a)
        for match in _LONE.finditer(text):
            slot = _TOOTH_TO_SLOT.get(int(match.group(1)))
            if slot:
                lone.append(slot)
    if found:
        return found[0]
    if lone:
        return lone[0]
    return ""


def dataset_position_texts(ds) -> list[str]:
    """Short DICOM strings that may carry the capture position. Names are skipped."""
    texts: list[str] = []
    try:
        elements = ds.iterall()
    except Exception:
        return texts
    for elem in elements:
        if getattr(elem, "VR", "") not in _TEXT_VRS:
            continue
        if (elem.keyword or "") in _SKIP_KEYWORDS:
            continue
        value = str(getattr(elem, "value", "") or "").strip()
        if value and len(value) <= 240:
            texts.append(value)
    return texts


def ini_position_texts(ini: dict | None) -> list[str]:
    """INI values that already look like a position label, not a bare number."""
    if not ini:
        return []
    skip = {"name", "chartno", "birthdate"}
    texts: list[str] = []
    for key, value in ini.items():
        if str(key).strip().lower() in skip:
            continue
        text = str(value or "").strip()
        if not text or len(text) > 240:
            continue
        if "#" in text or _PAIR.search(text.replace("＃", "#").replace("，", ",")):
            texts.append(text)
    return texts
