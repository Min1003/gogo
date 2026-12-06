from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pydicom
from PIL import Image

from core.tooth_slot import classify_tooth_slot, dataset_position_texts, ini_position_texts

try:
    import libjpeg  # noqa: F401  JPEG Lossless plugin for frozen builds
except ImportError:
    libjpeg = None

try:
    # Will-Master 초기 파노라마: 1.2.840.10008.1.2.4.57 (JPEG Lossless Process 14)
    from imagecodecs._jpegsof3 import jpegsof3_decode as _jpegsof3_decode
except ImportError:
    _jpegsof3_decode = None


def _read_pixel_array(ds):
    """Decode pixels. Older Will panoramas need JPEG SOF3, which pylibjpeg rejects."""
    try:
        return ds.pixel_array
    except Exception as first_error:
        if _jpegsof3_decode is None:
            raise first_error
        try:
            from pydicom.encaps import generate_frames

            frames = list(generate_frames(ds.PixelData))
            if not frames:
                raise first_error
            arr = _jpegsof3_decode(frames[0])
        except Exception:
            raise first_error
        if arr is None or getattr(arr, "size", 0) == 0:
            raise first_error
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr


def _dicom_float(value, default=None):
    """DICOM DS from this sensor is sometimes the C literal '1.0f'."""
    if value is None or value == "":
        return default
    if isinstance(value, (list, tuple)) or type(value).__name__ == "MultiValue":
        if len(value) == 0:
            return default
        value = value[0]
    text = str(value).strip()
    if len(text) > 1 and text[-1] in "fF":
        text = text[:-1]
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


from core.config import get_local_app_dir

MODALITY_TABS = ("panorama", "cephalo", "intraoral", "camera", "ct", "ct_capture")
_CHART_RE = re.compile(r"(\d{4,10})(?:-(\d{2}))?")
# Explicit VR little endian (7FE0,0010) OB/OW, undefined-length encapsulated pixels.
_PIXEL_DATA_TAG = b"\xe0\x7f\x10\x00"
_PIXEL_ITEM = b"\xfe\xff\x00\xe0"
_PIXEL_DELIM = b"\xfe\xff\xdd\xe0"
_JPEG_LOSSLESS_70 = "1.2.840.10008.1.2.4.70"


def p_core_count() -> int:
    """Physical performance-core count. Hybrid CPUs contribute only their P-cores."""
    found = _windows_p_core_count()
    if found > 0:
        return found
    logical = os.cpu_count() or 1
    return max(1, logical // 2)


def _windows_p_core_count() -> int:
    if os.name != "nt":
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.windll.kernel32
        query = kernel.GetSystemCpuSetInformation
        query.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            wintypes.HANDLE,
            ctypes.c_ulong,
        ]
        query.restype = wintypes.BOOL
        needed = ctypes.c_ulong(0)
        query(None, 0, ctypes.byref(needed), None, 0)
        if needed.value < 32:
            return 0
        buf = ctypes.create_string_buffer(needed.value)
        if not query(buf, needed, ctypes.byref(needed), None, 0):
            return 0
        data = buf.raw[: needed.value]
        # SYSTEM_CPU_SET_INFORMATION: CoreIndex at +15, EfficiencyClass at +18, Group at +12.
        by_class: dict[int, set[tuple[int, int]]] = {}
        offset = 0
        while offset + 20 <= len(data):
            size = int.from_bytes(data[offset : offset + 4], "little")
            kind = int.from_bytes(data[offset + 4 : offset + 8], "little")
            if size < 20 or offset + size > len(data):
                break
            if kind == 0:
                group = int.from_bytes(data[offset + 12 : offset + 14], "little")
                core = data[offset + 15]
                eff = data[offset + 18]
                by_class.setdefault(eff, set()).add((group, core))
            offset += size
        if not by_class:
            return 0
        # Higher EfficiencyClass is the performance core on hybrid CPUs.
        # A single class means every physical core is one.
        return len(by_class[max(by_class)])
    except Exception:
        return 0


def _transfer_syntax(ds) -> str:
    meta = getattr(ds, "file_meta", None)
    uid = getattr(meta, "TransferSyntaxUID", None) if meta is not None else None
    if not uid:
        uid = getattr(ds, "TransferSyntaxUID", "")
    return str(uid or "")


def _ipp_z(ds) -> float | None:
    ipp = getattr(ds, "ImagePositionPatient", None)
    if not ipp or len(ipp) < 3:
        return None
    return _dicom_float(ipp[2], None)


def _encapsulated_jpeg(data: bytes) -> bytes:
    """JPEG bitstream inside an explicit-VR encapsulated Pixel Data element."""
    start = data.find(_PIXEL_DATA_TAG)
    if start < 0 or start + 12 > len(data):
        raise ValueError("pixel data tag missing")
    if data[start + 4 : start + 6] not in (b"OB", b"OW"):
        raise ValueError("pixel data is not explicit OB/OW")
    pos = start + 12
    jpeg = None
    limit = len(data)
    while pos + 8 <= limit:
        tag = data[pos : pos + 4]
        if tag == _PIXEL_DELIM:
            break
        if tag != _PIXEL_ITEM:
            raise ValueError("unexpected pixel item")
        ilen = int.from_bytes(data[pos + 4 : pos + 8], "little")
        pos += 8
        if ilen == 0xFFFFFFFF or pos + ilen > limit:
            raise ValueError("undefined pixel item")
        chunk = data[pos : pos + ilen]
        pos += ilen
        if len(chunk) > 2 and chunk[0] == 0xFF and chunk[1] == 0xD8:
            jpeg = chunk
    if not jpeg:
        raise ValueError("jpeg frame missing")
    return jpeg


def _store_ct_slice(
    dest: np.ndarray,
    arr: np.ndarray,
    rows: int,
    cols: int,
    signed: bool,
    slope: float,
    intercept: float,
) -> None:
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (rows, cols):
        raise ValueError(f"slice shape {arr.shape}")
    if signed and arr.dtype == np.uint16:
        arr = arr.view(np.int16)
    elif arr.dtype != np.int16:
        arr = np.asarray(arr, dtype=np.int16)
    if slope != 1.0 or intercept != 0.0:
        scaled = arr.astype(np.float32)
        scaled *= slope
        scaled += intercept
        np.rint(scaled, out=scaled)
        arr = scaled.astype(np.int16)
    dest[:] = arr


def normalize_chart_no(chart_no: str) -> str:
    """Keep 123456-01 intact. That suffix is a different patient, not a version."""
    raw = (chart_no or "").strip().replace("－", "-")
    matched = _CHART_RE.fullmatch(raw)
    if matched:
        return matched.group(0)
    head = raw.split("-")[0].strip()
    return head


@dataclass
class CTVolume:
    series_id: str
    volume: np.ndarray  # shape (Z, Y, X), int16 HU (RAM or mmap)
    pixel_spacing: tuple[float, float]
    slice_thickness: float
    rows: int
    cols: int
    slices: int
    study_date: str
    description: str
    loaded_at: float = field(default_factory=time.time)


class DicomEngine:
    """High-speed native DICOM & CT3D engine returning NumPy arrays directly for zero-copy QImage rendering."""

    def __init__(self, root_path: str, ct_workers: int | None = None, enable_cache: bool = True):
        self.root_path = Path(root_path)
        self.ct_workers = p_core_count() if not ct_workers else max(1, int(ct_workers))
        self.enable_cache = enable_cache

        self.local_dir = get_local_app_dir()
        self.captures_dir = self.local_dir / "captures"
        self.meta_cache_dir = self.local_dir / "cache" / "meta"
        self.thumb_cache_dir = self.local_dir / "cache" / "thumbs"
        self.ct_cache_dir = self.local_dir / "cache" / "ct_vol"
        for d in (self.captures_dir, self.meta_cache_dir, self.thumb_cache_dir, self.ct_cache_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._dir_index: dict[str, list[Path]] = {}
        self._index_lock = threading.Lock()
        self._index_ready = False
        self._index_building = False

        self._meta_cache: dict[str, dict[str, Any]] = {}
        self._io_pool = ThreadPoolExecutor(max_workers=self.ct_workers)

        self._ct_volumes: dict[str, CTVolume] = {}
        self._ct_lock = threading.Lock()

    @staticmethod
    def _stable_id(prefix: str, path_str: str) -> str:
        return f"{prefix}_{hashlib.sha1(path_str.lower().encode('utf-8')).hexdigest()[:14]}"

    def is_accessible(self) -> bool:
        return self.root_path.exists()

    def build_index_async(self) -> None:
        if self._index_building:
            return
        threading.Thread(target=self._build_index, daemon=True).start()

    def _build_index(self) -> None:
        with self._index_lock:
            if self._index_building:
                return
            self._index_building = True
        try:
            if not self.root_path.exists():
                return
            index: dict[str, list[Path]] = {}
            with os.scandir(self.root_path) as it:
                for entry in it:
                    if not entry.is_dir():
                        continue
                    name = entry.name
                    if not name or not name[0].isdigit():
                        continue
                    chart_key = name.split("-")[0]
                    index.setdefault(chart_key, []).append(Path(entry.path))
            with self._index_lock:
                self._dir_index = index
                self._index_ready = True
        except Exception as e:
            print(f"[DicomEngine] Index error: {e}")
        finally:
            with self._index_lock:
                self._index_building = False

    def find_patient_dirs(self, chart_no: str) -> list[Path]:
        chart_id = normalize_chart_no(chart_no)
        if not chart_id:
            return []

        def exists(path: Path) -> bool:
            try:
                return path.is_dir()
            except Exception:
                return False

        # 123456-01 and 123456-02 are different people. Open that folder only.
        if "-" in chart_id:
            exact = self.root_path / chart_id
            if exists(exact):
                return [exact]
            prefix = chart_id.split("-")[0]
            with self._index_lock:
                for path in self._dir_index.get(prefix, []):
                    if path.name.lower() == chart_id.lower() and exists(path):
                        return [path]
            return []

        exact = self.root_path / chart_id
        if exists(exact):
            return [exact]
        return []

    def search_patients(self, query: str, limit: int = 20) -> list[dict[str, str]]:
        q = query.strip()
        if not q:
            return []
        if not self._index_ready and not self._index_building:
            self.build_index_async()
        with self._index_lock:
            keys = list(self._dir_index.keys())
        prefix = [k for k in keys if k.startswith(q)]
        contains = [k for k in keys if q in k and not k.startswith(q)]
        candidates = (prefix + contains)[:limit]
        futures = {self._io_pool.submit(self._peek_patient_info, c): c for c in candidates}
        by_chart: dict[str, dict[str, str]] = {}
        for fut in as_completed(futures):
            info = fut.result()
            by_chart[info["chart_no"]] = info
        return [by_chart[c] for c in candidates if c in by_chart]

    def _peek_patient_info(self, chart_no: str) -> dict[str, str]:
        dirs = self.find_patient_dirs(chart_no)
        name, sex, birth = "", "", ""
        for pdir in dirs:
            for dcm in self._iter_sample_dcms(pdir, max_count=2):
                meta = self._read_dcm_meta(dcm)
                name = name or meta.get("patient_name", "")
                sex = sex or meta.get("patient_sex", "")
                birth = birth or meta.get("patient_birth", "")
                if name:
                    break
            if name:
                break
        return {"chart_no": chart_no, "name": name or f"환자 {chart_no}", "sex": sex, "birth_date": birth}

    def _iter_sample_dcms(self, pdir: Path, max_count: int = 2) -> list[Path]:
        out: list[Path] = []
        try:
            date_dirs = sorted([Path(e.path) for e in os.scandir(pdir) if e.is_dir()], reverse=True)
            for dd in date_dirs[:2]:
                for mod in os.scandir(dd):
                    if not mod.is_dir():
                        continue
                    for f in os.scandir(mod.path):
                        if f.is_file() and f.name.lower().endswith(".dcm"):
                            out.append(Path(f.path))
                            if len(out) >= max_count:
                                return out
        except Exception:
            pass
        return out

    def get_patient_studies(self, chart_no: str) -> dict[str, Any]:
        chart_clean = normalize_chart_no(chart_no)
        dirs = self.find_patient_dirs(chart_clean)

        grouped: dict[str, list[dict[str, Any]]] = {tab: [] for tab in MODALITY_TABS}
        patient_meta = {"chart_no": chart_clean, "name": "", "sex": "", "birth_date": "", "age": ""}

        ct3d_dirs: list[tuple[Path, str]] = []
        two_d_tasks: list[tuple[Path, str, str, Path | None, dict[str, str]]] = []

        for pdir in dirs:
            try:
                date_dirs = sorted(
                    [Path(e.path) for e in os.scandir(pdir) if e.is_dir()],
                    key=lambda p: p.name,
                    reverse=True,
                )
            except Exception:
                continue
            for dd in date_dirs:
                study_date = self._format_date(dd.name)
                try:
                    mod_dirs = [Path(e.path) for e in os.scandir(dd) if e.is_dir()]
                except Exception:
                    continue
                for md in mod_dirs:
                    mod_name = md.name.upper()
                    if mod_name == "CT3D":
                        ct3d_dirs.append((md, study_date))
                    elif mod_name in ("MULTI_2D", "CT"):
                        try:
                            entries = list(os.scandir(md))
                        except Exception:
                            continue
                        jpg_by_stem: dict[str, Path] = {}
                        dcms: list[Path] = []
                        for e in entries:
                            if not e.is_file():
                                continue
                            low = e.name.lower()
                            p = Path(e.path)
                            if low.endswith(".dcm"):
                                dcms.append(p)
                            elif low.endswith(".jpg") and not low.endswith("_ori.jpg"):
                                jpg_by_stem[p.stem] = p
                        study_ini = self._read_study_ini(md) if mod_name == "MULTI_2D" else {}
                        self._apply_ini_patient(patient_meta, study_ini)
                        for dcm in dcms:
                            two_d_tasks.append((dcm, mod_name, study_date, jpg_by_stem.get(dcm.stem), study_ini))

        # Parallel SMB header scan
        meta_futures = {self._io_pool.submit(self._read_dcm_meta, t[0]): t for t in two_d_tasks}
        for fut in as_completed(meta_futures):
            dcm, mod_folder, study_date, thumb_path, study_ini = meta_futures[fut]
            meta = fut.result()
            patient_id = (meta.get("patient_id") or "").strip()
            if patient_id and "-" in chart_clean and patient_id != chart_clean:
                continue
            self._update_patient_meta(patient_meta, meta)
            tab = self._classify_2d(meta, mod_folder)
            if tab not in grouped:
                continue
            time_str = meta.get("study_time") or ""
            item = {
                "id": self._stable_id("img", str(dcm)),
                "modality": tab,
                "dicom_modality": meta.get("modality", ""),
                "description": meta.get("study_desc", ""),
                "date": study_date,
                "time": time_str,
                "datetime": f"{study_date} {time_str}".strip(),
                "sort_key": f"{study_date} {time_str}_{dcm.name}",
                "rows": meta.get("rows", 0),
                "cols": meta.get("cols", 0),
                "pixel_spacing": self._resolve_pixel_spacing(meta.get("pixel_spacing"), study_ini),
                "file_path": str(dcm),
                "thumb_path": str(thumb_path) if thumb_path else "",
                "source": "dicom",
                "kvp": study_ini.get("kvp", ""),
                "ma": study_ini.get("ma", ""),
                "age": study_ini.get("age", ""),
                "tooth_slot": (
                    meta.get("tooth_slot")
                    or classify_tooth_slot(dcm.name, meta.get("study_desc", ""), meta.get("series_desc", ""))
                    or classify_tooth_slot(*ini_position_texts(study_ini))
                ),
            }
            grouped[tab].append(item)

        for md, study_date in ct3d_dirs:
            ct_item = self._scan_ct3d_dir(md, chart_clean, study_date, patient_meta)
            if ct_item:
                grouped["ct"].append(ct_item)

        self._scan_local_captures(chart_clean, grouped)

        for tab in MODALITY_TABS:
            grouped[tab].sort(key=lambda x: x.get("sort_key", ""), reverse=True)

        if not patient_meta["birth_date"] and patient_meta.get("ini_birth"):
            patient_meta["birth_date"] = patient_meta.pop("ini_birth")
        else:
            patient_meta.pop("ini_birth", None)

        if not patient_meta["name"]:
            patient_meta["name"] = f"환자 {chart_clean}"

        return {
            "patient": patient_meta,
            "counts": {tab: len(grouped[tab]) for tab in MODALITY_TABS},
            "items": grouped,
        }

    def _scan_ct3d_dir(
        self, md: Path, chart_no: str, study_date: str, patient_meta: dict[str, str]
    ) -> dict[str, Any] | None:
        try:
            files = list(os.scandir(md))
        except Exception:
            return None
        dcms = sorted([Path(f.path) for f in files if f.is_file() and f.name.lower().endswith(".dcm")])
        if not dcms:
            return None
        thumb_jpg = next((Path(f.path) for f in files if f.is_file() and f.name.lower().endswith(".jpg")), None)
        first_meta = self._read_dcm_meta(dcms[0])
        patient_id = (first_meta.get("patient_id") or "").strip()
        if patient_id and "-" in chart_no and patient_id != chart_no:
            return None
        self._update_patient_meta(patient_meta, first_meta)

        rows = first_meta.get("rows") or 0
        cols = first_meta.get("cols") or 0
        ps = first_meta.get("pixel_spacing") or [0.2, 0.2]
        st = first_meta.get("slice_thickness") or ps[0]
        fov_x = round(cols * ps[1]) if cols else 0
        fov_z = round(len(dcms) * st) if len(dcms) else 0
        time_str = first_meta.get("study_time") or ""

        return {
            "id": self._stable_id(f"ct_{chart_no}", str(md)),
            "modality": "ct",
            "date": study_date,
            "time": time_str,
            "datetime": f"{study_date} {time_str}".strip(),
            "sort_key": f"{study_date} {time_str}",
            "slices": len(dcms),
            "rows": rows,
            "cols": cols,
            "fov": f"{fov_x}×{fov_z}mm" if fov_x and fov_z else "",
            "description": first_meta.get("study_desc") or first_meta.get("model") or "CBCT",
            "dir_path": str(md),
            "dcms": [str(p) for p in dcms],
            "thumb_path": str(thumb_jpg) if thumb_jpg else "",
        }

    def _scan_local_captures(self, chart_no: str, grouped: dict[str, list[dict[str, Any]]]) -> None:
        cap_dir = self.captures_dir / chart_no
        if not cap_dir.is_dir():
            return
        for f in sorted(cap_dir.glob("*.jpg"), reverse=True):
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))
            try:
                with Image.open(f) as im:
                    w, h = im.size
            except Exception:
                w, h = 0, 0
            grouped["camera"].append(
                {
                    "id": self._stable_id("cap", str(f)),
                    "modality": "camera",
                    "dicom_modality": "IO",
                    "description": "구강카메라 (촬영)",
                    "date": ts.split(" ")[0],
                    "time": ts.split(" ")[1],
                    "datetime": ts,
                    "sort_key": f"{ts}_{f.name}",
                    "rows": h,
                    "cols": w,
                    "pixel_spacing": [0.0, 0.0],
                    "file_path": str(f),
                    "thumb_path": str(f),
                    "source": "local_capture",
                }
            )

    def _read_dcm_meta(self, path: Path) -> dict[str, Any]:
        key = str(path)
        if key in self._meta_cache:
            return self._meta_cache[key]
        meta_file = self.meta_cache_dir / f"{self._stable_id('m', key)}.json"
        if self.enable_cache and meta_file.exists():
            try:
                cached = json.loads(meta_file.read_text(encoding="utf-8"))
                if "tooth_slot" in cached:
                    self._meta_cache[key] = cached
                    return cached
            except Exception:
                pass

        meta: dict[str, Any] = {}
        try:
            ds = pydicom.dcmread(key, stop_before_pixels=True, force=True)
            meta["patient_id"] = str(getattr(ds, "PatientID", "") or "").strip()
            meta["patient_name"] = str(getattr(ds, "PatientName", "") or "").replace("^", " ").strip()
            meta["patient_sex"] = str(getattr(ds, "PatientSex", "") or "").strip()
            meta["patient_birth"] = str(getattr(ds, "PatientBirthDate", "") or "").strip()
            meta["modality"] = str(getattr(ds, "Modality", "") or "").upper().strip()
            meta["study_desc"] = str(getattr(ds, "StudyDescription", "") or "").strip()
            meta["series_desc"] = str(getattr(ds, "SeriesDescription", "") or "").strip()
            meta["model"] = str(getattr(ds, "ManufacturerModelName", "") or "").strip()
            meta["photometric"] = str(getattr(ds, "PhotometricInterpretation", "") or "").upper().strip()
            meta["samples"] = int(getattr(ds, "SamplesPerPixel", 1) or 1)
            meta["rows"] = int(getattr(ds, "Rows", 0) or 0)
            meta["cols"] = int(getattr(ds, "Columns", 0) or 0)

            ps_raw = getattr(ds, "PixelSpacing", None) or getattr(ds, "ImagerPixelSpacing", None)
            if ps_raw and len(ps_raw) >= 2:
                try:
                    meta["pixel_spacing"] = [float(ps_raw[0]), float(ps_raw[1])]
                except Exception:
                    meta["pixel_spacing"] = [0.0, 0.0]
            else:
                meta["pixel_spacing"] = [0.0, 0.0]

            st_raw = getattr(ds, "SliceThickness", None)
            try:
                meta["slice_thickness"] = float(st_raw) if st_raw else None
            except Exception:
                meta["slice_thickness"] = None

            t_raw = str(getattr(ds, "StudyTime", "") or getattr(ds, "ContentTime", "") or "").strip()
            meta["study_time"] = f"{t_raw[:2]}:{t_raw[2:4]}" if len(t_raw) >= 4 and t_raw[:4].isdigit() else ""
            meta["tooth_slot"] = classify_tooth_slot(*dataset_position_texts(ds), path.name)
        except Exception:
            meta.setdefault("tooth_slot", "")

        self._meta_cache[key] = meta
        if self.enable_cache and meta:
            try:
                meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return meta

    def _classify_2d(self, meta: dict[str, Any], mod_folder: str) -> str:
        mod = meta.get("modality", "")
        desc = (meta.get("study_desc", "") + " " + meta.get("series_desc", "")).upper()
        photo = meta.get("photometric", "")
        samples = meta.get("samples", 1)

        if mod_folder == "CT":
            return "ct_capture"
        if "CAMERA" in desc or "PHOTO" in desc or "COLOR" in desc or (
            mod in ("IO", "XC") and (samples == 3 or "RGB" in photo)
        ):
            return "camera"
        if "CEPH" in desc or (mod in ("DX", "CR") and "PANO" not in desc):
            return "cephalo"
        if mod == "PX" or "PANO" in desc:
            return "panorama"
        if mod == "IO" or "INTRA" in desc or "SENSOR" in desc or "PA" in desc:
            return "intraoral"

        rows = meta.get("rows") or 1
        cols = meta.get("cols") or 1
        if (cols / rows) >= 1.65:
            return "panorama"
        if max(rows, cols) >= 1600:
            return "cephalo"
        return "intraoral"

    def _read_study_ini(self, folder: Path) -> dict[str, str]:
        """Read one Will-Master UTF-16 study INI. ChartNo is not a folder key."""
        try:
            ini_path = next(
                (Path(e.path) for e in os.scandir(folder) if e.is_file() and e.name.lower().endswith(".ini")),
                None,
            )
        except Exception:
            return {}
        if ini_path is None:
            return {}
        try:
            raw = ini_path.read_bytes()
            if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
                text = raw.decode("utf-16", errors="replace")
            else:
                text = raw.decode("cp949", errors="replace")
        except Exception:
            return {}
        kv: dict[str, str] = {}
        for line in text.splitlines():
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            kv[key.strip().lstrip("\ufeff")] = val.strip()
        return {
            "name": kv.get("Name", ""),
            "sex": kv.get("Sex", ""),
            "age": kv.get("Age", ""),
            "birth_date": kv.get("BirthDate", ""),
            "kvp": kv.get("KVP", ""),
            "ma": kv.get("MA", ""),
            "spacing_x": kv.get("SpacingX", ""),
            "spacing_y": kv.get("SpacingY", ""),
        }

    @staticmethod
    def _resolve_pixel_spacing(dicom_ps, ini: dict[str, str] | None) -> list[float]:
        """Row, column mm/px. DICOM PixelSpacing wins; study INI fills gaps."""
        row = col = 0.0
        if dicom_ps and len(dicom_ps) >= 2:
            try:
                row, col = float(dicom_ps[0]), float(dicom_ps[1])
            except (TypeError, ValueError):
                row = col = 0.0
        ini = ini or {}
        try:
            ini_col = float(ini.get("spacing_x") or 0)
        except (TypeError, ValueError):
            ini_col = 0.0
        try:
            ini_row = float(ini.get("spacing_y") or 0)
        except (TypeError, ValueError):
            ini_row = 0.0
        if row <= 0 and ini_row > 0:
            row = ini_row
        if col <= 0 and ini_col > 0:
            col = ini_col
        if row <= 0 < col:
            row = col
        if col <= 0 < row:
            col = row
        return [row, col]

    @staticmethod
    def _apply_ini_patient(target: dict[str, str], ini: dict[str, str]) -> None:
        if not ini:
            return
        if not target.get("name") and ini.get("name"):
            target["name"] = ini["name"]
        if not target.get("sex") and ini.get("sex"):
            target["sex"] = ini["sex"]
        if not target.get("age") and ini.get("age"):
            target["age"] = ini["age"]
        if not target.get("ini_birth") and ini.get("birth_date"):
            target["ini_birth"] = ini["birth_date"]

    @staticmethod
    def _update_patient_meta(target: dict[str, str], meta: dict[str, Any]) -> None:
        if not target["name"] and meta.get("patient_name"):
            target["name"] = meta["patient_name"]
        if not target["sex"] and meta.get("patient_sex"):
            target["sex"] = meta["patient_sex"]
        if not target["birth_date"] and meta.get("patient_birth"):
            target["birth_date"] = meta["patient_birth"]

    @staticmethod
    def _format_date(raw: str) -> str:
        m = re.match(r"^(\d{4})(\d{2})(\d{2})$", raw)
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else raw

    # ---------- Native Zero-Copy NumPy 2D Image Loading ----------

    def load_2d_array(self, item: dict[str, Any]) -> np.ndarray:
        """Return uint8 2D grayscale (H,W) or RGB (H,W,3) C-contiguous NumPy array."""
        path = Path(item["file_path"])
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))

        ds = pydicom.dcmread(str(path), force=True)
        arr = _read_pixel_array(ds)
        if arr.ndim == 3:
            if arr.dtype != np.uint8:
                a = arr.astype(np.float32)
                lo, hi = float(a.min()), float(a.max())
                arr = np.clip((a - lo) / max(hi - lo, 1e-5) * 255.0, 0, 255).astype(np.uint8)
            return np.ascontiguousarray(arr)

        arr_f = arr.astype(np.float32)
        slope = _dicom_float(getattr(ds, "RescaleSlope", None), 1.0)
        intercept = _dicom_float(getattr(ds, "RescaleIntercept", None), 0.0)
        if slope != 1.0 or intercept != 0.0:
            arr_f = arr_f * slope + intercept

        wc = _dicom_float(getattr(ds, "WindowCenter", None), None)
        ww = _dicom_float(getattr(ds, "WindowWidth", None), None)

        amin, amax = float(arr_f.min()), float(arr_f.max())
        if wc is not None and ww is not None and ww > 1 and amax <= (wc + ww * 2):
            lo, hi = wc - ww / 2.0, wc + ww / 2.0
        else:
            lo, hi = float(np.percentile(arr_f, 0.5)), float(np.percentile(arr_f, 99.5))
            if hi <= lo:
                lo, hi = amin, amax

        out = np.clip((arr_f - lo) / max(hi - lo, 1e-5) * 255.0, 0, 255).astype(np.uint8)
        if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            out = 255 - out
        return np.ascontiguousarray(out)

    def peek_thumbnail(self, item: dict[str, Any]) -> str:
        """Return an existing JPG path. Does not decode DICOM."""
        tp = item.get("thumb_path") or ""
        if tp and os.path.exists(tp):
            return tp
        cache_path = self.thumb_cache_dir / f"{item['id']}.jpg"
        if self.enable_cache and cache_path.exists():
            return str(cache_path)
        return ""

    def ensure_thumbnail(self, item: dict[str, Any]) -> str:
        """Return a JPG path, decoding DICOM only when no sidecar or cache exists."""
        hit = self.peek_thumbnail(item)
        if hit:
            return hit
        cache_path = self.thumb_cache_dir / f"{item['id']}.jpg"
        arr = self.load_2d_array(item)
        img = Image.fromarray(arr, mode="RGB" if arr.ndim == 3 else "L")
        img.thumbnail((280, 280))
        img.save(cache_path, format="JPEG", quality=85)
        return str(cache_path)

    def get_thumbnail_file(self, item: dict[str, Any]) -> str:
        return self.ensure_thumbnail(item)

    def shutdown(self) -> None:
        self._io_pool.shutdown(wait=False, cancel_futures=True)

    # ---------- Native 3D CT Volume & Instant NumPy Slicing ----------

    def load_ct_volume(
        self,
        series_item: dict[str, Any],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> CTVolume:
        series_id = series_item["id"]
        with self._ct_lock:
            if series_id in self._ct_volumes:
                v = self._ct_volumes[series_id]
                if progress_cb:
                    progress_cb(v.slices, v.slices)
                return v

        npy_path = self.ct_cache_dir / f"{series_id}.npy"
        meta_path = self.ct_cache_dir / f"{series_id}.json"
        if self.enable_cache and npy_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                vol = np.load(str(npy_path), mmap_mode="r")
                ct_vol = CTVolume(
                    series_id=series_id,
                    volume=vol,
                    pixel_spacing=tuple(meta["pixel_spacing"]),
                    slice_thickness=float(meta["slice_thickness"]),
                    rows=int(vol.shape[1]),
                    cols=int(vol.shape[2]),
                    slices=int(vol.shape[0]),
                    study_date=series_item["date"],
                    description=series_item["description"],
                )
                with self._ct_lock:
                    self._ct_volumes[series_id] = ct_vol
                if progress_cb:
                    progress_cb(ct_vol.slices, ct_vol.slices)
                return ct_vol
            except Exception:
                pass

        paths: list[str] = list(series_item["dcms"])
        total = len(paths)
        if total == 0:
            raise ValueError("CT series has no DICOM files")

        header = pydicom.dcmread(paths[0], stop_before_pixels=True, force=True)
        z0 = _ipp_z(header)
        z1 = z0
        if total > 1:
            z1 = _ipp_z(pydicom.dcmread(paths[-1], stop_before_pixels=True, force=True))
        # Will-Master names run from the high Z end. Match the old IPP ascending order.
        if z0 is not None and z1 is not None and z0 > z1:
            paths.reverse()

        rows = int(getattr(header, "Rows", 0) or 0)
        cols = int(getattr(header, "Columns", 0) or 0)
        if rows < 1 or cols < 1:
            raise ValueError("CT slice size missing")
        slope = _dicom_float(getattr(header, "RescaleSlope", None), 1.0)
        intercept = _dicom_float(getattr(header, "RescaleIntercept", None), 0.0)
        if slope is None:
            slope = 1.0
        if intercept is None:
            intercept = 0.0
        signed = int(getattr(header, "PixelRepresentation", 0) or 0) == 1
        bits = int(getattr(header, "BitsAllocated", 16) or 16)
        samples = int(getattr(header, "SamplesPerPixel", 1) or 1)
        ts = _transfer_syntax(header)
        fast = (
            libjpeg is not None
            and ts == _JPEG_LOSSLESS_70
            and bits == 16
            and samples == 1
        )
        ps_raw = getattr(header, "PixelSpacing", [0.2, 0.2])
        ps = (
            (_dicom_float(ps_raw[0], 0.2) or 0.2, _dicom_float(ps_raw[1], 0.2) or 0.2)
            if len(ps_raw) >= 2
            else (0.2, 0.2)
        )
        st = _dicom_float(getattr(header, "SliceThickness", None), ps[0])
        if st is None:
            st = ps[0]

        vol = np.empty((total, rows, cols), dtype=np.int16)

        def decode_one(idx_path: tuple[int, str]) -> None:
            idx, path = idx_path
            dest = vol[idx]
            if fast:
                try:
                    with open(path, "rb") as handle:
                        blob = _encapsulated_jpeg(handle.read())
                    _store_ct_slice(dest, libjpeg.decode(blob), rows, cols, signed, slope, intercept)
                    return
                except Exception:
                    pass
            ds = pydicom.dcmread(path, force=True)
            _store_ct_slice(dest, _read_pixel_array(ds), rows, cols, signed, slope, intercept)

        done = 0
        futures = [self._io_pool.submit(decode_one, (i, p)) for i, p in enumerate(paths)]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if progress_cb and (done % 8 == 0 or done == total):
                progress_cb(done, total)

        ct_vol = CTVolume(
            series_id=series_id,
            volume=vol,
            pixel_spacing=ps,
            slice_thickness=st,
            rows=int(vol.shape[1]),
            cols=int(vol.shape[2]),
            slices=int(vol.shape[0]),
            study_date=series_item["date"],
            description=series_item["description"],
        )

        if self.enable_cache:
            threading.Thread(
                target=self._persist_ct_cache,
                args=(npy_path, meta_path, vol, ps, st),
                daemon=True,
            ).start()

        with self._ct_lock:
            if len(self._ct_volumes) >= 2:
                oldest = min(self._ct_volumes.values(), key=lambda x: x.loaded_at).series_id
                del self._ct_volumes[oldest]
            self._ct_volumes[series_id] = ct_vol
        return ct_vol

    def _persist_ct_cache(self, npy_path: Path, meta_path: Path, vol: np.ndarray, ps: tuple[float, float], st: float):
        try:
            existing = sorted(self.ct_cache_dir.glob("*.npy"), key=lambda p: p.stat().st_mtime)
            while len(existing) >= 5:
                old = existing.pop(0)
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
            part = npy_path.with_name(npy_path.stem + ".part.npy")
            np.save(str(part), vol)
            os.replace(part, npy_path)
            meta_path.write_text(json.dumps({"pixel_spacing": list(ps), "slice_thickness": st}), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def window_slice(sl: np.ndarray, ww: float, wl: float, invert: bool = False) -> np.ndarray:
        """Vectorized HU windowing -> contiguous uint8 array (~0.6ms for 800x800!)."""
        lo = wl - ww * 0.5
        scale = 255.0 / max(ww, 1e-5)
        out = np.clip((sl.astype(np.float32) - lo) * scale, 0, 255).astype(np.uint8)
        if invert:
            out = 255 - out
        return np.ascontiguousarray(out)

    def get_mpr_slice(
        self, ct_vol: CTVolume, plane: str, index: int, ww: float, wl: float, invert: bool = False
    ) -> np.ndarray:
        vol = ct_vol.volume
        if plane == "axial":
            sl = vol[max(0, min(ct_vol.slices - 1, index)), :, :]
        elif plane == "coronal":
            sl = np.flipud(vol[:, max(0, min(ct_vol.rows - 1, index)), :])
        elif plane == "sagittal":
            sl = np.flipud(vol[:, :, max(0, min(ct_vol.cols - 1, index))])
        else:
            raise ValueError(plane)
        return self.window_slice(sl, ww, wl, invert)

    def sample_oriented_slice(
        self,
        ct_vol: CTVolume,
        origin: np.ndarray,
        right: np.ndarray,
        down: np.ndarray,
        ww: float,
        wl: float,
        invert: bool = False,
        out_w: int = 0,
        out_h: int = 0,
        anchor_x: float = 0.0,
        anchor_y: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any], tuple[float, float]]:
        """Slice through origin at one voxel per pixel. The anchor pixel stays on the intersection."""
        vol = ct_vol.volume
        nz, ny, nx = vol.shape
        right = np.asarray(right, dtype=np.float64)
        down = np.asarray(down, dtype=np.float64)
        right /= max(float(np.linalg.norm(right)), 1e-8)
        down /= max(float(np.linalg.norm(down)), 1e-8)
        origin = np.asarray(origin, dtype=np.float64)
        out_w = max(2, int(out_w))
        out_h = max(2, int(out_h))
        pr = float(origin @ right)
        pd = float(origin @ down)
        cols = np.arange(out_w, dtype=np.float32) - np.float32(anchor_x)
        rows = np.arange(out_h, dtype=np.float32) - np.float32(anchor_y)
        rr, dd = np.meshgrid(cols, rows)
        x = origin[0] + rr * right[0] + dd * down[0]
        y = origin[1] + rr * right[1] + dd * down[1]
        z = origin[2] + rr * right[2] + dd * down[2]
        xi = np.rint(x).astype(np.int32)
        yi = np.rint(y).astype(np.int32)
        zi = np.rint(z).astype(np.int32)
        valid = (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny) & (zi >= 0) & (zi < nz)
        hu = np.full((out_h, out_w), -1000, dtype=np.int16)
        hu[valid] = vol[zi[valid], yi[valid], xi[valid]]
        image = self.window_slice(hu, ww, wl, invert)
        frame = {
            "right": right,
            "down": down,
            "r0": pr - float(anchor_x),
            "r1": pr - float(anchor_x) + float(out_w - 1),
            "d0": pd - float(anchor_y),
            "d1": pd - float(anchor_y) + float(out_h - 1),
        }
        cross = (
            float(np.clip(anchor_x / max(out_w - 1, 1), 0.0, 1.0)),
            float(np.clip(anchor_y / max(out_h - 1, 1), 0.0, 1.0)),
        )
        return image, frame, cross
