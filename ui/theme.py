from __future__ import annotations

import numpy as np
from PyQt5.QtGui import QImage, QPixmap


def numpy_to_qimage(arr: np.ndarray) -> QImage:
    """Convert contiguous uint8 grayscale (H,W) or RGB (H,W,3) NumPy array to QImage."""
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    if c.ndim == 2:
        h, w = c.shape
        qimg = QImage(c.data, w, h, w, QImage.Format_Grayscale8)
        return qimg.copy()
    if c.ndim == 3 and c.shape[2] == 3:
        h, w, _ = c.shape
        qimg = QImage(c.data, w, h, w * 3, QImage.Format_RGB888)
        return qimg.copy()
    raise ValueError(f"Unsupported array shape: {c.shape}")


def numpy_to_qpixmap(arr: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(numpy_to_qimage(arr))


DARK_QSS = """
QMainWindow, QDialog, QWidget {
    background-color: #070b12;
    color: #e5edf8;
    font-family: "Malgun Gothic", "Segoe UI", sans-serif;
    font-size: 12px;
}

QFrame#TopBar {
    background-color: #0d1421;
    border-bottom: 1px solid #1e2d45;
}

QFrame#SideBar {
    background-color: #0d1421;
    border-right: 1px solid #1e2d45;
}

QFrame#PatientPill {
    background-color: #121c2d;
    border: 1px solid #1e2d45;
    border-radius: 8px;
}

QLabel#BrandLogo {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 800;
    border-radius: 6px;
    padding: 3px 6px;
}

QLabel#PatientName {
    font-size: 14px;
    font-weight: 700;
    color: #ffffff;
}

QLabel#PatientMeta {
    font-size: 12px;
    color: #8aa0be;
}

QLineEdit {
    background-color: #070b12;
    color: #e5edf8;
    border: 1px solid #1e2d45;
    border-radius: 7px;
    padding: 5px 10px;
}
QLineEdit:focus {
    border-color: #2563eb;
}

QPushButton {
    background-color: #121c2d;
    color: #e5edf8;
    border: 1px solid #1e2d45;
    border-radius: 7px;
    padding: 5px 10px;
}
QPushButton:hover {
    background-color: #1b2840;
}
QPushButton:checked, QPushButton[active="true"] {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 700;
}

QPushButton#TabBtn {
    background-color: transparent;
    border: none;
    color: #8aa0be;
    padding: 6px 12px;
    border-radius: 6px;
    font-weight: 600;
}
QPushButton#TabBtn:hover {
    background-color: #1b2840;
    color: #ffffff;
}
QPushButton#TabBtn:checked {
    background-color: #2563eb;
    color: #ffffff;
}

QPushButton#ToolBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    color: #8aa0be;
    padding: 4px 2px;
    font-size: 10px;
}
QPushButton#ToolBtn:hover {
    background-color: #1b2840;
    color: #ffffff;
}
QPushButton#ToolBtn:checked {
    background-color: rgba(37, 99, 235, 0.32);
    border-color: #2563eb;
    color: #ffffff;
}

QPushButton#SyncBtn:checked {
    background-color: rgba(34, 197, 94, 0.18);
    border-color: #16a34a;
    color: #86efac;
}

QPushButton#AccentBtn {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 700;
}
QPushButton#AccentBtn:hover {
    background-color: #1d4ed8;
}

QListWidget {
    background-color: #0d1421;
    border: 1px solid #1e2d45;
    border-radius: 6px;
    outline: none;
}
QListWidget::item {
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item:selected {
    background-color: rgba(37, 99, 235, 0.35);
    border: 1px solid #2563eb;
}

QScrollBar:horizontal, QScrollBar:vertical {
    background: #0d1421;
    width: 8px;
    height: 8px;
}
QScrollBar::handle:horizontal, QScrollBar::handle:vertical {
    background: #1e2d45;
    border-radius: 4px;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #1e2d45;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #2563eb;
}
QProgressBar {
    background-color: #070b12;
    border: 1px solid #1e2d45;
    border-radius: 5px;
    text-align: center;
    color: #ffffff;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 4px;
}
"""
