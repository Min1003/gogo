from __future__ import annotations

import sys

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication

from core.config import load_config
from ui.main_window import MainWindow
from ui.theme import DARK_QSS


def main() -> int:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("Hanseoul")
    app.setStyleSheet(DARK_QSS)

    cfg = load_config()
    win = MainWindow(cfg)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
