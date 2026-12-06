"""
Power System Analysis Suite -- graphical entry point (Phase 9).

Run:
    python run_gui.py

This requires PyQt6, matplotlib, and a display (a normal desktop
session; on a headless Linux server, run with QT_QPA_PLATFORM=offscreen
for automated checks only -- the window won't actually be visible).

`main.py` remains the command-line demonstration of every computational
module (Phases 1-8) and is unaffected by this file.
"""

import sys

from PyQt6.QtWidgets import QApplication

from app.gui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Power System Analysis Suite")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
