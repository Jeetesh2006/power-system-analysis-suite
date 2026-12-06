"""
Matplotlib-in-PyQt6 canvas widget.

A single small wrapper used by every page that needs a plot (voltage
profile, convergence history, rotor-angle swing curve, equal-area
diagram, distribution voltage profile), so the Matplotlib/Qt
integration boilerplate is written once (Section 15 of the proposal:
"Use Matplotlib integrated into PyQt6").
"""

from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QVBoxLayout, QWidget


class PlotCanvas(QWidget):
    """A Matplotlib figure embedded as a Qt widget, with one axes ready
    to draw on via `self.axes`.

    Usage:
        canvas = PlotCanvas()
        canvas.axes.plot(x, y)
        canvas.draw()
        canvas.save_png("/path/to/file.png")
    """

    def __init__(self, parent: QWidget | None = None, width: float = 6.0,
                 height: float = 4.0, dpi: int = 100) -> None:
        super().__init__(parent)

        self.figure = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.figure)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

    def clear(self) -> None:
        """Clear the axes for a fresh plot, keeping the same figure."""
        self.axes.clear()

    def draw(self) -> None:
        """Redraw the canvas after updating self.axes."""
        self.canvas.draw()

    def save_png(self, path: str) -> None:
        """Save the current figure as a PNG (Section 15: 'saved as PNG')."""
        self.figure.savefig(path, dpi=150, bbox_inches="tight")
