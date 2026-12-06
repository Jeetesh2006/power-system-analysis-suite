"""
Dashboard page.

The application's landing screen: a summary of the currently loaded
case plus one-click buttons into each analysis screen, matching the
layout the proposal sketches in Section 20.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.gui.app_state import AppState
from app.core.ybus import is_connected


def _stat_card(title: str, value: str) -> QFrame:
    """A small bordered box showing one labeled statistic."""
    card = QFrame()
    card.setFrameShape(QFrame.Shape.StyledPanel)
    card.setStyleSheet(
        "QFrame { background-color: #f5f7fa; border: 1px solid #dde4ea; "
        "border-radius: 6px; padding: 8px; }"
    )
    layout = QVBoxLayout(card)
    value_label = QLabel(value)
    value_label.setStyleSheet("font-size: 20px; font-weight: 600; color: #1a2233;")
    title_label = QLabel(title)
    title_label.setStyleSheet("font-size: 11px; color: #5c6b7a;")
    layout.addWidget(value_label)
    layout.addWidget(title_label)
    return card


class DashboardPage(QWidget):
    """Landing page: case summary + navigation shortcuts.

    Args:
        state: Shared application state.
        navigate: Callback taking a page-name string (e.g. "load_flow")
            that switches the main window's stacked widget -- passed in
            from MainWindow rather than importing it, to avoid a
            circular import between the window and its pages.
    """

    def __init__(self, state: AppState, navigate) -> None:
        super().__init__()
        self.state = state
        self.navigate = navigate

        self.title_label = QLabel()
        self.title_label.setStyleSheet("font-size: 22px; font-weight: 700; color: #21295c;")

        self.stats_layout = QHBoxLayout()

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #333; font-size: 13px;")

        buttons_layout = QGridLayout()
        actions = [
            ("Run Load Flow", "load_flow"),
            ("Fault Analysis", "fault"),
            ("Stability", "stability"),
            ("Distribution", "distribution"),
            ("Y-Bus / Z-Bus", "ybus_zbus"),
            ("Network Editor", "network_editor"),
        ]
        for i, (label, page_name) in enumerate(actions):
            btn = QPushButton(label)
            btn.setMinimumHeight(40)
            btn.clicked.connect(lambda _checked, p=page_name: self.navigate(p))
            buttons_layout.addWidget(btn, i // 3, i % 3)

        layout = QVBoxLayout(self)
        layout.addWidget(self.title_label)
        layout.addSpacing(10)
        layout.addLayout(self.stats_layout)
        layout.addSpacing(10)
        layout.addWidget(self.status_label)
        layout.addSpacing(20)
        layout.addLayout(buttons_layout)
        layout.addStretch()

        self.state.network_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the summary from the current network in AppState."""
        network = self.state.network
        self.title_label.setText(f"Current Case: {network.name}")

        while self.stats_layout.count():
            item = self.stats_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.stats_layout.addWidget(_stat_card("Buses", str(network.bus_count)))
        self.stats_layout.addWidget(_stat_card("Generators", str(len(network.generators))))
        self.stats_layout.addWidget(_stat_card("Loads", str(len(network.loads))))
        self.stats_layout.addWidget(_stat_card("Branches", str(network.branch_count)))

        problems = network.validate_topology()
        lines = []
        if problems:
            lines.append("Topology issues:")
            lines.extend(f"  - {p}" for p in problems)
        else:
            lines.append("Topology: OK")
            lines.append(
                "Connectivity: OK" if is_connected(network) else "Connectivity: NOT CONNECTED"
            )

        if self.state.last_load_flow_result is not None:
            r = self.state.last_load_flow_result
            lines.append(
                f"Last load flow: {'converged' if r.converged else 'DID NOT CONVERGE'} "
                f"in {r.iterations} iterations ({r.method.value})"
            )
        if self.state.unsaved_changes:
            lines.append("(unsaved changes)")

        self.status_label.setText("\n".join(lines))
