"""
Y-Bus / Z-Bus Viewer page.

Displays the bus admittance and impedance matrices as readable
complex-number tables, with real/imaginary/magnitude/angle columns as
Section 7 of the proposal specifies ("Allow the user to inspect: Real
part, Imaginary part, Magnitude, Angle").
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.ybus import build_ybus, check_ybus_symmetry, is_connected, ybus_to_table
from app.core.zbus import ZBusError, build_zbus_from_ybus, verify_zbus, zbus_to_table
from app.gui.app_state import AppState


class YBusZBusPage(QWidget):
    """Builds and displays Y-Bus and Z-Bus for the current network."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state

        toolbar = QHBoxLayout()
        build_btn = QPushButton("Build Y-Bus / Z-Bus")
        build_btn.clicked.connect(self._build)
        toolbar.addWidget(build_btn)
        toolbar.addStretch()

        self.status_label = QLabel("Not yet built.")
        self.status_label.setWordWrap(True)

        self.ybus_label = QLabel("Y-Bus (non-zero elements)")
        self.ybus_label.setStyleSheet("font-weight: 600;")
        self.ybus_table = self._make_table()

        self.zbus_label = QLabel("Z-Bus (all elements)")
        self.zbus_label.setStyleSheet("font-weight: 600;")
        self.zbus_table = self._make_table()

        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.status_label)
        layout.addWidget(self.ybus_label)
        layout.addWidget(self.ybus_table)
        layout.addWidget(self.zbus_label)
        layout.addWidget(self.zbus_table)

        self.state.network_changed.connect(self._on_network_changed)

    def _make_table(self) -> QTableWidget:
        table = QTableWidget()
        headers = ["From", "To", "Real", "Imag", "Magnitude", "Angle (deg)"]
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return table

    def _on_network_changed(self) -> None:
        self.status_label.setText("Network changed -- click 'Build Y-Bus / Z-Bus' to recompute.")
        self.ybus_table.setRowCount(0)
        self.zbus_table.setRowCount(0)

    def _build(self) -> None:
        network = self.state.network
        try:
            ybus, index_map = build_ybus(network)
        except Exception as exc:
            QMessageBox.critical(self, "Y-Bus construction failed", str(exc))
            return

        symmetric = check_ybus_symmetry(ybus)
        connected = is_connected(network)
        status_lines = [
            f"Y-Bus: {ybus.shape[0]} x {ybus.shape[1]}, "
            f"symmetric={'yes' if symmetric else 'NO'}, "
            f"connected={'yes' if connected else 'NO'}",
        ]

        self._populate(self.ybus_table, ybus_to_table(ybus, index_map))

        try:
            zbus = build_zbus_from_ybus(ybus)
        except ZBusError as exc:
            status_lines.append(f"Z-Bus could not be built: {exc}")
            self.zbus_table.setRowCount(0)
            self.status_label.setText("\n".join(status_lines))
            return

        verified, max_error = verify_zbus(ybus, zbus)
        status_lines.append(
            f"Z-Bus: {zbus.shape[0]} x {zbus.shape[1]}, "
            f"Z*Y=I {'verified' if verified else 'FAILED'} (max error {max_error:.2e})"
        )
        self._populate(self.zbus_table, zbus_to_table(zbus, index_map))
        self.status_label.setText("\n".join(status_lines))

    def _populate(self, table: QTableWidget, records: list[dict]) -> None:
        table.setRowCount(len(records))
        for row, rec in enumerate(records):
            values = [
                str(rec["from_bus"]), str(rec["to_bus"]),
                f"{rec['real']:.5f}", f"{rec['imag']:.5f}",
                f"{rec['magnitude']:.5f}", f"{rec['angle_deg']:.2f}",
            ]
            for col, value in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(value))
