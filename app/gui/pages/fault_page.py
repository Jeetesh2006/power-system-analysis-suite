"""
Fault Analysis page.

Lets the user pick a faulted bus, fault type, and fault impedance, run
the calculation, and see a fault summary plus per-bus voltage during
the fault -- Section 10 of the proposal. A simple color indicator flags
severe fault currents, per "Use color/status indicators carefully to
make dangerous/high-current conditions obvious."
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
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

from app.analysis.fault_analysis import (
    FaultAnalysisError,
    calculate_double_line_to_ground_fault,
    calculate_line_to_line_fault,
    calculate_single_line_to_ground_fault,
    calculate_three_phase_fault,
)
from app.gui.app_state import AppState

# A fault current above this (per unit, on the system base) is flagged
# as high-severity for the status indicator. This is a display
# threshold only, not a protection-grade setting -- real breaker rating
# decisions require the actual equipment's interrupting capacity, which
# this project does not model.
HIGH_SEVERITY_THRESHOLD_PU = 5.0

FAULT_TYPES = {
    "Three-Phase Symmetrical": calculate_three_phase_fault,
    "Single Line-to-Ground": calculate_single_line_to_ground_fault,
    "Line-to-Line": calculate_line_to_line_fault,
    "Double Line-to-Ground": calculate_double_line_to_ground_fault,
}


class FaultPage(QWidget):
    """Configure and run a fault calculation; view the fault summary."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state

        form = QFormLayout()
        self.bus_combo = QComboBox()
        self.fault_type_combo = QComboBox()
        self.fault_type_combo.addItems(list(FAULT_TYPES.keys()))
        self.impedance_spin = QDoubleSpinBox()
        self.impedance_spin.setDecimals(4)
        self.impedance_spin.setRange(0.0, 100.0)
        self.impedance_spin.setValue(0.0)
        form.addRow("Faulted bus:", self.bus_combo)
        form.addRow("Fault type:", self.fault_type_combo)
        form.addRow("Fault impedance |Zf| (pu):", self.impedance_spin)

        run_btn = QPushButton("Calculate Fault")
        run_btn.setMinimumHeight(36)
        run_btn.clicked.connect(self._run)

        top_bar = QHBoxLayout()
        top_bar.addLayout(form)
        top_bar.addWidget(run_btn)
        top_bar.addStretch()

        self.severity_label = QLabel("No fault calculated yet.")
        self.severity_label.setStyleSheet(
            "font-weight: 600; padding: 8px; border-radius: 4px; "
            "background-color: #f5f7fa;"
        )

        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("font-family: monospace; padding: 6px;")

        self.bus_voltage_table = QTableWidget()
        headers = ["Bus", "|Va| (pu)", "|Vb| (pu)", "|Vc| (pu)"]
        self.bus_voltage_table.setColumnCount(len(headers))
        self.bus_voltage_table.setHorizontalHeaderLabels(headers)
        self.bus_voltage_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        layout = QVBoxLayout(self)
        layout.addLayout(top_bar)
        layout.addWidget(self.severity_label)
        layout.addWidget(self.summary_label)
        layout.addWidget(QLabel("Bus voltages during fault:"))
        layout.addWidget(self.bus_voltage_table)

        self.state.network_changed.connect(self._on_network_changed)
        self._on_network_changed()

    def _on_network_changed(self) -> None:
        self.bus_combo.clear()
        for bus in sorted(self.state.network.buses, key=lambda b: b.bus_number):
            self.bus_combo.addItem(f"Bus {bus.bus_number}", userData=bus.bus_number)
        self.severity_label.setText("No fault calculated yet.")
        self.summary_label.setText("")
        self.bus_voltage_table.setRowCount(0)

    def _run(self) -> None:
        if self.bus_combo.count() == 0:
            QMessageBox.warning(self, "No buses", "The current network has no buses.")
            return

        bus_number = self.bus_combo.currentData()
        fault_type_name = self.fault_type_combo.currentText()
        fault_fn = FAULT_TYPES[fault_type_name]
        zf = complex(self.impedance_spin.value(), 0.0)

        try:
            result = fault_fn(self.state.network, faulted_bus=bus_number, fault_impedance=zf)
        except FaultAnalysisError as exc:
            QMessageBox.critical(self, "Fault calculation failed", str(exc))
            return
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "Unexpected error", str(exc))
            return

        self.state.last_fault_result = result
        self._display_result(result)

        if self.state.current_case_id is not None:
            try:
                self.state.result_repo.save_result(
                    case_id=self.state.current_case_id,
                    analysis_type="fault",
                    result_data={
                        "faulted_bus": result.faulted_bus,
                        "fault_current_magnitude": result.fault_current_magnitude,
                        "fault_current_angle_deg": result.fault_current_angle_deg,
                        "sequence_currents": list(result.sequence_currents),
                        "phase_currents": list(result.phase_currents),
                    },
                    method=result.fault_type.value,
                    converged=True,
                )
            except Exception:
                pass

    def _display_result(self, result) -> None:
        magnitude = result.fault_current_magnitude
        if magnitude >= HIGH_SEVERITY_THRESHOLD_PU:
            self.severity_label.setStyleSheet(
                "font-weight: 600; padding: 8px; border-radius: 4px; "
                "background-color: #fbe4de; color: #c9553d;"
            )
            severity = "HIGH"
        else:
            self.severity_label.setStyleSheet(
                "font-weight: 600; padding: 8px; border-radius: 4px; "
                "background-color: #e8f5ee; color: #1c7293;"
            )
            severity = "normal"
        self.severity_label.setText(
            f"Fault current: {magnitude:.4f} pu /_ {result.fault_current_angle_deg:.2f} deg "
            f"  [severity: {severity}]"
        )
        self.summary_label.setText(result.summary())

        buses = sorted(result.bus_voltages_during_fault.keys())
        self.bus_voltage_table.setRowCount(len(buses))
        for row, bus_number in enumerate(buses):
            va, vb, vc = result.bus_voltages_during_fault[bus_number]
            values = [str(bus_number), f"{abs(va):.4f}", f"{abs(vb):.4f}", f"{abs(vc):.4f}"]
            for col, value in enumerate(values):
                self.bus_voltage_table.setItem(row, col, QTableWidgetItem(value))
