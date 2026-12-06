"""
Radial Distribution Analysis page.

Runs the backward-forward sweep on the current network (Section 12).
Deliberately independent of the transmission Load Flow page -- per
the proposal's "Make this module independent from the transmission
load-flow solver where appropriate" -- since a meshed transmission case
loaded on the Network Editor page will correctly be rejected here as
non-radial rather than silently producing a wrong answer.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

from app.analysis.distribution import DistributionAnalysisError, solve_radial_distribution
from app.gui.app_state import AppState
from app.gui.widgets.plot_canvas import PlotCanvas


class DistributionPage(QWidget):
    """Run and display a radial distribution feeder analysis."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state

        form = QFormLayout()
        self.tolerance_spin = QDoubleSpinBox()
        self.tolerance_spin.setDecimals(10)
        self.tolerance_spin.setRange(1e-10, 1.0)
        self.tolerance_spin.setValue(1e-6)
        form.addRow("Tolerance (pu):", self.tolerance_spin)

        run_btn = QPushButton("Run Distribution Sweep")
        run_btn.setMinimumHeight(36)
        run_btn.clicked.connect(self._run)

        top_bar = QHBoxLayout()
        top_bar.addLayout(form)
        top_bar.addWidget(run_btn)
        top_bar.addStretch()

        self.status_label = QLabel(
            "Loads the current network's lines as a radial feeder rooted "
            "at its slack bus. Meshed networks will be rejected -- use the "
            "Load Flow page for those instead."
        )
        self.status_label.setWordWrap(True)

        self.results_table = QTableWidget()
        headers = ["Bus", "|V| (pu)", "Drop %"]
        self.results_table.setColumnCount(len(headers))
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.profile_plot = PlotCanvas()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.results_table)
        splitter.addWidget(self.profile_plot)

        layout = QVBoxLayout(self)
        layout.addLayout(top_bar)
        layout.addWidget(self.status_label)
        layout.addWidget(splitter)

        self.state.network_changed.connect(self._on_network_changed)

    def _on_network_changed(self) -> None:
        self.results_table.setRowCount(0)
        self.profile_plot.clear()
        self.profile_plot.draw()

    def _run(self) -> None:
        try:
            result = solve_radial_distribution(
                self.state.network, tolerance=self.tolerance_spin.value()
            )
        except DistributionAnalysisError as exc:
            QMessageBox.critical(self, "Distribution analysis failed", str(exc))
            return
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "Unexpected error", str(exc))
            return

        self.state.last_distribution_result = result
        self._display_result(result)

        if self.state.current_case_id is not None:
            try:
                self.state.result_repo.save_result(
                    case_id=self.state.current_case_id,
                    analysis_type="distribution",
                    result_data={
                        "total_p_loss": result.total_p_loss,
                        "total_q_loss": result.total_q_loss,
                        "iterations": result.iterations,
                    },
                    method="Backward-Forward Sweep",
                    converged=result.converged,
                )
            except Exception:
                pass

    def _display_result(self, result) -> None:
        status = "CONVERGED" if result.converged else "DID NOT CONVERGE"
        min_bus, min_v = result.min_voltage()
        self.status_label.setText(
            f"{status} in {result.iterations} iterations. "
            f"Min voltage {min_v:.4f} pu at bus {min_bus}. "
            f"Total P loss {result.total_p_loss:.6f} pu, "
            f"Total Q loss {result.total_q_loss:.6f} pu."
        )

        bus_numbers = sorted(result.bus_voltages.keys())
        self.results_table.setRowCount(len(bus_numbers))
        for row, bus_number in enumerate(bus_numbers):
            vm = abs(result.bus_voltages[bus_number])
            drop = result.voltage_drop_percent_at(bus_number)
            for col, value in enumerate([str(bus_number), f"{vm:.5f}", f"{drop:.3f}"]):
                self.results_table.setItem(row, col, QTableWidgetItem(value))

        self.profile_plot.clear()
        voltages = [abs(result.bus_voltages[b]) for b in bus_numbers]
        self.profile_plot.axes.plot(bus_numbers, voltages, marker="o", linewidth=1.5)
        self.profile_plot.axes.set_xlabel("Bus number")
        self.profile_plot.axes.set_ylabel("Voltage magnitude (pu)")
        self.profile_plot.axes.set_title("Distribution Voltage Profile")
        self.profile_plot.axes.grid(True, alpha=0.3)
        self.profile_plot.draw()
