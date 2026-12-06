"""
Load Flow Analysis page.

Run Newton-Raphson or Fast Decoupled (or both), configure tolerance and
iteration limit, and see the results (Section 9 of the proposal).

Iteration counts are shown in three places: a banner with the count for
each method, a comparison table (method, converged, iterations, final
mismatch, loss, run time), and a per-iteration mismatch table for the
method currently displayed. The convergence plot overlays every method
that has been run.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.analysis.load_flow import LoadFlowError, SolverMethod
from app.analysis.load_flow_compare import (
    DEFAULT_MAX_ITERATIONS, iteration_rows, timed_solve,
)
from app.gui.app_state import AppState
from app.gui.widgets.plot_canvas import PlotCanvas

METHODS = [SolverMethod.NEWTON_RAPHSON, SolverMethod.FAST_DECOUPLED]


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return table


class LoadFlowPage(QWidget):
    """Configure and run load flow solves; view results, iterations, plots."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        # Most recent (result, milliseconds) per method.
        self._results: dict[SolverMethod, tuple] = {}

        form = QFormLayout()
        self.method_combo = QComboBox()
        self.method_combo.addItems([m.value for m in METHODS])
        self.tolerance_spin = QDoubleSpinBox()
        self.tolerance_spin.setDecimals(10)
        self.tolerance_spin.setRange(1e-10, 1.0)
        self.tolerance_spin.setValue(1e-6)
        self.tolerance_spin.setSingleStep(1e-7)
        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 500)
        self.max_iter_spin.setValue(DEFAULT_MAX_ITERATIONS[METHODS[0]])
        form.addRow("Method:", self.method_combo)
        form.addRow("Tolerance (pu):", self.tolerance_spin)
        form.addRow("Max iterations:", self.max_iter_spin)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)

        run_btn = QPushButton("Run Selected Method")
        run_btn.setMinimumHeight(36)
        run_btn.clicked.connect(self._run)
        both_btn = QPushButton("Run Both && Compare")
        both_btn.setMinimumHeight(36)
        both_btn.clicked.connect(self._run_both)

        buttons = QVBoxLayout()
        buttons.addWidget(run_btn)
        buttons.addWidget(both_btn)
        top_bar = QHBoxLayout()
        top_bar.addLayout(form)
        top_bar.addLayout(buttons)
        top_bar.addStretch()

        self.iter_label = QLabel()
        self.iter_label.setStyleSheet(
            "font-size: 17px; font-weight: 700; color: #21295c; "
            "background-color: #f0f4f8; padding: 10px; border-radius: 6px;")
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)

        self.results_table = _table(
            ["Bus", "|V| (pu)", "Angle (deg)", "P gen", "Q gen", "P load", "Q load"])
        self.iter_table = _table(["Iteration", "Max mismatch (pu)"])
        self.compare_table = _table(
            ["Method", "Converged", "Iterations", "Final mismatch (pu)",
             "Total P loss (MW)", "Time (ms)"])
        self.voltage_plot = PlotCanvas()
        self.convergence_plot = PlotCanvas()

        middle = QSplitter(Qt.Orientation.Horizontal)
        middle.addWidget(self.iter_table)
        middle.addWidget(self.compare_table)
        plots_row = QSplitter(Qt.Orientation.Horizontal)
        plots_row.addWidget(self.voltage_plot)
        plots_row.addWidget(self.convergence_plot)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.results_table)
        splitter.addWidget(middle)
        splitter.addWidget(plots_row)

        layout = QVBoxLayout(self)
        layout.addLayout(top_bar)
        layout.addWidget(self.iter_label)
        layout.addWidget(self.status_label)
        layout.addWidget(splitter)

        self.state.network_changed.connect(self._on_network_changed)
        self._reset_displays()

    # --- helpers -------------------------------------------------------

    def _selected_method(self) -> SolverMethod:
        return METHODS[0] if self.method_combo.currentText() == METHODS[0].value else METHODS[1]

    def _on_method_changed(self, *_args) -> None:
        # Fast Decoupled converges linearly, so it gets a higher default limit.
        self.max_iter_spin.setValue(DEFAULT_MAX_ITERATIONS[self._selected_method()])

    def _reset_displays(self) -> None:
        self._results = {}
        self.iter_label.setText("Iterations: run a method to see its iteration count.")
        self.status_label.setText("No load flow run yet.")
        for table in (self.results_table, self.iter_table, self.compare_table):
            table.setRowCount(0)
        for plot in (self.voltage_plot, self.convergence_plot):
            plot.clear()
            plot.draw()

    def _on_network_changed(self) -> None:
        self._reset_displays()
        self.status_label.setText("Network changed -- run load flow again.")

    # --- running -------------------------------------------------------

    def _solve(self, method: SolverMethod, max_iterations: int):
        """Run one solver; show a friendly dialog and return None on failure."""
        try:
            return timed_solve(self.state.network, method,
                               tolerance=self.tolerance_spin.value(),
                               max_iterations=max_iterations)
        except LoadFlowError as exc:
            QMessageBox.critical(self, "Load flow failed", str(exc))
        except Exception as exc:  # pragma: no cover - safety net
            QMessageBox.critical(self, "Unexpected error", str(exc))
        return None

    def _run(self) -> None:
        method = self._selected_method()
        outcome = self._solve(method, self.max_iter_spin.value())
        if outcome is None:
            return
        self._results[method] = outcome
        self._show(method)
        self._persist(outcome[0])

    def _run_both(self) -> None:
        """Run both solvers on the same network. Each uses at least its own
        default iteration limit so Fast Decoupled is not cut off by a limit
        chosen for Newton-Raphson."""
        for method in METHODS:
            limit = max(self.max_iter_spin.value(), DEFAULT_MAX_ITERATIONS[method])
            outcome = self._solve(method, limit)
            if outcome is None:
                return
            self._results[method] = outcome
            self._persist(outcome[0])
        self._show(self._selected_method())

    def _persist(self, result) -> None:
        if self.state.current_case_id is None:
            return
        try:
            self.state.result_repo.save_result(
                case_id=self.state.current_case_id, analysis_type="load_flow",
                result_data={"bus_numbers": result.bus_numbers, "vm": result.vm,
                             "va": result.va, "total_p_loss": result.total_p_loss,
                             "total_q_loss": result.total_q_loss,
                             "iterations": result.iterations,
                             "mismatch_history": result.mismatch_history},
                method=result.method.value, converged=result.converged)
        except Exception:
            pass  # history is a convenience, not a requirement

    # --- display -------------------------------------------------------

    def _show(self, method: SolverMethod) -> None:
        result, _ms = self._results[method]
        self.state.last_load_flow_result = result
        self._fill_banner()
        self._fill_status(result)
        self._fill_results_table(result)
        self._fill_iteration_table(result)
        self._fill_compare_table()
        self._plot_voltage(result)
        self._plot_convergence()

    def _fill_banner(self) -> None:
        parts = []
        for m in METHODS:
            if m in self._results:
                r = self._results[m][0]
                note = "" if r.converged else " (NOT converged)"
                parts.append(f"{m.value}: {r.iterations} iterations{note}")
            else:
                parts.append(f"{m.value}: not run yet")
        self.iter_label.setText("Iterations  |  " + "   |   ".join(parts))

    def _fill_status(self, result) -> None:
        status = "CONVERGED" if result.converged else "DID NOT CONVERGE"
        self.status_label.setText(
            f"{result.method.value}: {status} in {result.iterations} iterations "
            f"(final max mismatch {result.max_mismatch:.3e} pu). "
            f"Total P loss {result.total_p_loss * 100:.2f} MW, "
            f"total Q loss {result.total_q_loss * 100:.2f} MVAr.")
        self.status_label.setStyleSheet(
            "color: #1a2233;" if result.converged else "color: #c9553d; font-weight: 600;")

    def _fill_results_table(self, result) -> None:
        self.results_table.setRowCount(len(result.bus_numbers))
        for row, bus in enumerate(result.bus_numbers):
            values = [str(bus), f"{result.vm[row]:.4f}", f"{result.va_degrees[row]:.3f}",
                      f"{result.p_gen[row]:.4f}", f"{result.q_gen[row]:.4f}",
                      f"{result.p_load[row]:.4f}", f"{result.q_load[row]:.4f}"]
            for col, value in enumerate(values):
                self.results_table.setItem(row, col, QTableWidgetItem(value))

    def _fill_iteration_table(self, result) -> None:
        rows = iteration_rows(result)
        self.iter_table.setRowCount(len(rows))
        for row, (k, mismatch) in enumerate(rows):
            self.iter_table.setItem(
                row, 0, QTableWidgetItem(f"{k} (flat start)" if k == 0 else str(k)))
            self.iter_table.setItem(row, 1, QTableWidgetItem(f"{mismatch:.3e}"))

    def _fill_compare_table(self) -> None:
        self.compare_table.setRowCount(len(self._results))
        for row, m in enumerate(m for m in METHODS if m in self._results):
            r, ms = self._results[m]
            values = [m.value, "yes" if r.converged else "NO", str(r.iterations),
                      f"{r.max_mismatch:.2e}", f"{r.total_p_loss * 100:.2f}", f"{ms:.1f}"]
            for col, value in enumerate(values):
                self.compare_table.setItem(row, col, QTableWidgetItem(value))

    def _plot_voltage(self, result) -> None:
        self.voltage_plot.clear()
        ax = self.voltage_plot.axes
        ax.plot(result.bus_numbers, result.vm, marker="o", linewidth=1.5)
        ax.set_xlabel("Bus number")
        ax.set_ylabel("Voltage magnitude (pu)")
        ax.set_title(f"Bus Voltage Profile ({result.method.value})")
        ax.grid(True, alpha=0.3)
        self.voltage_plot.draw()

    def _plot_convergence(self) -> None:
        """Overlay the mismatch history of every method that has been run."""
        self.convergence_plot.clear()
        ax = self.convergence_plot.axes
        for m in METHODS:
            if m in self._results:
                r = self._results[m][0]
                ax.semilogy(range(len(r.mismatch_history)), r.mismatch_history,
                            marker="o", linewidth=1.5,
                            label=f"{m.value} ({r.iterations} it.)")
        ax.set_xlabel("Iteration (0 = flat start)")
        ax.set_ylabel("Max mismatch (pu, log scale)")
        ax.set_title("Convergence History")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which="both")
        self.convergence_plot.draw()
