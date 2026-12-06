"""
Transient Stability page.

Lets the user define machine and network parameters plus a clearing
time, runs the swing equation, and shows rotor angle / rotor speed
curves and stability status -- Section 11. Also shows the equal-area
criterion diagram (power-angle curve with A1/A2 shaded), independent of
the loaded network -- this page's machine model is a classical
single-machine-infinite-bus study, not tied to a specific bus of the
currently loaded network (see stability.py's module docstring for why).
"""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

from app.analysis.stability import (
    StabilityError,
    StabilityStatus,
    SwingEquationParams,
    equal_area_criterion,
    power_angle_curve,
    simulate_swing_equation,
)
from app.gui.app_state import AppState
from app.gui.widgets.plot_canvas import PlotCanvas


class StabilityPage(QWidget):
    """Configure and run a transient stability study."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state

        form = QFormLayout()
        self.h_spin = self._spin(0.5, 20.0, 5.0, 2)
        self.pm_spin = self._spin(0.0, 3.0, 0.8, 2)
        self.e_spin = self._spin(0.5, 2.0, 1.2, 2)
        self.x_pre_spin = self._spin(0.01, 5.0, 0.65, 3)
        self.x_fault_spin = self._spin(0.01, 100.0, 50.0, 2)
        self.x_post_spin = self._spin(0.01, 5.0, 0.8, 3)
        self.clearing_spin = self._spin(0.001, 2.0, 0.15, 3)
        self.clearing_spin.setSingleStep(0.01)

        form.addRow("Inertia constant H (s):", self.h_spin)
        form.addRow("Mechanical power Pm (pu):", self.pm_spin)
        form.addRow("Internal EMF E' (pu):", self.e_spin)
        form.addRow("Pre-fault reactance X (pu):", self.x_pre_spin)
        form.addRow("Fault-on reactance X (pu):", self.x_fault_spin)
        form.addRow("Post-fault reactance X (pu):", self.x_post_spin)
        form.addRow("Clearing time (s):", self.clearing_spin)

        run_btn = QPushButton("Run Stability Study")
        run_btn.setMinimumHeight(36)
        run_btn.clicked.connect(self._run)

        top_bar = QHBoxLayout()
        top_bar.addLayout(form)
        top_bar.addWidget(run_btn)
        top_bar.addStretch()

        self.status_label = QLabel("No stability run yet.")
        self.status_label.setStyleSheet(
            "font-weight: 600; padding: 8px; border-radius: 4px; "
            "background-color: #f5f7fa;"
        )

        self.angle_plot = PlotCanvas()
        self.speed_plot = PlotCanvas()
        self.equal_area_plot = PlotCanvas()

        top_plots = QSplitter(Qt.Orientation.Horizontal)
        top_plots.addWidget(self.angle_plot)
        top_plots.addWidget(self.speed_plot)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top_plots)
        splitter.addWidget(self.equal_area_plot)

        layout = QVBoxLayout(self)
        layout.addLayout(top_bar)
        layout.addWidget(self.status_label)
        layout.addWidget(splitter)

    def _spin(self, lo: float, hi: float, value: float, decimals: int) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def _run(self) -> None:
        try:
            params = SwingEquationParams(
                h_constant=self.h_spin.value(),
                p_mechanical=self.pm_spin.value(),
                e_internal=self.e_spin.value(),
                x_prefault=self.x_pre_spin.value(),
                x_fault=self.x_fault_spin.value(),
                x_postfault=self.x_post_spin.value(),
            )
            curve = simulate_swing_equation(
                params, clearing_time=self.clearing_spin.value(), simulation_time=2.0
            )
        except StabilityError as exc:
            QMessageBox.critical(self, "Stability study failed", str(exc))
            return
        except Exception as exc:  # pragma: no cover
            QMessageBox.critical(self, "Unexpected error", str(exc))
            return

        self.state.last_stability_result = curve
        self._display_curve(curve)

        try:
            self._display_equal_area(params, curve)
        except StabilityError:
            self.equal_area_plot.clear()
            self.equal_area_plot.axes.set_title("Equal-area criterion not applicable")
            self.equal_area_plot.draw()

        if self.state.current_case_id is not None:
            try:
                self.state.result_repo.save_result(
                    case_id=self.state.current_case_id,
                    analysis_type="stability",
                    result_data={
                        "clearing_time": curve.clearing_time,
                        "max_angle_deg": curve.max_angle_deg,
                        "status": curve.status.value,
                    },
                    method="Swing equation (RK45)",
                    converged=(curve.status is StabilityStatus.STABLE),
                )
            except Exception:
                pass

    def _display_curve(self, curve) -> None:
        color = "#1c7293" if curve.status is StabilityStatus.STABLE else "#c9553d"
        bg = "#e8f5ee" if curve.status is StabilityStatus.STABLE else "#fbe4de"
        self.status_label.setStyleSheet(
            f"font-weight: 600; padding: 8px; border-radius: 4px; "
            f"background-color: {bg}; color: {color};"
        )
        self.status_label.setText(
            f"Status: {curve.status.value}   |   Max rotor angle: "
            f"{curve.max_angle_deg:.2f} deg   |   Clearing time: "
            f"{curve.clearing_time * 1000:.1f} ms"
        )

        self.angle_plot.clear()
        self.angle_plot.axes.plot(curve.time, curve.delta_degrees, linewidth=1.5)
        self.angle_plot.axes.axvline(
            curve.clearing_time, color="gray", linestyle="--", linewidth=1,
            label="Clearing time",
        )
        self.angle_plot.axes.set_xlabel("Time (s)")
        self.angle_plot.axes.set_ylabel("Rotor angle (deg)")
        self.angle_plot.axes.set_title("Rotor Angle vs Time")
        self.angle_plot.axes.legend(fontsize=8)
        self.angle_plot.axes.grid(True, alpha=0.3)
        self.angle_plot.draw()

        self.speed_plot.clear()
        self.speed_plot.axes.plot(curve.time, curve.omega, linewidth=1.5, color="#d98e2b")
        self.speed_plot.axes.axvline(
            curve.clearing_time, color="gray", linestyle="--", linewidth=1
        )
        self.speed_plot.axes.set_xlabel("Time (s)")
        self.speed_plot.axes.set_ylabel("Speed deviation (pu)")
        self.speed_plot.axes.set_title("Rotor Speed Deviation vs Time")
        self.speed_plot.axes.grid(True, alpha=0.3)
        self.speed_plot.draw()

    def _display_equal_area(self, params: SwingEquationParams, curve) -> None:
        """Draw the power-angle curves with the accelerating (A1) and
        decelerating (A2) areas shaded, at the SAME clearing angle the
        time-domain run actually reached -- so the two independent
        methods (see stability.py docstring) can be visually compared."""
        clearing_angle = curve.delta[curve.time <= curve.clearing_time][-1]
        eac = equal_area_criterion(params, clearing_angle)

        delta_deg_fault, p_e_fault = power_angle_curve(params.p_max(params.x_fault))
        delta_deg_post, p_e_post = power_angle_curve(params.p_max(params.x_postfault))

        self.equal_area_plot.clear()
        ax = self.equal_area_plot.axes
        ax.plot(delta_deg_fault, p_e_fault, label="Fault-on P-delta curve", color="#c9553d")
        ax.plot(delta_deg_post, p_e_post, label="Post-fault P-delta curve", color="#1c7293")
        ax.axhline(params.p_mechanical, color="gray", linestyle="--", linewidth=1, label="Pm")

        d0_deg = math.degrees(eac.delta_0)
        dc_deg = math.degrees(eac.delta_clearing)
        dmax_deg = math.degrees(eac.delta_max)

        fill_a1 = np.linspace(d0_deg, dc_deg, 50)
        ax.fill_between(
            fill_a1, params.p_mechanical,
            params.p_max(params.x_fault) * np.sin(np.radians(fill_a1)),
            alpha=0.3, color="#c9553d", label=f"A1 = {eac.area_accelerating:.3f}",
        )
        fill_a2 = np.linspace(dc_deg, dmax_deg, 50)
        ax.fill_between(
            fill_a2, params.p_max(params.x_postfault) * np.sin(np.radians(fill_a2)),
            params.p_mechanical, alpha=0.3, color="#1c7293",
            label=f"A2 = {eac.area_decelerating_available:.3f} available",
        )

        ax.set_xlabel("Rotor angle (deg)")
        ax.set_ylabel("Power (pu)")
        ax.set_title(f"Equal-Area Criterion  ({'STABLE' if eac.stable else 'UNSTABLE'})")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
        self.equal_area_plot.draw()
