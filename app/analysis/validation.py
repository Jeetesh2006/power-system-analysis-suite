"""
IEEE Test System Validation.

Section 17 of the DA1 proposal requires that validation be actually
performed rather than merely claimed, producing a report of expected
value, calculated value, error, tolerance, and PASS/FAIL.

This module holds published reference solutions for the IEEE test
systems and compares the solver output against them element by element.

SOURCE OF REFERENCE DATA
------------------------
The IEEE 14-bus reference solution below is the published converged
load flow from the University of Washington Power System Test Case
Archive / MATPOWER `case14`, tabulated to three decimal places in
voltage magnitude and two in angle.

TOLERANCE RATIONALE
-------------------
The published tables are rounded to 3 decimal places, so a calculated
value can legitimately differ from the printed one by up to 0.0005 pu
purely from rounding. The default voltage tolerance of 0.002 pu sits
comfortably above that rounding floor while still being tight enough
to catch a genuine formulation error (omitting the bus 9 shunt
capacitor, for instance, shifts local voltages by roughly 0.02 pu --
an order of magnitude above this tolerance).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.analysis.load_flow import LoadFlowResult

# Published IEEE 14-bus converged solution: bus -> (|V| pu, angle degrees)
IEEE_14_BUS_REFERENCE: dict[int, tuple[float, float]] = {
    1: (1.060, 0.00),
    2: (1.045, -4.98),
    3: (1.010, -12.72),
    4: (1.019, -10.33),
    5: (1.020, -8.78),
    6: (1.070, -14.22),
    7: (1.062, -13.37),
    8: (1.090, -13.36),
    9: (1.056, -14.94),
    10: (1.051, -15.10),
    11: (1.057, -14.79),
    12: (1.055, -15.07),
    13: (1.050, -15.16),
    14: (1.036, -16.04),
}

# Published total real power loss, per unit on 100 MVA base.
IEEE_14_BUS_TOTAL_LOSS_PU = 0.1339

DEFAULT_VOLTAGE_TOLERANCE = 0.002  # pu
DEFAULT_ANGLE_TOLERANCE = 0.10  # degrees
DEFAULT_LOSS_TOLERANCE = 0.002  # pu


@dataclass
class ValidationRow:
    """One expected-versus-calculated comparison."""

    quantity: str
    expected: float
    calculated: float
    tolerance: float
    unit: str = ""

    @property
    def error(self) -> float:
        return abs(self.calculated - self.expected)

    @property
    def passed(self) -> bool:
        return self.error <= self.tolerance

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"


@dataclass
class ValidationReport:
    """Complete validation outcome for one test system."""

    system_name: str
    method: str
    rows: list[ValidationRow] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(row.passed for row in self.rows)

    @property
    def pass_count(self) -> int:
        return sum(1 for row in self.rows if row.passed)

    @property
    def max_error(self) -> float:
        return max((row.error for row in self.rows), default=0.0)

    def to_text(self) -> str:
        """Render the report as a fixed-width table for console or PDF."""
        header = (
            f"Validation report: {self.system_name} ({self.method})\n"
            f"{'Quantity':<22} {'Expected':>10} {'Calculated':>12} "
            f"{'Error':>10} {'Tolerance':>10}  Status\n"
            f"{'-' * 78}"
        )
        lines = [header]
        for row in self.rows:
            lines.append(
                f"{row.quantity:<22} {row.expected:>10.4f} "
                f"{row.calculated:>12.4f} {row.error:>10.5f} "
                f"{row.tolerance:>10.4f}  {row.status}"
            )
        lines.append("-" * 78)
        overall = "PASS" if self.passed else "FAIL"
        lines.append(
            f"Overall: {overall}  ({self.pass_count}/{len(self.rows)} checks "
            f"passed, max error {self.max_error:.5f})"
        )
        return "\n".join(lines)


def validate_ieee_14_bus(
    result: LoadFlowResult,
    voltage_tolerance: float = DEFAULT_VOLTAGE_TOLERANCE,
    angle_tolerance: float = DEFAULT_ANGLE_TOLERANCE,
    loss_tolerance: float = DEFAULT_LOSS_TOLERANCE,
) -> ValidationReport:
    """Compare a solved IEEE 14-bus result against published values.

    Checks voltage magnitude and angle at all 14 buses, plus total real
    power loss -- 29 individual checks in total.
    """
    report = ValidationReport(
        system_name="IEEE 14-Bus System", method=result.method.value
    )

    for bus_number in sorted(IEEE_14_BUS_REFERENCE):
        expected_vm, expected_va = IEEE_14_BUS_REFERENCE[bus_number]
        calculated_vm, calculated_va = result.voltage_at(bus_number)

        report.rows.append(
            ValidationRow(
                quantity=f"Bus {bus_number} |V|",
                expected=expected_vm,
                calculated=calculated_vm,
                tolerance=voltage_tolerance,
                unit="pu",
            )
        )
        report.rows.append(
            ValidationRow(
                quantity=f"Bus {bus_number} angle",
                expected=expected_va,
                calculated=calculated_va,
                tolerance=angle_tolerance,
                unit="deg",
            )
        )

    report.rows.append(
        ValidationRow(
            quantity="Total real loss",
            expected=IEEE_14_BUS_TOTAL_LOSS_PU,
            calculated=result.total_p_loss,
            tolerance=loss_tolerance,
            unit="pu",
        )
    )

    return report


def compare_solvers(
    result_a: LoadFlowResult, result_b: LoadFlowResult, tolerance: float = 1e-6
) -> ValidationReport:
    """Cross-check two solvers against each other on the same network.

    Two independently implemented algorithms converging on the same
    answer is meaningful evidence of correctness: a shared bug would
    have to be present in both the Jacobian formulation and the
    decoupled approximation to escape detection here.
    """
    report = ValidationReport(
        system_name="Solver cross-check",
        method=f"{result_a.method.value} vs {result_b.method.value}",
    )

    for bus_number in result_a.bus_numbers:
        vm_a, va_a = result_a.voltage_at(bus_number)
        vm_b, va_b = result_b.voltage_at(bus_number)
        report.rows.append(
            ValidationRow(
                quantity=f"Bus {bus_number} |V|",
                expected=vm_a,
                calculated=vm_b,
                tolerance=tolerance,
                unit="pu",
            )
        )

    report.rows.append(
        ValidationRow(
            quantity="Total real loss",
            expected=result_a.total_p_loss,
            calculated=result_b.total_p_loss,
            tolerance=tolerance,
            unit="pu",
        )
    )

    return report
