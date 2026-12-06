"""
Unit tests for the load flow solvers (Newton-Raphson and Fast Decoupled).

The most important tests here are the IEEE 14-bus validations, which
compare against published reference values rather than against the
code's own output -- the only kind of test that can catch a formulation
error rather than just a regression.
"""

import numpy as np
import pytest

from app.analysis.fast_decoupled import (
    build_b_double_prime,
    build_b_prime,
    solve_fast_decoupled,
)
from app.analysis.load_flow import (
    LoadFlowError,
    SolverMethod,
    build_bus_index,
    calculate_injections,
    scheduled_injections,
)
from app.analysis.newton_raphson import build_jacobian, solve_newton_raphson
from app.analysis.validation import (
    IEEE_14_BUS_REFERENCE,
    compare_solvers,
    validate_ieee_14_bus,
)
from app.config import TEST_CASES_DIR
from app.core.ybus import build_ybus
from app.models.bus import Bus, BusType
from app.models.network import PowerSystemNetwork
from app.models.transmission_line import TransmissionLine


def load_case(name: str) -> PowerSystemNetwork:
    return PowerSystemNetwork.load_json(TEST_CASES_DIR / f"{name}.json")


class TestBusIndexing:
    def test_partitions_by_type(self):
        net = load_case("ieee_14_bus")
        idx = build_bus_index(net)
        assert idx.n == 14
        assert idx.slack == 0  # bus 1 is slack, first in sorted order
        assert len(idx.pv) == 4
        assert len(idx.pq) == 9
        assert len(idx.non_slack) == 13

    def test_no_slack_bus_raises(self):
        net = PowerSystemNetwork(name="no slack")
        net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.PQ, base_kv=100.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.01, x=0.1))
        with pytest.raises(LoadFlowError, match="No SLACK bus"):
            build_bus_index(net)

    def test_multiple_slack_buses_raises(self):
        net = PowerSystemNetwork(name="two slack")
        net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.SLACK, base_kv=100.0))
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.01, x=0.1))
        with pytest.raises(LoadFlowError, match="SLACK buses"):
            build_bus_index(net)

    def test_scheduled_injection_sign_convention(self):
        """Generation positive, load negative."""
        net = load_case("ieee_14_bus")
        idx = build_bus_index(net)
        p_sched, q_sched = scheduled_injections(net, idx)
        # Bus 3 has a generator (P=0) and a large load (94.2 MW) -> net negative
        i3 = idx.index_map[3]
        assert p_sched[i3] < 0
        # Bus 2 generates 40 MW and consumes 21.7 MW -> net positive
        i2 = idx.index_map[2]
        assert p_sched[i2] > 0


class TestPowerInjectionEquations:
    def test_injection_at_flat_start_two_bus(self):
        """With both voltages at 1.0 pu and 0 rad, no current flows, so
        injections are determined solely by shunt elements (here zero)."""
        net = PowerSystemNetwork(name="2-bus")
        net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.01, x=0.1))
        ybus, _ = build_ybus(net)
        vm = np.array([1.0, 1.0])
        va = np.array([0.0, 0.0])
        p, q = calculate_injections(ybus, vm, va)
        assert np.allclose(p, 0.0, atol=1e-12)
        assert np.allclose(q, 0.0, atol=1e-12)

    def test_injections_sum_to_losses(self):
        """Sum of all bus injections equals total network losses."""
        net = load_case("ieee_14_bus")
        result = solve_newton_raphson(net, tolerance=1e-10, enforce_reactive_limits=False)
        assert np.sum(result.p_injection) == pytest.approx(
            result.total_p_loss, abs=1e-6
        )


class TestJacobian:
    def test_jacobian_dimensions(self):
        net = load_case("ieee_14_bus")
        ybus, _ = build_ybus(net)
        idx = build_bus_index(net)
        vm = np.ones(14)
        va = np.zeros(14)
        p, q = calculate_injections(ybus, vm, va)
        jac = build_jacobian(ybus, vm, va, p, q, idx)
        expected = len(idx.non_slack) + len(idx.pq)
        assert jac.shape == (expected, expected)

    def test_jacobian_is_nonsingular_at_flat_start(self):
        net = load_case("ieee_14_bus")
        ybus, _ = build_ybus(net)
        idx = build_bus_index(net)
        vm = np.ones(14)
        va = np.zeros(14)
        p, q = calculate_injections(ybus, vm, va)
        jac = build_jacobian(ybus, vm, va, p, q, idx)
        assert np.linalg.cond(jac) < 1e10


class TestNewtonRaphsonConvergence:
    @pytest.mark.parametrize(
        "case", ["ieee_6_bus", "ieee_14_bus", "ieee_30_bus"]
    )
    def test_converges_on_ieee_systems(self, case):
        result = solve_newton_raphson(
            load_case(case), tolerance=1e-8, max_iterations=30
        )
        assert result.converged, result.message
        assert result.max_mismatch < 1e-8

    @pytest.mark.parametrize(
        "case", ["ieee_6_bus", "ieee_14_bus", "ieee_30_bus"]
    )
    def test_converges_in_few_iterations(self, case):
        """Quadratic convergence means iteration count stays low and
        roughly independent of network size."""
        result = solve_newton_raphson(
            load_case(case), tolerance=1e-8, max_iterations=30,
            enforce_reactive_limits=False,
        )
        assert result.iterations <= 6

    def test_quadratic_convergence_pattern(self):
        """Each iteration should roughly square the previous error."""
        result = solve_newton_raphson(
            load_case("ieee_14_bus"), tolerance=1e-10, max_iterations=30,
            enforce_reactive_limits=False,
        )
        history = result.mismatch_history
        # By the third iteration the mismatch should have dropped by
        # many orders of magnitude from the first.
        assert history[0] / history[2] > 1e2

    def test_invalid_tolerance_rejected(self):
        with pytest.raises(LoadFlowError):
            solve_newton_raphson(load_case("ieee_6_bus"), tolerance=0.0)

    def test_invalid_iteration_limit_rejected(self):
        with pytest.raises(LoadFlowError):
            solve_newton_raphson(load_case("ieee_6_bus"), max_iterations=0)

    def test_non_convergence_returns_result_not_exception(self):
        """A failure to converge should still return a result, so the
        GUI can show the partial solution and mismatch history."""
        result = solve_newton_raphson(
            load_case("ieee_30_bus"), tolerance=1e-12, max_iterations=1,
            enforce_reactive_limits=False,
        )
        assert not result.converged
        assert "did not converge" in result.message.lower()
        assert len(result.mismatch_history) >= 1


class TestFastDecoupledConvergence:
    @pytest.mark.parametrize(
        "case", ["ieee_6_bus", "ieee_14_bus", "ieee_30_bus"]
    )
    def test_converges_on_ieee_systems(self, case):
        result = solve_fast_decoupled(
            load_case(case), tolerance=1e-8, max_iterations=200
        )
        assert result.converged, result.message

    def test_b_prime_dimensions(self):
        net = load_case("ieee_14_bus")
        idx = build_bus_index(net)
        b_prime = build_b_prime(net, idx)
        assert b_prime.shape == (13, 13)  # 14 buses minus slack

    def test_b_double_prime_dimensions(self):
        net = load_case("ieee_14_bus")
        ybus, _ = build_ybus(net)
        idx = build_bus_index(net)
        b_dp = build_b_double_prime(ybus, idx)
        assert b_dp.shape == (9, 9)  # 9 PQ buses

    def test_b_prime_is_symmetric(self):
        net = load_case("ieee_14_bus")
        idx = build_bus_index(net)
        b_prime = build_b_prime(net, idx)
        assert np.allclose(b_prime, b_prime.T)

    def test_b_matrices_are_real(self):
        net = load_case("ieee_14_bus")
        ybus, _ = build_ybus(net)
        idx = build_bus_index(net)
        assert np.isrealobj(build_b_prime(net, idx))
        assert np.isrealobj(build_b_double_prime(ybus, idx))

    def test_needs_more_iterations_than_newton_raphson(self):
        """FDLF converges linearly, NR quadratically -- FDLF should take
        strictly more iterations for the same tolerance."""
        nr = solve_newton_raphson(
            load_case("ieee_14_bus"), tolerance=1e-8, max_iterations=50,
            enforce_reactive_limits=False,
        )
        fd = solve_fast_decoupled(
            load_case("ieee_14_bus"), tolerance=1e-8, max_iterations=200,
            enforce_reactive_limits=False,
        )
        assert fd.iterations > nr.iterations


class TestSolverAgreement:
    @pytest.mark.parametrize(
        "case", ["ieee_6_bus", "ieee_14_bus", "ieee_30_bus"]
    )
    def test_both_solvers_reach_same_solution(self, case):
        """Two independently implemented algorithms converging on the
        same answer is strong mutual validation."""
        nr = solve_newton_raphson(
            load_case(case), tolerance=1e-10, max_iterations=50,
            enforce_reactive_limits=False,
        )
        fd = solve_fast_decoupled(
            load_case(case), tolerance=1e-10, max_iterations=300,
            enforce_reactive_limits=False,
        )
        assert np.allclose(nr.vm, fd.vm, atol=1e-6)
        assert np.allclose(nr.va, fd.va, atol=1e-6)
        assert nr.total_p_loss == pytest.approx(fd.total_p_loss, abs=1e-6)


class TestIEEEValidation:
    """The critical tests: comparison against PUBLISHED reference data."""

    def test_newton_raphson_matches_published_ieee_14_bus(self):
        result = solve_newton_raphson(
            load_case("ieee_14_bus"), tolerance=1e-10, max_iterations=50,
            enforce_reactive_limits=False,
        )
        report = validate_ieee_14_bus(result)
        assert report.passed, "\n" + report.to_text()
        assert report.pass_count == len(report.rows)

    def test_fast_decoupled_matches_published_ieee_14_bus(self):
        result = solve_fast_decoupled(
            load_case("ieee_14_bus"), tolerance=1e-10, max_iterations=300,
            enforce_reactive_limits=False,
        )
        report = validate_ieee_14_bus(result)
        assert report.passed, "\n" + report.to_text()

    def test_every_bus_voltage_within_tolerance(self):
        result = solve_newton_raphson(
            load_case("ieee_14_bus"), tolerance=1e-10, max_iterations=50,
            enforce_reactive_limits=False,
        )
        for bus_number, (expected_vm, expected_va) in IEEE_14_BUS_REFERENCE.items():
            vm, va = result.voltage_at(bus_number)
            assert abs(vm - expected_vm) < 0.002, f"Bus {bus_number} voltage"
            assert abs(va - expected_va) < 0.1, f"Bus {bus_number} angle"

    def test_shunt_capacitor_materially_affects_solution(self):
        """Removing the bus 9 shunt capacitor should shift voltages by
        far more than the validation tolerance -- confirming the shunt
        is genuinely required, not a cosmetic addition."""
        net_with = load_case("ieee_14_bus")
        net_without = load_case("ieee_14_bus")
        for bus in net_without.buses:
            bus.bs = 0.0

        r_with = solve_newton_raphson(
            net_with, tolerance=1e-10, enforce_reactive_limits=False
        )
        r_without = solve_newton_raphson(
            net_without, tolerance=1e-10, enforce_reactive_limits=False
        )
        max_shift = float(np.max(np.abs(r_with.vm - r_without.vm)))
        assert max_shift > 0.01

    def test_solver_cross_check_report(self):
        nr = solve_newton_raphson(
            load_case("ieee_14_bus"), tolerance=1e-10, max_iterations=50,
            enforce_reactive_limits=False,
        )
        fd = solve_fast_decoupled(
            load_case("ieee_14_bus"), tolerance=1e-10, max_iterations=300,
            enforce_reactive_limits=False,
        )
        report = compare_solvers(nr, fd, tolerance=1e-6)
        assert report.passed, "\n" + report.to_text()


class TestBranchFlowsAndLosses:
    def test_losses_are_positive(self):
        """Real power loss must be positive in every branch with
        non-zero resistance -- a negative loss would indicate a sign
        error in the flow calculation."""
        result = solve_newton_raphson(
            load_case("ieee_14_bus"), tolerance=1e-10,
            enforce_reactive_limits=False,
        )
        for flow in result.branch_flows:
            assert flow.p_loss >= -1e-9, f"{flow.name} has negative real loss"

    def test_branch_count_matches_network(self):
        net = load_case("ieee_14_bus")
        result = solve_newton_raphson(net, tolerance=1e-10)
        assert len(result.branch_flows) == net.branch_count

    def test_result_summary_is_readable(self):
        result = solve_newton_raphson(load_case("ieee_6_bus"), tolerance=1e-10)
        text = result.summary()
        assert "CONVERGED" in text
        assert "Min voltage" in text

    def test_voltage_at_unknown_bus_raises(self):
        result = solve_newton_raphson(load_case("ieee_6_bus"), tolerance=1e-10)
        with pytest.raises(LoadFlowError):
            result.voltage_at(999)
