"""Tests for the load flow comparison helpers (iteration counts shown in the GUI)."""

import numpy as np
import pytest

from app.analysis.load_flow import LoadFlowError, SolverMethod
from app.analysis.load_flow_compare import compare_methods, iteration_rows, timed_solve
from app.config import TEST_CASES_DIR
from app.models.network import PowerSystemNetwork

CASES = ["ieee_6_bus", "ieee_14_bus", "ieee_30_bus", "sample_3_bus"]


def load_case(name):
    return PowerSystemNetwork.load_json(TEST_CASES_DIR / f"{name}.json")


class TestIterationCounts:
    @pytest.mark.parametrize("case", CASES)
    def test_both_methods_converge_with_positive_iteration_counts(self, case):
        for result, _ms in compare_methods(load_case(case), tolerance=1e-6).values():
            assert result.converged
            assert result.iterations >= 1

    @pytest.mark.parametrize("case", CASES)
    def test_newton_raphson_needs_fewer_iterations_than_fast_decoupled(self, case):
        results = compare_methods(load_case(case), tolerance=1e-6)
        assert (results[SolverMethod.NEWTON_RAPHSON][0].iterations
                < results[SolverMethod.FAST_DECOUPLED][0].iterations)

    @pytest.mark.parametrize("case", CASES)
    def test_iteration_table_has_one_row_per_iteration_plus_flat_start(self, case):
        for result, _ms in compare_methods(load_case(case), tolerance=1e-6).values():
            rows = iteration_rows(result)
            assert len(rows) == result.iterations + 1
            assert rows[0][0] == 0
            assert rows[-1][1] < result.tolerance
            assert rows[0][1] > rows[-1][1]

    def test_timing_is_reported(self):
        _result, ms = timed_solve(load_case("ieee_14_bus"), SolverMethod.NEWTON_RAPHSON)
        assert ms > 0

    def test_unknown_method_rejected(self):
        with pytest.raises(LoadFlowError):
            timed_solve(load_case("ieee_6_bus"), "bogus")


class TestSolversAgreeWithReactiveLimitsEnforced:
    """Regression: Fast Decoupled once re-read the generator's original Q
    setpoint after a PV->PQ switch instead of clamping it at the limit, giving
    28.05 MW of loss on the 30-bus system against Newton-Raphson's 19.85 MW."""

    @pytest.mark.parametrize("case", CASES)
    def test_same_solution_with_limits_enforced(self, case):
        results = compare_methods(load_case(case), tolerance=1e-8,
                                  enforce_reactive_limits=True)
        nr = results[SolverMethod.NEWTON_RAPHSON][0]
        fd = results[SolverMethod.FAST_DECOUPLED][0]
        assert np.allclose(nr.vm, fd.vm, atol=1e-5)
        assert nr.total_p_loss == pytest.approx(fd.total_p_loss, abs=1e-5)
