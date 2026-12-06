"""
Load flow comparison helpers.

GUI-independent functions that run either load flow solver with timing,
run both on the same network, and build the per-iteration table shown
on the Load Flow screen, so the iteration counts are produced by code
that can be unit-tested.
"""

from __future__ import annotations

import time

from app.analysis.fast_decoupled import solve_fast_decoupled
from app.analysis.load_flow import LoadFlowError, LoadFlowResult, SolverMethod
from app.analysis.newton_raphson import solve_newton_raphson
from app.models.network import PowerSystemNetwork

# Fast Decoupled converges linearly, so it legitimately needs a higher limit.
DEFAULT_MAX_ITERATIONS = {
    SolverMethod.NEWTON_RAPHSON: 20,
    SolverMethod.FAST_DECOUPLED: 100,
}


def timed_solve(
    network: PowerSystemNetwork,
    method: SolverMethod,
    tolerance: float = 1e-6,
    max_iterations: int | None = None,
    enforce_reactive_limits: bool = True,
) -> tuple[LoadFlowResult, float]:
    """Run one solver and return (result, run time in milliseconds)."""
    if method is SolverMethod.NEWTON_RAPHSON:
        solver = solve_newton_raphson
    elif method is SolverMethod.FAST_DECOUPLED:
        solver = solve_fast_decoupled
    else:
        raise LoadFlowError(f"Unknown load flow method: {method}")

    if max_iterations is None:
        max_iterations = DEFAULT_MAX_ITERATIONS[method]

    start = time.perf_counter()
    result = solver(
        network,
        tolerance=tolerance,
        max_iterations=max_iterations,
        enforce_reactive_limits=enforce_reactive_limits,
    )
    return result, (time.perf_counter() - start) * 1000.0


def compare_methods(
    network: PowerSystemNetwork,
    tolerance: float = 1e-6,
    max_iterations_nr: int | None = None,
    max_iterations_fd: int | None = None,
    enforce_reactive_limits: bool = True,
) -> dict[SolverMethod, tuple[LoadFlowResult, float]]:
    """Run both solvers on the same network: {method: (result, ms)}.

    Neither solver modifies the network, so both see identical input.
    """
    return {
        SolverMethod.NEWTON_RAPHSON: timed_solve(
            network, SolverMethod.NEWTON_RAPHSON, tolerance,
            max_iterations_nr, enforce_reactive_limits),
        SolverMethod.FAST_DECOUPLED: timed_solve(
            network, SolverMethod.FAST_DECOUPLED, tolerance,
            max_iterations_fd, enforce_reactive_limits),
    }


def iteration_rows(result: LoadFlowResult) -> list[tuple[int, float]]:
    """Per-iteration maximum power mismatch as (iteration, mismatch).

    Row 0 is the flat start; row k is the state after k iterations, so a
    converged run has `result.iterations + 1` rows.
    """
    return list(enumerate(result.mismatch_history))
