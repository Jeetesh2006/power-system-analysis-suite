"""
Fast Decoupled Load Flow (FDLF) Solver.

Implements the Stott-Alsac fast decoupled method, the computational
refinement of Newton-Raphson that the DA1 proposal specifies as its
second selectable solver, following the comparison of Guaman et al. [9].

THE PHYSICAL INSIGHT
--------------------
In a high-voltage transmission network, the series reactance of a line
greatly exceeds its resistance (X >> R, typically by a factor of 5-20).
This produces two well-known decoupling properties:

  - Real power flow P is governed primarily by voltage ANGLE.
  - Reactive power flow Q is governed primarily by voltage MAGNITUDE.

In Jacobian terms, the off-diagonal blocks J2 = dP/d|V| and
J3 = dQ/d(theta) are small compared with J1 and J4. Setting them to
zero decouples the single large system into two smaller, independent
ones:

    dP / |V| = B' . d(theta)
    dQ / |V| = B'' . d|V|

THE KEY SIMPLIFICATION
-----------------------
Three further approximations, each justified by the same X >> R
assumption plus the observation that voltage magnitudes stay near 1.0
pu and angle differences across a branch stay small:

    cos(theta_ik) ~ 1        (angle differences are small)
    G_ik sin(theta_ik) << B_ik
    Q_i << B_ii |V_i|^2

These reduce the Jacobian blocks to constant matrices built purely from
the imaginary part of Y-Bus:

    B'  = -Im(Y_bus), rows/cols = non-slack buses
          (line charging and transformer taps omitted -- these affect
           reactive flow, not the angle sub-problem)
    B'' = -Im(Y_bus), rows/cols = PQ buses only
          (retains all shunt terms, since they matter for magnitude)

WHY THIS IS FASTER
------------------
B' and B'' do not depend on the voltages, so they are built and
FACTORISED ONCE before iteration begins. Each iteration then costs only
two forward/back substitutions instead of forming and factorising a
fresh Jacobian. Newton-Raphson typically needs fewer iterations, but
each FDLF iteration is much cheaper -- which is exactly the trade-off
Guaman et al. quantify, and why the net time saving only becomes
meaningful on larger networks.

CONVERGENCE CHARACTER
---------------------
FDLF converges LINEARLY (geometrically), not quadratically. Expect
roughly 8-20 iterations against Newton-Raphson's 3-5 for the same
tolerance. It also degrades on networks with high R/X ratios --
notably distribution feeders, which is precisely why this project
implements a separate ladder/backward-forward sweep method for radial
distribution systems (Phase 7) rather than reusing FDLF there.

ASSUMPTION documented: the XB variant is implemented (B' omits line
charging and tap ratios; B'' retains them), which is the formulation
that converges most reliably for transmission networks.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from app.analysis.load_flow import (
    BusIndex,
    LoadFlowError,
    LoadFlowResult,
    SolverMethod,
    assemble_result,
    build_bus_index,
    calculate_injections,
    enforce_q_limits,
    initial_voltages,
    reschedule_after_limit_switch,
    scheduled_injections,
)
from app.core.ybus import build_ybus
from app.models.network import PowerSystemNetwork

logger = logging.getLogger(__name__)


def build_b_prime(network: PowerSystemNetwork, bus_index: BusIndex) -> np.ndarray:
    """Build the B' matrix for the angle (real power) sub-problem.

    B' is assembled from branch series reactance alone: line charging,
    bus shunts and off-nominal tap ratios are all omitted, because they
    influence reactive flow rather than the angle sub-problem, and
    including them measurably degrades convergence in the XB variant.

    Each branch between buses i and j contributes 1/x to both diagonals
    and -1/x to both off-diagonals, where x is the branch's series
    reactance in per unit.

    Returns:
        A real matrix of shape (n_nonslack, n_nonslack).
    """
    n = bus_index.n
    b_full = np.zeros((n, n))

    for line in network.lines:
        if not line.in_service:
            continue
        i = bus_index.index_map[line.from_bus]
        j = bus_index.index_map[line.to_bus]
        if line.x == 0:
            raise LoadFlowError(
                f"Line '{line.name}' has zero reactance, which the Fast "
                f"Decoupled method cannot handle (B' would be infinite). "
                f"Use Newton-Raphson for this network."
            )
        b_ij = 1.0 / line.x
        b_full[i, i] += b_ij
        b_full[j, j] += b_ij
        b_full[i, j] -= b_ij
        b_full[j, i] -= b_ij

    for xfmr in network.transformers:
        if not xfmr.in_service:
            continue
        i = bus_index.index_map[xfmr.from_bus]
        j = bus_index.index_map[xfmr.to_bus]
        if xfmr.x == 0:
            raise LoadFlowError(
                f"Transformer '{xfmr.name}' has zero reactance, which the "
                f"Fast Decoupled method cannot handle."
            )
        # Tap ratio deliberately omitted -- this is the XB variant.
        b_ij = 1.0 / xfmr.x
        b_full[i, i] += b_ij
        b_full[j, j] += b_ij
        b_full[i, j] -= b_ij
        b_full[j, i] -= b_ij

    ns = np.array(bus_index.non_slack, dtype=int)
    if ns.size == 0:
        return np.zeros((0, 0))
    return b_full[np.ix_(ns, ns)]


def build_b_double_prime(ybus: np.ndarray, bus_index: BusIndex) -> np.ndarray:
    """Build the B'' matrix for the magnitude (reactive power) sub-problem.

    Unlike B', this is taken directly as -Im(Y_bus) restricted to the PQ
    buses, retaining line charging, bus shunts and tap ratios -- all of
    which genuinely affect the reactive power / voltage magnitude
    relationship.

    Returns:
        A real matrix of shape (n_pq, n_pq).
    """
    pq = np.array(bus_index.pq, dtype=int)
    if pq.size == 0:
        return np.zeros((0, 0))
    return -ybus.imag[np.ix_(pq, pq)]


def solve_fast_decoupled(
    network: PowerSystemNetwork,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
    flat_start: bool = True,
    enforce_reactive_limits: bool = True,
) -> LoadFlowResult:
    """Solve the power flow problem by the Fast Decoupled method.

    Args:
        network: The network to solve. Must have exactly one slack bus.
        tolerance: Convergence threshold on maximum absolute power
            mismatch, per unit.
        max_iterations: Iteration limit. Defaults higher than the
            Newton-Raphson solver because FDLF converges linearly and
            legitimately needs more iterations for the same tolerance.
        flat_start: Start from 1.0 pu / 0 rad at unknown buses.
        enforce_reactive_limits: Switch PV buses to PQ on Q-limit
            violation.

    Returns:
        A LoadFlowResult, with `.converged` indicating success.
    """
    if tolerance <= 0:
        raise LoadFlowError(f"Tolerance must be positive, got {tolerance}.")
    if max_iterations < 1:
        raise LoadFlowError(f"max_iterations must be at least 1, got {max_iterations}.")

    ybus, _ = build_ybus(network)
    bus_index = build_bus_index(network)
    p_sched, q_sched = scheduled_injections(network, bus_index)
    vm, va = initial_voltages(network, bus_index, flat_start=flat_start)

    b_prime = build_b_prime(network, bus_index)
    b_double_prime = build_b_double_prime(ybus, bus_index)

    # Factorise once, reuse every iteration -- this is the entire source
    # of the method's per-iteration speed advantage.
    lu_prime = _factorise(b_prime, "B'")
    lu_double_prime = _factorise(b_double_prime, "B''")

    mismatch_history: list[float] = []
    limit_messages: list[str] = []
    converged = False
    iteration = 0
    max_mismatch = float("inf")

    non_slack = bus_index.non_slack

    while iteration < max_iterations:
        p_calc, q_calc = calculate_injections(ybus, vm, va)

        dp = p_sched[non_slack] - p_calc[non_slack]
        dq = q_sched[bus_index.pq] - q_calc[bus_index.pq]

        mismatch_vector = np.concatenate([dp, dq]) if dq.size else dp
        max_mismatch = (
            float(np.max(np.abs(mismatch_vector))) if mismatch_vector.size else 0.0
        )
        mismatch_history.append(max_mismatch)

        if max_mismatch < tolerance:
            if enforce_reactive_limits:
                changed, messages = enforce_q_limits(network, bus_index, q_calc, vm)
                if changed:
                    limit_messages.extend(messages)
                    for message in messages:
                        logger.info(message)
                    # The PQ set changed, so B'' and the bus partition
                    # must both be rebuilt before continuing.
                    p_sched, q_sched = reschedule_after_limit_switch(
                        network, bus_index, q_sched, q_calc
                    )
                    b_double_prime = build_b_double_prime(ybus, bus_index)
                    lu_double_prime = _factorise(b_double_prime, "B''")
                    non_slack = bus_index.non_slack
                    b_prime = build_b_prime(network, bus_index)
                    lu_prime = _factorise(b_prime, "B'")
                    iteration += 1
                    continue
            converged = True
            break

        # --- P-theta half-iteration ---
        if lu_prime is not None and dp.size:
            d_theta = lu_solve(lu_prime, dp / vm[non_slack])
            for k, i in enumerate(non_slack):
                va[i] += d_theta[k]

        # Recalculate Q with the updated angles before the second half,
        # which is what makes the two halves successive rather than
        # simultaneous -- and is the standard FDLF ordering.
        _, q_calc = calculate_injections(ybus, vm, va)
        dq = q_sched[bus_index.pq] - q_calc[bus_index.pq]

        # --- Q-V half-iteration ---
        if lu_double_prime is not None and dq.size:
            d_vm = lu_solve(lu_double_prime, dq / vm[bus_index.pq])
            for k, i in enumerate(bus_index.pq):
                vm[i] += d_vm[k]

        iteration += 1

    if converged:
        message = (
            f"Converged in {iteration} iterations "
            f"(max mismatch {max_mismatch:.3e} pu)."
        )
        if limit_messages:
            message += " Reactive limits enforced: " + " ".join(limit_messages)
    else:
        message = (
            f"Fast Decoupled Load Flow did not converge within "
            f"{max_iterations} iterations. Final maximum mismatch was "
            f"{max_mismatch:.3e} pu against a tolerance of {tolerance:.1e} pu. "
            f"The Fast Decoupled method assumes X >> R; it converges poorly "
            f"on networks with high resistance-to-reactance ratios, such as "
            f"distribution feeders. Try Newton-Raphson instead, or increase "
            f"the iteration limit."
        )
        logger.warning(message)

    return assemble_result(
        network=network,
        bus_index=bus_index,
        ybus=ybus,
        vm=vm,
        va=va,
        method=SolverMethod.FAST_DECOUPLED,
        converged=converged,
        iterations=iteration,
        tolerance=tolerance,
        max_mismatch=max_mismatch,
        mismatch_history=mismatch_history,
        message=message,
    )


def _factorise(matrix: np.ndarray, name: str):
    """LU-factorise a constant FDLF matrix, or return None if empty.

    Raises:
        LoadFlowError: if the matrix is singular, with an explanation
            pointing at the usual cause (an islanded network).
    """
    if matrix.size == 0:
        return None
    condition = np.linalg.cond(matrix)
    if not np.isfinite(condition) or condition > 1e14:
        raise LoadFlowError(
            f"The Fast Decoupled {name} matrix is singular (condition "
            f"number {condition:.3e}). This usually means the network is "
            f"split into disconnected islands, or a bus has no path to the "
            f"slack bus."
        )
    try:
        return lu_factor(matrix)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise LoadFlowError(
            f"Failed to factorise the Fast Decoupled {name} matrix. Check "
            f"the network for isolated buses or invalid branch reactances."
        ) from exc
