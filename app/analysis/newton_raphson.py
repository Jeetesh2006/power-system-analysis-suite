"""
Newton-Raphson Load Flow Solver.

Implements the polar-coordinate Newton-Raphson power flow formulation
of Tinney and Hart [1], the reference algorithm of the field and the
method the DA1 proposal identifies as its primary load flow solver.

THE METHOD
----------
Newton-Raphson solves the nonlinear system f(x) = 0 by repeatedly
linearising about the current estimate:

    J . dx = -f(x)         then       x_new = x + dx

In the power flow context, f(x) is the vector of power mismatches
(scheduled minus calculated injection) and x is the vector of unknown
voltage angles and magnitudes:

    [ dP ]   [ J1  J2 ] [ d(theta)  ]
    [    ] = [        ] [           ]
    [ dQ ]   [ J3  J4 ] [ d|V|/|V|  ]

The magnitude correction is normalised as d|V|/|V| purely for numerical
conditioning -- it makes the J2 and J4 entries dimensionally consistent
with J1 and J3, which improves the matrix's condition number. The
correction applied to |V| is therefore |V| * (d|V|/|V|).

JACOBIAN SUBMATRICES (Saadat, Section 6.3)
-------------------------------------------
With theta_ik = theta_i - theta_k and Y_ik = G_ik + jB_ik:

  J1 = dP/d(theta):
      off-diag (i!=k): |V_i||V_k| ( G_ik sin(th_ik) - B_ik cos(th_ik) )
      diagonal:        -Q_i - B_ii |V_i|^2

  J2 = dP/d|V| * |V|:
      off-diag: |V_i||V_k| ( G_ik cos(th_ik) + B_ik sin(th_ik) )
      diagonal:  P_i + G_ii |V_i|^2

  J3 = dQ/d(theta):
      off-diag: -|V_i||V_k| ( G_ik cos(th_ik) + B_ik sin(th_ik) )
      diagonal:  P_i - G_ii |V_i|^2

  J4 = dQ/d|V| * |V|:
      off-diag: |V_i||V_k| ( G_ik sin(th_ik) - B_ik cos(th_ik) )
      diagonal:  Q_i - B_ii |V_i|^2

Note the diagonal expressions reuse the already-computed P_i and Q_i
injections, which is both faster and less error-prone than expanding
the full summation again.

ROW/COLUMN STRUCTURE
--------------------
  J1: rows = non-slack buses,  cols = non-slack buses
  J2: rows = non-slack buses,  cols = PQ buses
  J3: rows = PQ buses,         cols = non-slack buses
  J4: rows = PQ buses,         cols = PQ buses

PV buses contribute an angle unknown but not a magnitude unknown, which
is exactly why the column sets differ between J1 and J2.

CONVERGENCE
-----------
Newton-Raphson converges quadratically near the solution: the number of
correct digits roughly doubles each iteration. In practice a
well-conditioned transmission network converges to 1e-6 pu in 3-5
iterations regardless of size -- which is the property that makes it
preferable to Gauss-Seidel, whose iteration count grows with the
network.

[1] W. F. Tinney and C. E. Hart, "Power flow solution by Newton's
    method," IEEE Trans. PAS-86, no. 11, pp. 1449-1460, 1967.
"""

from __future__ import annotations

import logging

import numpy as np

from app.analysis.load_flow import (
    BusIndex,
    LoadFlowError,
    LoadFlowResult,
    SolverMethod,
    assemble_result,
    build_bus_index,
    calculate_injections,
    calculate_mismatches,
    enforce_q_limits,
    initial_voltages,
    reschedule_after_limit_switch,
    scheduled_injections,
)
from app.core.ybus import build_ybus
from app.models.network import PowerSystemNetwork

logger = logging.getLogger(__name__)

# Above this the Jacobian is effectively singular and the correction
# step would be dominated by round-off rather than real information.
JACOBIAN_CONDITION_LIMIT = 1e14


def build_jacobian(
    ybus: np.ndarray,
    vm: np.ndarray,
    va: np.ndarray,
    p_calc: np.ndarray,
    q_calc: np.ndarray,
    bus_index: BusIndex,
) -> np.ndarray:
    """Assemble the full Jacobian matrix for the current operating point.

    Args:
        ybus: Bus admittance matrix.
        vm, va: Current voltage magnitudes (pu) and angles (rad).
        p_calc, q_calc: Current calculated injections, reused in the
            diagonal expressions.
        bus_index: Bus type partition.

    Returns:
        The Jacobian as a single dense array of shape
        (n_nonslack + n_pq, n_nonslack + n_pq).
    """
    g = ybus.real
    b = ybus.imag

    non_slack = bus_index.non_slack
    pq = bus_index.pq
    n_ns = len(non_slack)
    n_pq = len(pq)

    theta_ik = va[:, None] - va[None, :]
    cos_t = np.cos(theta_ik)
    sin_t = np.sin(theta_ik)
    v_product = vm[:, None] * vm[None, :]

    # Full n x n forms of each submatrix, sliced to the right rows and
    # columns afterwards. Building them at full size keeps the index
    # bookkeeping simple and readable at these network sizes.
    j1_full = v_product * (g * sin_t - b * cos_t)
    j2_full = v_product * (g * cos_t + b * sin_t)
    j3_full = -j2_full.copy()
    j4_full = j1_full.copy()

    n = len(vm)
    for i in range(n):
        j1_full[i, i] = -q_calc[i] - b[i, i] * vm[i] ** 2
        j2_full[i, i] = p_calc[i] + g[i, i] * vm[i] ** 2
        j3_full[i, i] = p_calc[i] - g[i, i] * vm[i] ** 2
        j4_full[i, i] = q_calc[i] - b[i, i] * vm[i] ** 2

    ns_idx = np.array(non_slack, dtype=int)
    pq_idx = np.array(pq, dtype=int)

    j1 = j1_full[np.ix_(ns_idx, ns_idx)] if n_ns else np.zeros((0, 0))
    j2 = j2_full[np.ix_(ns_idx, pq_idx)] if (n_ns and n_pq) else np.zeros((n_ns, n_pq))
    j3 = j3_full[np.ix_(pq_idx, ns_idx)] if (n_pq and n_ns) else np.zeros((n_pq, n_ns))
    j4 = j4_full[np.ix_(pq_idx, pq_idx)] if n_pq else np.zeros((0, 0))

    top = np.hstack([j1, j2]) if n_pq else j1
    if n_pq:
        bottom = np.hstack([j3, j4])
        return np.vstack([top, bottom])
    return top


def solve_newton_raphson(
    network: PowerSystemNetwork,
    tolerance: float = 1e-6,
    max_iterations: int = 20,
    flat_start: bool = True,
    enforce_reactive_limits: bool = True,
) -> LoadFlowResult:
    """Solve the power flow problem by the Newton-Raphson method.

    Args:
        network: The network to solve. Must have exactly one slack bus.
        tolerance: Convergence threshold on the maximum absolute power
            mismatch, per unit. 1e-6 pu on a 100 MVA base is 0.0001 MW,
            far tighter than any measurement uncertainty, so it is a
            safe default.
        max_iterations: Iteration limit before declaring failure.
        flat_start: Start from 1.0 pu / 0 rad at unknown buses.
        enforce_reactive_limits: Switch PV buses to PQ when generator
            reactive limits are exceeded.

    Returns:
        A LoadFlowResult. Check `.converged` -- a non-converged result
        is still returned (rather than raising) so the GUI can show the
        partial solution and the mismatch history for diagnosis.

    Raises:
        LoadFlowError: only for problems that make the solve impossible
            to even attempt (no slack bus, singular Jacobian).
    """
    if tolerance <= 0:
        raise LoadFlowError(f"Tolerance must be positive, got {tolerance}.")
    if max_iterations < 1:
        raise LoadFlowError(
            f"max_iterations must be at least 1, got {max_iterations}."
        )

    ybus, _ = build_ybus(network)
    bus_index = build_bus_index(network)
    p_sched, q_sched = scheduled_injections(network, bus_index)
    vm, va = initial_voltages(network, bus_index, flat_start=flat_start)

    mismatch_history: list[float] = []
    limit_messages: list[str] = []
    converged = False
    iteration = 0
    max_mismatch = float("inf")

    while iteration < max_iterations:
        p_calc, q_calc = calculate_injections(ybus, vm, va)
        dp, dq = calculate_mismatches(p_sched, q_sched, p_calc, q_calc, bus_index)

        mismatch_vector = np.concatenate([dp, dq]) if dq.size else dp
        max_mismatch = float(np.max(np.abs(mismatch_vector))) if mismatch_vector.size else 0.0
        mismatch_history.append(max_mismatch)

        if max_mismatch < tolerance:
            # Before declaring success, check reactive limits. If a bus
            # must be reclassified, the solution is not yet valid and
            # iteration continues with the new partition.
            if enforce_reactive_limits:
                changed, messages = enforce_q_limits(network, bus_index, q_calc, vm)
                if changed:
                    limit_messages.extend(messages)
                    for message in messages:
                        logger.info(message)
                    # Re-derive scheduled Q: a switched bus now holds Q
                    # at its violated limit rather than its voltage.
                    p_sched, q_sched = reschedule_after_limit_switch(
                        network, bus_index, q_sched, q_calc
                    )
                    iteration += 1
                    continue
            converged = True
            break

        jacobian = build_jacobian(ybus, vm, va, p_calc, q_calc, bus_index)

        if jacobian.size == 0:
            raise LoadFlowError(
                "The Jacobian is empty: the network has no unknowns to "
                "solve for. A single-bus network needs no load flow."
            )

        condition = np.linalg.cond(jacobian)
        if not np.isfinite(condition) or condition > JACOBIAN_CONDITION_LIMIT:
            raise LoadFlowError(
                f"The Jacobian became singular at iteration {iteration + 1} "
                f"(condition number {condition:.3e}). This usually means the "
                f"network is islanded, a bus is isolated, or branch "
                f"impedance data is invalid."
            )

        try:
            correction = np.linalg.solve(jacobian, mismatch_vector)
        except np.linalg.LinAlgError as exc:
            raise LoadFlowError(
                f"Failed to solve the Jacobian system at iteration "
                f"{iteration + 1}. Check the network data for isolated "
                f"buses or invalid impedances."
            ) from exc

        # Apply corrections. Angle corrections come first in the vector,
        # then the normalised magnitude corrections.
        non_slack = bus_index.non_slack
        n_ns = len(non_slack)
        d_theta = correction[:n_ns]
        d_vm_normalised = correction[n_ns:]

        for k, i in enumerate(non_slack):
            va[i] += d_theta[k]
        for k, i in enumerate(bus_index.pq):
            vm[i] += d_vm_normalised[k] * vm[i]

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
            f"Newton-Raphson did not converge within {max_iterations} "
            f"iterations. Final maximum mismatch was {max_mismatch:.3e} pu "
            f"against a tolerance of {tolerance:.1e} pu. Try increasing the "
            f"maximum iteration count, or check the network data for "
            f"unrealistic impedances or an excessively loaded system."
        )
        logger.warning(message)

    return assemble_result(
        network=network,
        bus_index=bus_index,
        ybus=ybus,
        vm=vm,
        va=va,
        method=SolverMethod.NEWTON_RAPHSON,
        converged=converged,
        iterations=iteration,
        tolerance=tolerance,
        max_mismatch=max_mismatch,
        mismatch_history=mismatch_history,
        message=message,
    )
