"""
Load Flow Analysis -- shared infrastructure.

This module holds everything the Newton-Raphson and Fast Decoupled
solvers have in common: the bus ordering convention, power-injection
calculation, mismatch evaluation, branch flow computation, and the
result container. Both solvers import from here so the underlying
power-flow physics is written once and cannot drift between them.

THE LOAD FLOW PROBLEM
---------------------
At every bus, complex power injection is related to voltage by:

    S_i = V_i * conj(sum_k( Y_ik * V_k ))

Splitting into real and reactive parts, with V_i = |V_i| /_ theta_i and
Y_ik = G_ik + jB_ik, gives the standard polar-form power flow equations
(Saadat, Eq. 6.26-6.27):

    P_i = sum_k |V_i||V_k| ( G_ik cos(theta_ik) + B_ik sin(theta_ik) )
    Q_i = sum_k |V_i||V_k| ( G_ik sin(theta_ik) - B_ik cos(theta_ik) )

where theta_ik = theta_i - theta_k.

WHAT IS KNOWN AND UNKNOWN
--------------------------
  SLACK bus: |V| and theta known; P and Q unknown (solved last).
  PV bus   : P and |V| known; Q and theta unknown.
  PQ bus   : P and Q known; |V| and theta unknown.

So the unknowns are theta at every non-slack bus, and |V| at every PQ
bus. The solver drives the mismatch between scheduled and calculated
P (all non-slack buses) and Q (PQ buses only) to zero.

CONVENTIONS USED THROUGHOUT
----------------------------
- All quantities per-unit on the network's base MVA.
- Angles in radians internally; degrees only at the display boundary.
- Generation is positive injection, load is negative injection, so
  scheduled injection P_sched = P_gen - P_load.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from app.models.bus import BusType
from app.models.network import PowerSystemNetwork

logger = logging.getLogger(__name__)


class LoadFlowError(Exception):
    """Raised when load flow cannot be set up or solved."""


class SolverMethod(Enum):
    """Available load flow algorithms."""

    NEWTON_RAPHSON = "Newton-Raphson"
    FAST_DECOUPLED = "Fast Decoupled"


@dataclass
class BusIndex:
    """Bus ordering and type partitioning for the solver.

    The solver works with matrix indices, not bus numbers, and needs to
    know which buses are slack / PV / PQ to assemble the Jacobian and
    mismatch vectors. Computing this once and passing it around avoids
    recomputing the partition on every iteration.

    Attributes:
        bus_numbers: Bus numbers in matrix order (index i <-> bus_numbers[i]).
        index_map: bus_number -> matrix index.
        slack: Matrix index of the slack bus.
        pv: Matrix indices of PV buses, ascending.
        pq: Matrix indices of PQ buses, ascending.
        n: Total bus count.
    """

    bus_numbers: list[int]
    index_map: dict[int, int]
    slack: int
    pv: list[int]
    pq: list[int]

    @property
    def n(self) -> int:
        return len(self.bus_numbers)

    @property
    def non_slack(self) -> list[int]:
        """All bus indices except the slack, ascending.

        These are the buses with an unknown angle, so they define the
        rows of the P-mismatch vector.
        """
        return sorted(self.pv + self.pq)


@dataclass
class BranchFlow:
    """Power flow through one branch, in both directions.

    Both directions are stored because they differ: the difference
    between them is exactly the loss in that branch.
    """

    name: str
    from_bus: int
    to_bus: int
    p_from: float
    q_from: float
    p_to: float
    q_to: float

    @property
    def p_loss(self) -> float:
        """Real power loss in this branch, per unit."""
        return self.p_from + self.p_to

    @property
    def q_loss(self) -> float:
        """Reactive power loss in this branch, per unit."""
        return self.q_from + self.q_to


@dataclass
class LoadFlowResult:
    """Complete outcome of a load flow solution.

    Attributes:
        converged: Whether the solver met the tolerance within the
            iteration limit.
        method: Which algorithm produced this result.
        iterations: Number of iterations actually performed.
        tolerance: Convergence tolerance that was requested.
        max_mismatch: Largest absolute power mismatch at termination.
        mismatch_history: Max mismatch after each iteration -- used for
            the convergence plot (Phase 10) and for comparing the
            convergence behaviour of the two solvers.
        bus_numbers: Bus numbers in matrix order.
        vm: Final voltage magnitudes, per unit, in matrix order.
        va: Final voltage angles, RADIANS, in matrix order.
        p_injection / q_injection: Final calculated net injections, pu.
        p_gen / q_gen: Generation at each bus, pu (slack and PV Q
            back-calculated from the solution).
        p_load / q_load: Load at each bus, pu.
        branch_flows: Per-branch power flows and losses.
        message: Human-readable status, suitable for display.
    """

    converged: bool
    method: SolverMethod
    iterations: int
    tolerance: float
    max_mismatch: float
    mismatch_history: list[float]
    bus_numbers: list[int]
    vm: np.ndarray
    va: np.ndarray
    p_injection: np.ndarray
    q_injection: np.ndarray
    p_gen: np.ndarray
    q_gen: np.ndarray
    p_load: np.ndarray
    q_load: np.ndarray
    branch_flows: list[BranchFlow] = field(default_factory=list)
    message: str = ""

    @property
    def va_degrees(self) -> np.ndarray:
        """Voltage angles in degrees, for display and comparison with
        published IEEE results (which are always tabulated in degrees)."""
        return np.degrees(self.va)

    @property
    def total_p_loss(self) -> float:
        """Total real power loss across all branches, per unit."""
        return sum(b.p_loss for b in self.branch_flows)

    @property
    def total_q_loss(self) -> float:
        """Total reactive power loss (net) across all branches, per unit.

        Note this can be negative: line charging is a reactive power
        SOURCE, so a lightly loaded network can produce more reactive
        power from charging than its series reactance consumes.
        """
        return sum(b.q_loss for b in self.branch_flows)

    @property
    def min_voltage(self) -> tuple[int, float]:
        """(bus_number, magnitude) of the lowest-voltage bus."""
        i = int(np.argmin(self.vm))
        return self.bus_numbers[i], float(self.vm[i])

    @property
    def max_voltage(self) -> tuple[int, float]:
        """(bus_number, magnitude) of the highest-voltage bus."""
        i = int(np.argmax(self.vm))
        return self.bus_numbers[i], float(self.vm[i])

    def voltage_at(self, bus_number: int) -> tuple[float, float]:
        """Return (magnitude pu, angle degrees) at a given bus."""
        if bus_number not in self.bus_numbers:
            raise LoadFlowError(f"Bus {bus_number} is not in this result.")
        i = self.bus_numbers.index(bus_number)
        return float(self.vm[i]), float(np.degrees(self.va[i]))

    def summary(self) -> str:
        """Multi-line human-readable summary of the solution."""
        status = "CONVERGED" if self.converged else "DID NOT CONVERGE"
        min_bus, min_v = self.min_voltage
        max_bus, max_v = self.max_voltage
        return (
            f"{self.method.value}: {status} in {self.iterations} iterations\n"
            f"  Max mismatch   : {self.max_mismatch:.3e} pu "
            f"(tolerance {self.tolerance:.1e})\n"
            f"  Min voltage    : {min_v:.4f} pu at bus {min_bus}\n"
            f"  Max voltage    : {max_v:.4f} pu at bus {max_bus}\n"
            f"  Total P loss   : {self.total_p_loss:.5f} pu\n"
            f"  Total Q loss   : {self.total_q_loss:.5f} pu"
        )


def build_bus_index(network: PowerSystemNetwork) -> BusIndex:
    """Partition the network's buses by type and fix the matrix ordering.

    Raises:
        LoadFlowError: if there is not exactly one slack bus, since the
            problem is otherwise unsolvable (no angle reference, or an
            over-determined system).
    """
    sorted_buses = sorted(network.buses, key=lambda b: b.bus_number)
    if not sorted_buses:
        raise LoadFlowError("Cannot run load flow: the network has no buses.")

    bus_numbers = [b.bus_number for b in sorted_buses]
    index_map = {num: i for i, num in enumerate(bus_numbers)}

    slack_indices = [i for i, b in enumerate(sorted_buses) if b.bus_type is BusType.SLACK]
    if len(slack_indices) == 0:
        raise LoadFlowError(
            "No SLACK bus defined. Load flow requires exactly one slack bus "
            "to act as the voltage angle reference."
        )
    if len(slack_indices) > 1:
        raise LoadFlowError(
            f"{len(slack_indices)} SLACK buses defined "
            f"({[bus_numbers[i] for i in slack_indices]}). Load flow "
            f"requires exactly one."
        )

    pv = [i for i, b in enumerate(sorted_buses) if b.bus_type is BusType.PV]
    pq = [i for i, b in enumerate(sorted_buses) if b.bus_type is BusType.PQ]

    return BusIndex(
        bus_numbers=bus_numbers,
        index_map=index_map,
        slack=slack_indices[0],
        pv=pv,
        pq=pq,
    )


def scheduled_injections(
    network: PowerSystemNetwork, bus_index: BusIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Return scheduled (P, Q) net injection vectors, per unit.

    Net injection = generation - load, summed over every generator and
    load attached to each bus. Reading from the Generator/Load lists
    rather than the Bus fields keeps multiple machines per bus correct.
    """
    n = bus_index.n
    p_sched = np.zeros(n)
    q_sched = np.zeros(n)

    for gen in network.generators:
        if not gen.in_service:
            continue
        i = bus_index.index_map[gen.bus_number]
        p_sched[i] += gen.p_gen
        q_sched[i] += gen.q_gen

    for load in network.loads:
        if not load.in_service:
            continue
        i = bus_index.index_map[load.bus_number]
        p_sched[i] -= load.p_load
        q_sched[i] -= load.q_load

    return p_sched, q_sched


def initial_voltages(
    network: PowerSystemNetwork, bus_index: BusIndex, flat_start: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Build the initial voltage magnitude and angle vectors.

    A "flat start" sets every unknown magnitude to 1.0 pu and every
    unknown angle to 0 rad, while holding the specified magnitudes at
    slack and PV buses. This is the standard starting point and
    converges reliably for well-conditioned transmission networks.

    Args:
        flat_start: If False, use each bus's stored vm/va as the initial
            guess instead -- useful for re-solving a slightly modified
            network from a previous solution.
    """
    n = bus_index.n
    sorted_buses = sorted(network.buses, key=lambda b: b.bus_number)

    vm = np.ones(n)
    va = np.zeros(n)

    for i, bus in enumerate(sorted_buses):
        if bus.bus_type in (BusType.SLACK, BusType.PV):
            # Specified magnitude is held fixed regardless of start type.
            vm[i] = bus.vm
        elif not flat_start:
            vm[i] = bus.vm

        if not flat_start:
            va[i] = bus.va

    # Slack angle is the reference and is always exactly zero.
    va[bus_index.slack] = 0.0

    return vm, va


def calculate_injections(
    ybus: np.ndarray, vm: np.ndarray, va: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute P and Q injection at every bus from the current voltages.

    Implements the polar-form power flow equations directly:

        P_i = sum_k |V_i||V_k| ( G_ik cos(th_ik) + B_ik sin(th_ik) )
        Q_i = sum_k |V_i||V_k| ( G_ik sin(th_ik) - B_ik cos(th_ik) )

    Vectorised over all buses at once via NumPy outer products, which
    is both faster and closer to the matrix form in the textbook than
    a double Python loop.

    Returns:
        (p_calc, q_calc), both per unit.
    """
    g = ybus.real
    b = ybus.imag

    # theta_ik = theta_i - theta_k, as an n x n matrix.
    theta_ik = va[:, None] - va[None, :]
    cos_t = np.cos(theta_ik)
    sin_t = np.sin(theta_ik)

    # |V_i| * |V_k| as an n x n matrix.
    v_product = vm[:, None] * vm[None, :]

    p_calc = np.sum(v_product * (g * cos_t + b * sin_t), axis=1)
    q_calc = np.sum(v_product * (g * sin_t - b * cos_t), axis=1)

    return p_calc, q_calc


def calculate_mismatches(
    p_sched: np.ndarray,
    q_sched: np.ndarray,
    p_calc: np.ndarray,
    q_calc: np.ndarray,
    bus_index: BusIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the P and Q mismatch vectors the solver must drive to zero.

    dP is evaluated at every non-slack bus (PV and PQ), dQ only at PQ
    buses -- at a PV bus the reactive power is an unknown output rather
    than a specified value, so there is no Q equation to satisfy there.

    Returns:
        (dp, dq) with dp of length len(non_slack) and dq of length len(pq).
    """
    non_slack = bus_index.non_slack
    dp = p_sched[non_slack] - p_calc[non_slack]
    dq = q_sched[bus_index.pq] - q_calc[bus_index.pq]
    return dp, dq


def calculate_branch_flows(
    network: PowerSystemNetwork,
    bus_index: BusIndex,
    vm: np.ndarray,
    va: np.ndarray,
) -> list[BranchFlow]:
    """Compute complex power flow through every in-service branch.

    For a line from bus i to bus j with series admittance y and total
    charging susceptance b, the current leaving bus i is:

        I_ij = (V_i - V_j) * y + V_i * (jb/2)

    and the power flow measured at the i end is S_ij = V_i * conj(I_ij).
    The same calculation from the j end gives S_ji; the sum S_ij + S_ji
    is the loss in that branch.

    Transformers use the off-nominal-tap form consistent with the Y-Bus
    module: the tap scales the from-side voltage by 1/a.
    """
    voltages = vm * np.exp(1j * va)
    flows: list[BranchFlow] = []

    for line in network.lines:
        if not line.in_service:
            continue
        i = bus_index.index_map[line.from_bus]
        j = bus_index.index_map[line.to_bus]
        v_i, v_j = voltages[i], voltages[j]

        y_series = line.y_series
        y_shunt_half = complex(0.0, line.b / 2.0)

        i_ij = (v_i - v_j) * y_series + v_i * y_shunt_half
        i_ji = (v_j - v_i) * y_series + v_j * y_shunt_half

        s_ij = v_i * np.conj(i_ij)
        s_ji = v_j * np.conj(i_ji)

        flows.append(
            BranchFlow(
                name=line.name,
                from_bus=line.from_bus,
                to_bus=line.to_bus,
                p_from=float(s_ij.real),
                q_from=float(s_ij.imag),
                p_to=float(s_ji.real),
                q_to=float(s_ji.imag),
            )
        )

    for xfmr in network.transformers:
        if not xfmr.in_service:
            continue
        i = bus_index.index_map[xfmr.from_bus]
        j = bus_index.index_map[xfmr.to_bus]
        v_i, v_j = voltages[i], voltages[j]

        y_series = xfmr.y_series
        a = xfmr.tap_ratio

        # Consistent with the Y-Bus pi-equivalent: tap on the from side.
        i_ij = (v_i / a - v_j) * y_series / a
        i_ji = (v_j - v_i / a) * y_series

        s_ij = v_i * np.conj(i_ij)
        s_ji = v_j * np.conj(i_ji)

        flows.append(
            BranchFlow(
                name=xfmr.name,
                from_bus=xfmr.from_bus,
                to_bus=xfmr.to_bus,
                p_from=float(s_ij.real),
                q_from=float(s_ij.imag),
                p_to=float(s_ji.real),
                q_to=float(s_ji.imag),
            )
        )

    return flows


def enforce_q_limits(
    network: PowerSystemNetwork,
    bus_index: BusIndex,
    q_calc: np.ndarray,
    vm: np.ndarray,
) -> tuple[bool, list[str]]:
    """Switch PV buses to PQ where their reactive limits are violated.

    A PV bus holds its voltage by varying reactive output. If the
    required Q exceeds the generator's capability, the machine cannot
    hold that voltage: Q is clamped at the limit and the bus is
    reclassified as PQ, with its voltage magnitude then free to move.

    This mutates `bus_index` in place and returns whether anything
    changed, so the solver can restart its iteration with the new
    partition.

    Returns:
        (changed, messages) -- messages describe each switch for the log
        and for display to the user.
    """
    messages: list[str] = []
    changed = False

    for i in list(bus_index.pv):
        bus_number = bus_index.bus_numbers[i]
        gens = [g for g in network.generators_at(bus_number) if g.in_service]
        if not gens:
            continue

        q_min_total = sum(g.q_min for g in gens)
        q_max_total = sum(g.q_max for g in gens)

        # q_calc is net injection; add back load to get generation.
        q_load_here = sum(
            l.q_load for l in network.loads_at(bus_number) if l.in_service
        )
        q_gen_required = q_calc[i] + q_load_here

        if q_gen_required > q_max_total:
            bus_index.pv.remove(i)
            bus_index.pq.append(i)
            bus_index.pq.sort()
            changed = True
            messages.append(
                f"Bus {bus_number}: required Q ({q_gen_required:.4f} pu) exceeds "
                f"Qmax ({q_max_total:.4f} pu). Switched PV -> PQ, Q held at Qmax."
            )
        elif q_gen_required < q_min_total:
            bus_index.pv.remove(i)
            bus_index.pq.append(i)
            bus_index.pq.sort()
            changed = True
            messages.append(
                f"Bus {bus_number}: required Q ({q_gen_required:.4f} pu) below "
                f"Qmin ({q_min_total:.4f} pu). Switched PV -> PQ, Q held at Qmin."
            )

    return changed, messages


def reschedule_after_limit_switch(
    network: PowerSystemNetwork,
    bus_index: BusIndex,
    q_sched: np.ndarray,
    q_calc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute scheduled injections after a PV->PQ switch.

    Shared by BOTH load flow solvers so a generator that has hit its
    reactive limit is treated identically by Newton-Raphson and Fast Decoupled.

    A bus that has just been switched holds its reactive generation at
    the violated limit, so its scheduled Q becomes (limit - load)
    rather than being a free variable.
    """
    p_sched, q_sched_new = scheduled_injections(network, bus_index)

    for i in bus_index.pq:
        bus_number = bus_index.bus_numbers[i]
        gens = [g for g in network.generators_at(bus_number) if g.in_service]
        if not gens:
            continue

        q_min_total = sum(g.q_min for g in gens)
        q_max_total = sum(g.q_max for g in gens)
        q_load_here = sum(
            l.q_load for l in network.loads_at(bus_number) if l.in_service
        )
        q_gen_required = q_calc[i] + q_load_here

        if q_gen_required > q_max_total:
            q_sched_new[i] = q_max_total - q_load_here
        elif q_gen_required < q_min_total:
            q_sched_new[i] = q_min_total - q_load_here

    return p_sched, q_sched_new


def assemble_result(
    network: PowerSystemNetwork,
    bus_index: BusIndex,
    ybus: np.ndarray,
    vm: np.ndarray,
    va: np.ndarray,
    method: SolverMethod,
    converged: bool,
    iterations: int,
    tolerance: float,
    max_mismatch: float,
    mismatch_history: list[float],
    message: str,
) -> LoadFlowResult:
    """Build the final LoadFlowResult from a converged (or failed) state.

    Back-calculates generation at the slack bus (and reactive generation
    at PV buses) from the solved voltages, since those were unknowns.
    """
    p_calc, q_calc = calculate_injections(ybus, vm, va)

    n = bus_index.n
    p_load = np.zeros(n)
    q_load = np.zeros(n)
    for load in network.loads:
        if not load.in_service:
            continue
        i = bus_index.index_map[load.bus_number]
        p_load[i] += load.p_load
        q_load[i] += load.q_load

    # Generation = net injection + load, which recovers the slack bus's
    # output and each PV bus's reactive output from the solution.
    p_gen = p_calc + p_load
    q_gen = q_calc + q_load

    branch_flows = calculate_branch_flows(network, bus_index, vm, va)

    return LoadFlowResult(
        converged=converged,
        method=method,
        iterations=iterations,
        tolerance=tolerance,
        max_mismatch=max_mismatch,
        mismatch_history=mismatch_history,
        bus_numbers=list(bus_index.bus_numbers),
        vm=vm.copy(),
        va=va.copy(),
        p_injection=p_calc,
        q_injection=q_calc,
        p_gen=p_gen,
        q_gen=q_gen,
        p_load=p_load,
        q_load=q_load,
        branch_flows=branch_flows,
        message=message,
    )
