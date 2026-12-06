"""
Radial Distribution System Analysis.

Implements voltage-drop and loss calculation for radial distribution
feeders using the ladder / backward-forward sweep technique, following
the formulation of Kersting, "Distribution System Modeling and
Analysis" [14] -- the reference the DA1 proposal cites directly for
this module (Section 7.2, Distribution System Analysis Module).

WHY A SEPARATE METHOD FROM TRANSMISSION LOAD FLOW
------------------------------------------------------
Newton-Raphson and Fast Decoupled (Phases 3/4) both assume the network
is meshed enough, and X >> R enough, for their respective formulations
to converge well. Distribution feeders violate both assumptions:

  - RADIAL topology: a tree, not a mesh -- power flows in one direction
    from the substation outward, with no alternate paths. A general
    Y-Bus/Jacobian approach works but is needless machinery for a
    structure this simple.
  - HIGH R/X ratio: distribution conductors are often as resistive as
    they are reactive (unlike transmission lines, where X >> R by
    design). This is exactly the condition under which Fast Decoupled's
    approximations break down (see fast_decoupled.py docstring).

The ladder method exploits the radial structure directly instead of
fighting it, and has no difficulty with high R/X ratios since it never
assumes X >> R anywhere in its derivation.

THE BACKWARD-FORWARD SWEEP ALGORITHM
------------------------------------------
Given a radial feeder rooted at the substation (source) bus, with a
known source voltage V_0:

  1. INITIALIZE every bus voltage to the source voltage (flat start).

  2. BACKWARD SWEEP (leaves toward the root): for each bus j, compute
     its constant-power load current using the CURRENT voltage estimate:

         I_load(j) = conj(S_load(j) / V_j)

     Then, processing buses in order from the farthest leaves inward,
     accumulate the branch current flowing INTO j from its parent as
     the sum of j's own load current plus every branch current flowing
     out of j to its children:

         I_(parent->j) = I_load(j) + sum( I_(j->child) for child of j )

  3. FORWARD SWEEP (root toward the leaves): starting from the known
     source voltage, update each bus's voltage using the branch current
     just computed and the branch impedance:

         V_j = V_parent(j) - I_(parent->j) * Z_(parent->j)

  4. CONVERGENCE CHECK: compare the new voltage estimates to the
     previous iteration's. If the maximum change is below tolerance,
     stop; otherwise repeat from step 2 with the updated voltages.

This converges reliably for radial feeders precisely because there is
only ever one path between the source and any bus -- there is no
possibility of the oscillation or divergence that a poorly-conditioned
Jacobian can produce in a meshed network.

LOSSES
------
Once the sweep converges, branch losses follow directly from the
converged branch current and impedance:

    P_loss = |I_branch|^2 * R_branch
    Q_loss = |I_branch|^2 * X_branch

ASSUMPTIONS (documented, never silent)
-------------------------------------------
- BALANCED, single-phase-equivalent representation. Kersting's full
  method extends to unbalanced three-phase feeders with a 3x3 phase
  impedance matrix per branch; this project implements the balanced
  single-phase-equivalent case only (the proposal's Section 12 frames
  full unbalanced representation as included "if feasible within
  project scope" -- it is treated here as a documented future
  extension rather than implemented, given the added complexity of
  phase-coupled impedance matrices).
- Constant-power (PQ) loads only, updated each iteration from the
  current voltage estimate. Constant-impedance or constant-current
  load models are not implemented.
- The feeder must be strictly RADIAL: exactly one source bus, and every
  other bus reachable by exactly one path from it (a tree). A meshed
  or looped "distribution" network should use the transmission load
  flow solvers instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.models.network import PowerSystemNetwork


class DistributionAnalysisError(Exception):
    """Raised when a radial distribution sweep cannot be set up or run."""


@dataclass
class FeederTopology:
    """The tree structure of a radial feeder, derived from the network.

    Attributes:
        source_bus: The root/substation bus number.
        parent_of: bus_number -> the branch's "from" bus number (its
            parent toward the source). The source bus has no entry.
        children_of: bus_number -> list of child bus numbers.
        branch_impedance: (parent, child) -> complex series impedance,
            per unit, of the branch connecting them.
        processing_order: Bus numbers ordered from farthest leaf to the
            source -- the order the backward sweep must process buses
            in, so that every child's current is accumulated before
            its parent's.
    """

    source_bus: int
    parent_of: dict[int, int] = field(default_factory=dict)
    children_of: dict[int, list[int]] = field(default_factory=dict)
    branch_impedance: dict[tuple[int, int], complex] = field(default_factory=dict)
    processing_order: list[int] = field(default_factory=list)


def build_feeder_topology(
    network: PowerSystemNetwork, source_bus: int | None = None
) -> FeederTopology:
    """Derive the radial tree structure from a network's lines.

    Args:
        network: The distribution network. Only `lines` are considered
            -- transformers are not part of the ladder sweep model in
            this implementation.
        source_bus: The substation/root bus. Defaults to the network's
            slack bus if one is designated, otherwise the lowest-
            numbered bus.

    Returns:
        A FeederTopology describing the tree.

    Raises:
        DistributionAnalysisError: if the network is not strictly
            radial (contains a loop, has an isolated bus, or has more
            than one branch reaching some bus).
    """
    if network.bus_count == 0:
        raise DistributionAnalysisError("Cannot analyse an empty network.")

    if source_bus is None:
        slack = network.slack_bus()
        source_bus = (
            slack.bus_number
            if slack is not None
            else min(b.bus_number for b in network.buses)
        )
    elif network.get_bus(source_bus) is None:
        raise DistributionAnalysisError(
            f"Source bus {source_bus} does not exist in the network."
        )

    # Build an undirected adjacency map from lines only.
    adjacency: dict[int, list[tuple[int, complex, str]]] = {
        b.bus_number: [] for b in network.buses
    }
    for line in network.lines:
        if not line.in_service:
            continue
        z = line.z
        adjacency[line.from_bus].append((line.to_bus, z, line.name))
        adjacency[line.to_bus].append((line.from_bus, z, line.name))

    parent_of: dict[int, int] = {}
    children_of: dict[int, list[int]] = {b.bus_number: [] for b in network.buses}
    branch_impedance: dict[tuple[int, int], complex] = {}
    visited: set[int] = {source_bus}

    # Breadth-first traversal from the source, which naturally detects
    # both loops (a bus reached twice) and disconnection (a bus never
    # reached) without needing a separate check.
    queue: list[int] = [source_bus]
    bfs_order: list[int] = []
    while queue:
        current = queue.pop(0)
        bfs_order.append(current)
        for neighbour, z, name in adjacency[current]:
            if neighbour == parent_of.get(current):
                continue  # don't walk back along the branch we arrived on
            if neighbour in visited:
                raise DistributionAnalysisError(
                    f"Network is not radial: bus {neighbour} is reachable "
                    f"by more than one path (a loop was detected involving "
                    f"branch '{name}'). Radial distribution analysis "
                    f"requires a tree topology with no loops -- use the "
                    f"transmission load flow solvers for meshed networks."
                )
            visited.add(neighbour)
            parent_of[neighbour] = current
            children_of[current].append(neighbour)
            branch_impedance[(current, neighbour)] = z
            queue.append(neighbour)

    unreached = set(adjacency.keys()) - visited
    if unreached:
        raise DistributionAnalysisError(
            f"Bus(es) {sorted(unreached)} are not reachable from source bus "
            f"{source_bus}. A radial feeder must be a single connected tree."
        )

    # Processing order for the backward sweep: reverse of BFS order, so
    # every leaf is processed (and its current accumulated into its
    # parent) before that parent is itself processed.
    processing_order = list(reversed(bfs_order))
    processing_order.remove(source_bus)

    return FeederTopology(
        source_bus=source_bus,
        parent_of=parent_of,
        children_of=children_of,
        branch_impedance=branch_impedance,
        processing_order=processing_order,
    )


@dataclass
class BranchResult:
    """Current, voltage drop, and losses for one feeder branch."""

    from_bus: int
    to_bus: int
    current: complex
    impedance: complex

    @property
    def current_magnitude(self) -> float:
        return abs(self.current)

    @property
    def voltage_drop(self) -> complex:
        """I * Z, the phasor voltage drop across this branch, per unit."""
        return self.current * self.impedance

    @property
    def p_loss(self) -> float:
        """Real power loss: |I|^2 * R, per unit."""
        return (abs(self.current) ** 2) * self.impedance.real

    @property
    def q_loss(self) -> float:
        """Reactive power loss: |I|^2 * X, per unit."""
        return (abs(self.current) ** 2) * self.impedance.imag


@dataclass
class DistributionResult:
    """Complete outcome of a radial distribution sweep.

    Attributes:
        converged: Whether the sweep met tolerance within the iteration
            limit.
        iterations: Number of sweeps actually performed.
        source_bus: The substation/root bus number.
        source_voltage: The (fixed) source voltage, per unit.
        bus_voltages: bus_number -> complex voltage, per unit.
        branches: Per-branch current, voltage drop, and losses.
        mismatch_history: Maximum voltage change per iteration -- for
            the convergence plot (Phase 10).
    """

    converged: bool
    iterations: int
    source_bus: int
    source_voltage: complex
    bus_voltages: dict[int, complex]
    branches: list[BranchResult] = field(default_factory=list)
    mismatch_history: list[float] = field(default_factory=list)

    @property
    def total_p_loss(self) -> float:
        return sum(b.p_loss for b in self.branches)

    @property
    def total_q_loss(self) -> float:
        return sum(b.q_loss for b in self.branches)

    def voltage_magnitude_at(self, bus_number: int) -> float:
        if bus_number not in self.bus_voltages:
            raise DistributionAnalysisError(f"Bus {bus_number} not in this result.")
        return abs(self.bus_voltages[bus_number])

    def voltage_drop_percent_at(self, bus_number: int) -> float:
        """Percent voltage drop from the source to this bus."""
        v_here = self.voltage_magnitude_at(bus_number)
        v_source = abs(self.source_voltage)
        return 100.0 * (v_source - v_here) / v_source

    def min_voltage(self) -> tuple[int, float]:
        """(bus_number, magnitude) of the lowest-voltage bus -- typically
        the electrically farthest bus on a radial feeder, and the one
        that determines whether the feeder meets voltage-regulation
        limits."""
        bus_number = min(self.bus_voltages, key=lambda b: abs(self.bus_voltages[b]))
        return bus_number, abs(self.bus_voltages[bus_number])

    def summary(self) -> str:
        status = "CONVERGED" if self.converged else "DID NOT CONVERGE"
        min_bus, min_v = self.min_voltage()
        return (
            f"Radial distribution sweep: {status} in {self.iterations} "
            f"iterations\n"
            f"  Source bus     : {self.source_bus} "
            f"({abs(self.source_voltage):.4f} pu)\n"
            f"  Min voltage    : {min_v:.4f} pu at bus {min_bus} "
            f"({self.voltage_drop_percent_at(min_bus):.2f}% drop)\n"
            f"  Total P loss   : {self.total_p_loss:.6f} pu\n"
            f"  Total Q loss   : {self.total_q_loss:.6f} pu"
        )


def solve_radial_distribution(
    network: PowerSystemNetwork,
    source_bus: int | None = None,
    source_voltage: complex | None = None,
    tolerance: float = 1e-6,
    max_iterations: int = 50,
) -> DistributionResult:
    """Solve a radial distribution feeder by the backward-forward sweep.

    Args:
        network: The radial feeder. Only lines and loads are used;
            generators and transformers are not part of this model.
        source_bus: Substation/root bus. Defaults to the slack bus.
        source_voltage: Fixed voltage at the source, per unit. Defaults
            to the source bus's stored `vm` at angle 0, or 1.0 pu if
            unset.
        tolerance: Convergence threshold on the maximum bus voltage
            change between iterations, per unit.
        max_iterations: Iteration limit before declaring failure.

    Returns:
        A DistributionResult. As with the transmission load flow
        solvers, a non-converged result is still returned (not raised)
        so the partial solution can be inspected.

    Raises:
        DistributionAnalysisError: if the network is not radial, or
            inputs are invalid.
    """
    if tolerance <= 0:
        raise DistributionAnalysisError(f"Tolerance must be positive, got {tolerance}.")
    if max_iterations < 1:
        raise DistributionAnalysisError(
            f"max_iterations must be at least 1, got {max_iterations}."
        )

    topology = build_feeder_topology(network, source_bus)

    source = network.get_bus(topology.source_bus)
    if source_voltage is None:
        source_voltage = complex(source.vm, 0.0) if source else complex(1.0, 0.0)

    # Aggregate load at each bus (a bus may have more than one Load).
    load_at: dict[int, complex] = {b.bus_number: complex(0.0) for b in network.buses}
    for load in network.loads:
        if load.in_service:
            load_at[load.bus_number] += complex(load.p_load, load.q_load)

    voltages: dict[int, complex] = {
        b.bus_number: source_voltage for b in network.buses
    }
    voltages[topology.source_bus] = source_voltage

    mismatch_history: list[float] = []
    converged = False
    iteration = 0
    branch_current: dict[tuple[int, int], complex] = {}

    while iteration < max_iterations:
        # --- Backward sweep: accumulate branch currents from leaves in ---
        accumulated: dict[int, complex] = {b: complex(0.0) for b in voltages}
        for bus_number in topology.processing_order:
            v = voltages[bus_number]
            if v == 0:
                raise DistributionAnalysisError(
                    f"Voltage at bus {bus_number} collapsed to zero during "
                    f"the sweep. Check for an excessively large load or an "
                    f"invalid (near-zero) branch impedance."
                )
            s_load = load_at.get(bus_number, complex(0.0))
            i_load = np.conj(s_load / v) if s_load != 0 else complex(0.0)

            i_into_bus = i_load + accumulated[bus_number]
            parent = topology.parent_of[bus_number]
            branch_current[(parent, bus_number)] = i_into_bus
            accumulated[parent] += i_into_bus

        # --- Forward sweep: update voltages from the source outward ---
        new_voltages: dict[int, complex] = {topology.source_bus: source_voltage}
        # BFS order (source outward) is the reverse of processing_order
        # plus the source bus itself.
        forward_order = list(reversed(topology.processing_order))
        for bus_number in forward_order:
            parent = topology.parent_of[bus_number]
            z = topology.branch_impedance[(parent, bus_number)]
            i_branch = branch_current[(parent, bus_number)]
            new_voltages[bus_number] = new_voltages[parent] - i_branch * z

        max_change = max(
            abs(new_voltages[b] - voltages[b]) for b in voltages
        )
        mismatch_history.append(max_change)
        voltages = new_voltages
        iteration += 1

        if max_change < tolerance:
            converged = True
            break

    branches = [
        BranchResult(
            from_bus=parent,
            to_bus=child,
            current=branch_current[(parent, child)],
            impedance=topology.branch_impedance[(parent, child)],
        )
        for (parent, child) in branch_current
    ]

    return DistributionResult(
        converged=converged,
        iterations=iteration,
        source_bus=topology.source_bus,
        source_voltage=source_voltage,
        bus_voltages=voltages,
        branches=branches,
        mismatch_history=mismatch_history,
    )
