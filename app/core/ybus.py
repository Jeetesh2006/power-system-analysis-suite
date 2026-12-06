"""
Y-Bus Generator Module.

Assembles the bus admittance matrix (Y-Bus) from network topology using
nodal analysis. Y-Bus is the mathematical backbone of both load flow
(Phase 3/4) and, via its inverse Z-Bus, fault analysis (Phase 5).

MATHEMATICAL FORMULATION
------------------------
For a network of n buses, Y-Bus is an n x n complex matrix defined by
the nodal current equation:

    I = Y_bus . V

where I is the vector of injected bus currents and V the vector of bus
voltages (both per-unit, complex).

Element rules (Saadat, "Power System Analysis", 3rd ed., Section 6.2):

  Off-diagonal (i != j):
      Y_ij = -y_ij
  where y_ij is the total series admittance of all branches directly
  connecting bus i and bus j. The negative sign arises from the nodal
  analysis derivation: current leaving bus i toward bus j depends on
  the voltage difference (V_i - V_j).

  Diagonal (i == i):
      Y_ii = sum of ALL admittances connected to bus i
           = sum_j(y_ij) + line charging at bus i + bus shunt at bus i
  This is the self-admittance, sometimes called the driving-point
  admittance.

BUS SHUNT ELEMENTS
------------------
A shunt capacitor or reactor connected from bus i to ground contributes
its admittance Y_sh = Gs + jBs directly to the diagonal Y_ii. Shunt
capacitors (Bs > 0) supply reactive power and raise local voltage;
shunt reactors (Bs < 0) absorb it. These are NOT optional refinements:
the IEEE 14-bus system's shunt capacitor at bus 9 changes voltages in
that region by roughly 0.02 pu, which is larger than typical validation
tolerances.

TRANSMISSION LINE (nominal-pi model)
------------------------------------
A line between buses i and j with series impedance z = r + jx and total
shunt charging susceptance b is modeled as:

    - Series admittance  y = 1/z         between bus i and bus j
    - Shunt admittance   jb/2            from bus i to ground
    - Shunt admittance   jb/2            from bus j to ground

The b/2 split is the standard nominal-pi representation: total line
charging is divided equally between the two ends. Line charging is
purely capacitive, so it contributes +jb/2 (positive susceptance).

TRANSFORMER WITH OFF-NOMINAL TAP RATIO
--------------------------------------
A transformer between buses i (tap side) and j with series admittance
y = 1/(r + jx) and off-nominal tap ratio a is modeled by the standard
pi-equivalent (Saadat, Section 6.5):

    Y_ii += y / a^2
    Y_jj += y
    Y_ij -= y / a
    Y_ji -= y / a

For a = 1.0 (nominal tap) this reduces exactly to the plain series
branch case, which is why a transformer with unity tap behaves
identically to a line with no charging.

ASSUMPTION: phase-shifting transformers are not handled in this
formulation -- a nonzero phase_shift_deg would require a complex tap
ratio (a = |a| * exp(j*theta)) and an asymmetric Y-Bus. All shipped
test cases use 0 degrees. A warning is logged if a nonzero shift is
encountered so the simplification is never silent.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.models.network import PowerSystemNetwork

logger = logging.getLogger(__name__)


class YBusError(Exception):
    """Raised when Y-Bus cannot be constructed from the given network."""


def build_ybus(network: PowerSystemNetwork) -> tuple[np.ndarray, dict[int, int]]:
    """Construct the bus admittance matrix for a network.

    Args:
        network: The power system network. Must have at least one bus.

    Returns:
        A tuple of (ybus, index_map) where:
          - ybus is an (n x n) complex NumPy array, per-unit
          - index_map maps bus_number -> matrix row/column index (0-based)

        The index map is returned because bus numbers are 1-indexed and
        may be non-contiguous in general, while matrix indices must be
        0-indexed and contiguous. Every downstream module (load flow,
        fault) needs this mapping to interpret results.

    Raises:
        YBusError: if the network has no buses, or a branch references
            a bus not present in the network.
    """
    if network.bus_count == 0:
        raise YBusError("Cannot build Y-Bus: the network has no buses.")

    # Sort buses by number so matrix ordering is deterministic and
    # matches the conventional presentation (bus 1 -> row 0, etc.).
    sorted_buses = sorted(network.buses, key=lambda b: b.bus_number)
    index_map: dict[int, int] = {
        bus.bus_number: idx for idx, bus in enumerate(sorted_buses)
    }
    n = len(sorted_buses)
    ybus = np.zeros((n, n), dtype=complex)

    # --- Bus shunt elements (capacitors / reactors to ground) ---
    # A shunt connected from bus i to ground adds its admittance
    # directly to the diagonal Y_ii, since it is one more path for
    # current to leave bus i. Shunt capacitors (positive Bs) are the
    # standard means of voltage support at load buses.
    for bus in sorted_buses:
        i = index_map[bus.bus_number]
        ybus[i, i] += bus.shunt_admittance

    # --- Transmission lines (nominal-pi model) ---
    for line in network.lines:
        if not line.in_service:
            continue
        try:
            i = index_map[line.from_bus]
            j = index_map[line.to_bus]
        except KeyError as exc:
            raise YBusError(
                f"Line '{line.name}' references bus {exc.args[0]}, which "
                f"does not exist in the network."
            ) from exc

        try:
            y_series = line.y_series
        except ZeroDivisionError as exc:
            raise YBusError(
                f"Line '{line.name}' has zero impedance (r=0, x=0), giving "
                f"infinite admittance. Check the line data."
            ) from exc

        # Series branch contributes to both diagonals and both off-diagonals.
        ybus[i, i] += y_series
        ybus[j, j] += y_series
        ybus[i, j] -= y_series
        ybus[j, i] -= y_series

        # Shunt line charging: half at each end, purely capacitive.
        y_shunt_half = complex(0.0, line.b / 2.0)
        ybus[i, i] += y_shunt_half
        ybus[j, j] += y_shunt_half

    # --- Transformers (off-nominal tap pi-equivalent) ---
    for xfmr in network.transformers:
        if not xfmr.in_service:
            continue
        try:
            i = index_map[xfmr.from_bus]
            j = index_map[xfmr.to_bus]
        except KeyError as exc:
            raise YBusError(
                f"Transformer '{xfmr.name}' references bus {exc.args[0]}, "
                f"which does not exist in the network."
            ) from exc

        if xfmr.phase_shift_deg != 0.0:
            logger.warning(
                "Transformer '%s' specifies a phase shift of %.2f degrees, "
                "which this Y-Bus formulation does not model. Treating it as "
                "a magnitude-only tap. Results for this branch are "
                "approximate.",
                xfmr.name,
                xfmr.phase_shift_deg,
            )

        y_series = xfmr.y_series
        a = xfmr.tap_ratio

        # Standard off-nominal tap pi-equivalent (Saadat Section 6.5).
        # Tap is applied on the from_bus side.
        ybus[i, i] += y_series / (a ** 2)
        ybus[j, j] += y_series
        ybus[i, j] -= y_series / a
        ybus[j, i] -= y_series / a

    return ybus, index_map


def ybus_to_table(
    ybus: np.ndarray, index_map: dict[int, int]
) -> list[dict[str, object]]:
    """Flatten Y-Bus into row records for display in a GUI table.

    Only non-zero entries are returned, since Y-Bus is typically sparse
    (a bus connects to only a few neighbours) and listing every zero
    would swamp the display for larger systems.

    Each record contains the bus-number pair plus the four
    representations the proposal asks the GUI to expose: real part,
    imaginary part, magnitude, and angle.
    """
    reverse_map = {idx: bus_num for bus_num, idx in index_map.items()}
    records: list[dict[str, object]] = []

    n = ybus.shape[0]
    for i in range(n):
        for j in range(n):
            value = ybus[i, j]
            if value == 0:
                continue
            records.append(
                {
                    "from_bus": reverse_map[i],
                    "to_bus": reverse_map[j],
                    "real": float(value.real),
                    "imag": float(value.imag),
                    "magnitude": float(abs(value)),
                    "angle_deg": float(np.degrees(np.angle(value))),
                }
            )
    return records


def check_ybus_symmetry(ybus: np.ndarray, tolerance: float = 1e-9) -> bool:
    """Verify Y-Bus is symmetric (Y_ij == Y_ji).

    For networks containing only lines and non-phase-shifting
    transformers, Y-Bus must be symmetric. Asymmetry indicates either a
    phase-shifting transformer (not modeled here) or a construction bug,
    so this is a useful self-check for validation and unit tests.
    """
    return bool(np.allclose(ybus, ybus.T, atol=tolerance))


def get_connected_buses(
    network: PowerSystemNetwork, start_bus: Optional[int] = None
) -> set[int]:
    """Return the set of bus numbers reachable from start_bus.

    Used to detect islanded sections of a network. A network whose
    reachable set is smaller than its bus count is split into islands,
    which makes Y-Bus singular and load flow unsolvable -- worth
    catching before the solver fails with an opaque linear-algebra error.

    Args:
        network: The network to traverse.
        start_bus: Bus to start from. Defaults to the slack bus if one
            exists, otherwise the lowest-numbered bus.
    """
    if network.bus_count == 0:
        return set()

    if start_bus is None:
        slack = network.slack_bus()
        start_bus = (
            slack.bus_number
            if slack is not None
            else min(b.bus_number for b in network.buses)
        )

    # Build an adjacency map from in-service branches.
    adjacency: dict[int, set[int]] = {b.bus_number: set() for b in network.buses}
    for line in network.lines:
        if line.in_service:
            adjacency[line.from_bus].add(line.to_bus)
            adjacency[line.to_bus].add(line.from_bus)
    for xfmr in network.transformers:
        if xfmr.in_service:
            adjacency[xfmr.from_bus].add(xfmr.to_bus)
            adjacency[xfmr.to_bus].add(xfmr.from_bus)

    # Breadth-first traversal.
    visited: set[int] = set()
    queue: list[int] = [start_bus]
    while queue:
        current = queue.pop()
        if current in visited:
            continue
        visited.add(current)
        queue.extend(adjacency.get(current, set()) - visited)

    return visited


def is_connected(network: PowerSystemNetwork) -> bool:
    """True if every bus is reachable from the slack bus (no islands)."""
    return len(get_connected_buses(network)) == network.bus_count
