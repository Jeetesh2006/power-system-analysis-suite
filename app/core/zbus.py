"""
Z-Bus Generator Module.

Derives the bus impedance matrix (Z-Bus) as the inverse of Y-Bus.

MATHEMATICAL FORMULATION
------------------------
Z-Bus is defined as the matrix inverse of the bus admittance matrix:

    Z_bus = Y_bus^(-1)

which follows directly from the nodal equation I = Y_bus . V, since
inverting gives V = Z_bus . I.

WHY Z-BUS MATTERS (for fault analysis, Phase 5)
-----------------------------------------------
Z-Bus has a direct physical interpretation that makes fault calculation
almost trivial. The diagonal element Z_kk is the Thevenin equivalent
impedance seen looking into the network from bus k. So for a
three-phase symmetrical fault at bus k with pre-fault voltage V_k(0)
and fault impedance Z_f, the fault current is simply:

    I_f = V_k(0) / (Z_kk + Z_f)

and the voltage at any other bus i during the fault is:

    V_i = V_i(0) - Z_ik * I_f

This is why Z-Bus is built even though load flow only needs Y-Bus:
computing fault currents directly from network topology would otherwise
require rebuilding and re-solving the network for every fault location.

WHY INVERSION RATHER THAN THE BUILDING ALGORITHM
------------------------------------------------
The classical Z-Bus building algorithm adds one branch at a time,
updating the matrix incrementally, and is more efficient for very large
sparse systems. For the network sizes in this project (up to 30 buses)
direct inversion via NumPy's LAPACK-backed routines is both faster to
implement and numerically reliable. The module is structured so a
building-algorithm implementation can be added later behind the same
`build_zbus` interface without changing any caller.

SINGULARITY
-----------
Y-Bus is singular (non-invertible) when the network has no path to
ground -- for example, a network of pure series branches with no shunt
elements and no grounded reference. In practice this shows up as an
islanded network or a missing shunt/ground reference. Rather than let
NumPy raise a bare LinAlgError, this module detects the condition and
raises a descriptive ZBusError explaining the likely cause.
"""

from __future__ import annotations

import logging

import numpy as np

from app.core.ybus import build_ybus
from app.models.network import PowerSystemNetwork

logger = logging.getLogger(__name__)

# Condition numbers above this suggest the inversion is numerically
# fragile -- results may be dominated by round-off error even though
# the inversion technically succeeds.
ILL_CONDITIONED_THRESHOLD = 1e12


class ZBusError(Exception):
    """Raised when Z-Bus cannot be computed from the given Y-Bus."""


def build_zbus_from_ybus(ybus: np.ndarray) -> np.ndarray:
    """Invert a Y-Bus matrix to obtain Z-Bus.

    Args:
        ybus: An (n x n) complex bus admittance matrix.

    Returns:
        The (n x n) complex bus impedance matrix, per-unit.

    Raises:
        ZBusError: if Y-Bus is singular or too ill-conditioned to invert
            meaningfully.
    """
    if ybus.ndim != 2 or ybus.shape[0] != ybus.shape[1]:
        raise ZBusError(
            f"Y-Bus must be a square matrix, got shape {ybus.shape}."
        )

    # Check conditioning before attempting inversion so we can give a
    # useful message instead of a raw LinAlgError or silent garbage.
    try:
        condition_number = np.linalg.cond(ybus)
    except np.linalg.LinAlgError as exc:
        raise ZBusError(
            "Y-Bus is singular and cannot be inverted. This usually means "
            "the network has no connection to ground (no shunt elements or "
            "line charging anywhere), or the network is split into "
            "disconnected islands."
        ) from exc

    if not np.isfinite(condition_number) or condition_number > ILL_CONDITIONED_THRESHOLD:
        raise ZBusError(
            f"Y-Bus is singular or severely ill-conditioned "
            f"(condition number = {condition_number:.3e}). Common causes: "
            f"the network is split into disconnected islands, or there is "
            f"no path to ground (no line charging or shunt admittance "
            f"anywhere in the network)."
        )

    try:
        zbus = np.linalg.inv(ybus)
    except np.linalg.LinAlgError as exc:
        raise ZBusError(
            "Y-Bus inversion failed. Check the network for disconnected "
            "buses or invalid branch impedance data."
        ) from exc

    return zbus


def build_zbus(network: PowerSystemNetwork) -> tuple[np.ndarray, dict[int, int]]:
    """Build Z-Bus directly from a network (convenience wrapper).

    Constructs Y-Bus first, then inverts it.

    Returns:
        (zbus, index_map) with the same index-map convention as
        `build_ybus`: bus_number -> 0-based matrix index.
    """
    ybus, index_map = build_ybus(network)
    zbus = build_zbus_from_ybus(ybus)
    return zbus, index_map


def thevenin_impedance(
    zbus: np.ndarray, index_map: dict[int, int], bus_number: int
) -> complex:
    """Return the Thevenin equivalent impedance looking into `bus_number`.

    This is simply the diagonal element Z_kk. Exposed as a named
    function because it is the single most important quantity the fault
    module (Phase 5) will request, and naming it makes that code read
    in engineering terms rather than raw matrix indexing.

    Raises:
        ZBusError: if the bus number is not present in the network.
    """
    if bus_number not in index_map:
        raise ZBusError(
            f"Bus {bus_number} is not present in the network; cannot "
            f"compute its Thevenin impedance."
        )
    k = index_map[bus_number]
    return complex(zbus[k, k])


def verify_zbus(
    ybus: np.ndarray, zbus: np.ndarray, tolerance: float = 1e-6
) -> tuple[bool, float]:
    """Check that Z_bus . Y_bus == identity, within tolerance.

    A direct numerical verification that the inversion is correct. Used
    by the unit tests and available to the GUI as a self-check before
    fault analysis runs on a Z-Bus that might be numerically suspect.

    Returns:
        (passed, max_error) where max_error is the largest absolute
        deviation from the identity matrix across all elements.
    """
    n = ybus.shape[0]
    product = zbus @ ybus
    identity = np.eye(n, dtype=complex)
    max_error = float(np.max(np.abs(product - identity)))
    return max_error < tolerance, max_error


def zbus_to_table(
    zbus: np.ndarray, index_map: dict[int, int]
) -> list[dict[str, object]]:
    """Flatten Z-Bus into row records for GUI display.

    Unlike Y-Bus, Z-Bus is generally FULL (nearly every element is
    non-zero), because the inverse of a sparse matrix is dense. Every
    element is therefore returned rather than filtering zeros.
    """
    reverse_map = {idx: bus_num for bus_num, idx in index_map.items()}
    records: list[dict[str, object]] = []

    n = zbus.shape[0]
    for i in range(n):
        for j in range(n):
            value = zbus[i, j]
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
