"""
Fault Analysis Module.

Implements the four fault types the DA1 proposal specifies (Section
10): three-phase symmetrical, single line-to-ground (SLG), line-to-line
(LL), and double line-to-ground (DLG). All use the Z-Bus method
combined with symmetrical components, following the approach
demonstrated by Junaidi et al. [10] on the IEEE 14-bus system.

THE Z-BUS FAULT METHOD -- WHY IT WORKS
-----------------------------------------
Z-Bus's diagonal element Z_kk is the Thevenin impedance looking into
the network from bus k (see zbus.py docstring). This means the network,
from the fault point's perspective, can always be replaced by a single
Thevenin equivalent: an ideal voltage source V_f(0) (the pre-fault
voltage at bus k) in series with impedance Z_kk. Once reduced to this
equivalent circuit, every fault type becomes a simple circuit problem.

THREE-PHASE SYMMETRICAL FAULT
--------------------------------
The fault is balanced, so only the positive-sequence network is
involved. With fault impedance Z_f (zero for a bolted/solid fault):

    I_f = V_f(0) / (Z1_kk + Z_f)

Voltage at any bus i during the fault:

    V_i = V_i(0) - Z1_ik * I_f

where Z1_ik is the (i,k) element of the POSITIVE SEQUENCE Z-Bus.

SINGLE LINE-TO-GROUND (SLG) FAULT
------------------------------------
Phase a faults to ground through impedance Z_f. The boundary
conditions (I_b = I_c = 0, V_a = Z_f * I_a) force the three sequence
networks into SERIES connection:

    I1 = I2 = I0 = V_f(0) / (Z1_kk + Z2_kk + Z0_kk + 3*Z_f)

    I_fault (phase a) = 3 * I1        (since Ia = I0 + I1 + I2 = 3*I1)

LINE-TO-LINE (LL) FAULT
---------------------------
Phases b and c short together through Z_f (no ground involvement, so
zero sequence plays no part). The boundary conditions force positive
and negative sequence into a PARALLEL opposition:

    I1 = V_f(0) / (Z1_kk + Z2_kk + Z_f)
    I2 = -I1
    I0 = 0

    I_fault (phase b, the larger of the two faulted phases) =
        -j * sqrt(3) * I1

DOUBLE LINE-TO-GROUND (DLG) FAULT
-------------------------------------
Phases b and c both fault to ground, together, through Z_f (with an
additional ground-return impedance Z_g, often taken as zero). This is
the most involved case: positive sequence in series with the PARALLEL
combination of (negative sequence + Z_f) and (zero sequence + Z_f +
3*Z_g). Defining Z2' = Z2_kk + Z_f and Z0' = Z0_kk + Z_f + 3*Z_g:

    I1 = V_f(0) / (Z1_kk + Z_f + (Z2' * Z0') / (Z2' + Z0'))

    I2 = -I1 * Z0' / (Z2' + Z0')      (current divider: I2 gets the
    I0 = -I1 * Z2' / (Z2' + Z0')       fraction weighted by the OTHER
                                        branch's impedance)

Phase currents are then recovered via sequence_to_phase. Note the
current-divider pairing: I2's numerator uses Z0' (not Z2'), and vice
versa for I0 -- a common transcription error, since it looks backwards
at first glance but follows directly from parallel current division.

ASSUMPTIONS (stated explicitly, never applied silently)
-----------------------------------------------------------
1. Pre-fault condition is the flat, balanced 1.0 pu positive-sequence
   voltage at every bus (the standard simplification for fault studies
   when a full pre-fault load flow solution is not being carried
   forward). If a load-flow-derived pre-fault voltage is available, it
   should be passed in via `prefault_voltage`.
2. Z1 = Z2 for all network elements (see sequence_components.py). This
   is accurate for static elements (lines, transformers) and a common
   simplification for generators.
3. Z0 must be supplied separately -- there is no way to derive a
   zero-sequence network automatically from the positive-sequence
   network, since zero-sequence behaviour depends on grounding
   configuration, which the positive-sequence model does not capture.
   Where Z0 data is not available, this module raises rather than
   guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from app.analysis.sequence_components import sequence_to_phase
from app.core.zbus import ZBusError
from app.core.zbus import build_zbus as _build_zbus
from app.core.zbus import thevenin_impedance as _thevenin_impedance
from app.models.network import PowerSystemNetwork


class FaultType(Enum):
    """The four fault types specified in the DA1 proposal."""

    THREE_PHASE = "Three-Phase Symmetrical"
    SINGLE_LINE_TO_GROUND = "Single Line-to-Ground"
    LINE_TO_LINE = "Line-to-Line"
    DOUBLE_LINE_TO_GROUND = "Double Line-to-Ground"


class FaultAnalysisError(Exception):
    """Raised when a fault calculation cannot be performed."""


@dataclass
class FaultResult:
    """Complete outcome of a fault calculation at one bus."""

    fault_type: FaultType
    faulted_bus: int
    fault_impedance: complex
    prefault_voltage: complex
    sequence_currents: tuple[complex, complex, complex]
    sequence_voltages: tuple[complex, complex, complex]
    phase_currents: tuple[complex, complex, complex]
    phase_voltages: tuple[complex, complex, complex]
    bus_voltages_during_fault: dict[int, tuple[complex, complex, complex]] = field(
        default_factory=dict
    )

    @property
    def fault_current_magnitude(self) -> float:
        return float(max(abs(i) for i in self.phase_currents))

    @property
    def fault_current_angle_deg(self) -> float:
        dominant = max(self.phase_currents, key=abs)
        return float(np.degrees(np.angle(dominant)))

    def summary(self) -> str:
        i0, i1, i2 = self.sequence_currents
        ia, ib, ic = self.phase_currents
        return (
            f"{self.fault_type.value} fault at bus {self.faulted_bus} "
            f"(Zf = {self.fault_impedance:.4f} pu)\n"
            f"  Pre-fault voltage : {abs(self.prefault_voltage):.4f} pu\n"
            f"  Sequence currents : I0={abs(i0):.4f}  I1={abs(i1):.4f}  "
            f"I2={abs(i2):.4f} pu\n"
            f"  Phase currents    : Ia={abs(ia):.4f}  Ib={abs(ib):.4f}  "
            f"Ic={abs(ic):.4f} pu\n"
            f"  Fault current     : {self.fault_current_magnitude:.4f} pu "
            f"/_ {self.fault_current_angle_deg:.2f} deg"
        )


def _get_zero_sequence_impedance(
    network: PowerSystemNetwork, bus_number: int
) -> complex:
    """Retrieve the zero-sequence Thevenin impedance at a bus.

    Since zero-sequence topology depends on grounding, which this
    project's positive-sequence-only Y-Bus cannot infer, an explicit
    value must be supplied for zero-sequence-involving faults; there is
    no automatic derivation, and none is invented here.
    """
    bus = network.get_bus(bus_number)
    if bus is None:
        raise FaultAnalysisError(f"Bus {bus_number} does not exist in the network.")

    z0 = getattr(bus, "z0_thevenin", None)
    if z0 is None:
        raise FaultAnalysisError(
            f"No zero-sequence impedance data is available for bus "
            f"{bus_number}. Single line-to-ground and double "
            f"line-to-ground faults require Z0 at the faulted bus, which "
            f"depends on system grounding and cannot be derived "
            f"automatically from the positive-sequence network. Supply "
            f"`z0_thevenin` on the Bus, or use a three-phase or "
            f"line-to-line fault, neither of which needs Z0."
        )
    return complex(z0)


def calculate_three_phase_fault(
    network: PowerSystemNetwork,
    faulted_bus: int,
    fault_impedance: complex = 0.0,
    prefault_voltage: complex | None = None,
) -> FaultResult:
    """Calculate a three-phase symmetrical fault.

    The simplest and most severe common fault type for equipment
    rating purposes: all three phases fault together, so the network
    stays balanced and only the positive-sequence network is involved.
    """
    if prefault_voltage is None:
        prefault_voltage = complex(1.0, 0.0)

    zbus, index_map = _safe_build_zbus(network)
    z1_kk = thevenin_impedance(zbus, index_map, faulted_bus)

    i1 = prefault_voltage / (z1_kk + fault_impedance)
    i0 = complex(0.0)
    i2 = complex(0.0)

    v1_fault = prefault_voltage - z1_kk * i1
    v0_fault = complex(0.0)
    v2_fault = complex(0.0)

    phase_currents = tuple(sequence_to_phase(np.array([i0, i1, i2])))
    phase_voltages = tuple(sequence_to_phase(np.array([v0_fault, v1_fault, v2_fault])))

    bus_voltages = _bus_voltages_during_fault(
        network, zbus, index_map, faulted_bus, prefault_voltage, i1, i2=0j, i0=0j
    )

    return FaultResult(
        fault_type=FaultType.THREE_PHASE,
        faulted_bus=faulted_bus,
        fault_impedance=complex(fault_impedance),
        prefault_voltage=prefault_voltage,
        sequence_currents=(i0, i1, i2),
        sequence_voltages=(v0_fault, v1_fault, v2_fault),
        phase_currents=phase_currents,
        phase_voltages=phase_voltages,
        bus_voltages_during_fault=bus_voltages,
    )


def calculate_single_line_to_ground_fault(
    network: PowerSystemNetwork,
    faulted_bus: int,
    fault_impedance: complex = 0.0,
    prefault_voltage: complex | None = None,
) -> FaultResult:
    """Calculate a single line-to-ground (SLG) fault on phase a.

    The most common fault type in practice. Requires zero-sequence
    impedance data at the faulted bus.
    """
    if prefault_voltage is None:
        prefault_voltage = complex(1.0, 0.0)

    zbus, index_map = _safe_build_zbus(network)
    z1_kk = thevenin_impedance(zbus, index_map, faulted_bus)
    z2_kk = z1_kk  # Z1 = Z2 assumption, documented in the module docstring
    z0_kk = _get_zero_sequence_impedance(network, faulted_bus)

    denominator = z1_kk + z2_kk + z0_kk + 3 * fault_impedance
    i1 = prefault_voltage / denominator
    i2 = i1
    i0 = i1

    v1_fault = prefault_voltage - z1_kk * i1
    v2_fault = -z2_kk * i2
    v0_fault = -z0_kk * i0

    phase_currents = tuple(sequence_to_phase(np.array([i0, i1, i2])))
    phase_voltages = tuple(sequence_to_phase(np.array([v0_fault, v1_fault, v2_fault])))

    bus_voltages = _bus_voltages_during_fault(
        network, zbus, index_map, faulted_bus, prefault_voltage, i1, i2, i0
    )

    return FaultResult(
        fault_type=FaultType.SINGLE_LINE_TO_GROUND,
        faulted_bus=faulted_bus,
        fault_impedance=complex(fault_impedance),
        prefault_voltage=prefault_voltage,
        sequence_currents=(i0, i1, i2),
        sequence_voltages=(v0_fault, v1_fault, v2_fault),
        phase_currents=phase_currents,
        phase_voltages=phase_voltages,
        bus_voltages_during_fault=bus_voltages,
    )


def calculate_line_to_line_fault(
    network: PowerSystemNetwork,
    faulted_bus: int,
    fault_impedance: complex = 0.0,
    prefault_voltage: complex | None = None,
) -> FaultResult:
    """Calculate a line-to-line (LL) fault between phases b and c.

    No ground involvement, so zero sequence is absent entirely (I0 = 0
    always) and no Z0 data is required.
    """
    if prefault_voltage is None:
        prefault_voltage = complex(1.0, 0.0)

    zbus, index_map = _safe_build_zbus(network)
    z1_kk = thevenin_impedance(zbus, index_map, faulted_bus)
    z2_kk = z1_kk

    i1 = prefault_voltage / (z1_kk + z2_kk + fault_impedance)
    i2 = -i1
    i0 = complex(0.0)

    v1_fault = prefault_voltage - z1_kk * i1
    v2_fault = -z2_kk * i2
    v0_fault = complex(0.0)

    phase_currents = tuple(sequence_to_phase(np.array([i0, i1, i2])))
    phase_voltages = tuple(sequence_to_phase(np.array([v0_fault, v1_fault, v2_fault])))

    bus_voltages = _bus_voltages_during_fault(
        network, zbus, index_map, faulted_bus, prefault_voltage, i1, i2, i0
    )

    return FaultResult(
        fault_type=FaultType.LINE_TO_LINE,
        faulted_bus=faulted_bus,
        fault_impedance=complex(fault_impedance),
        prefault_voltage=prefault_voltage,
        sequence_currents=(i0, i1, i2),
        sequence_voltages=(v0_fault, v1_fault, v2_fault),
        phase_currents=phase_currents,
        phase_voltages=phase_voltages,
        bus_voltages_during_fault=bus_voltages,
    )


def calculate_double_line_to_ground_fault(
    network: PowerSystemNetwork,
    faulted_bus: int,
    fault_impedance: complex = 0.0,
    ground_impedance: complex = 0.0,
    prefault_voltage: complex | None = None,
) -> FaultResult:
    """Calculate a double line-to-ground (DLG) fault on phases b and c.

    Both faulted phases short to ground through fault impedance Z_f and
    a shared ground-return impedance Z_g. Requires zero-sequence
    impedance data at the faulted bus.
    """
    if prefault_voltage is None:
        prefault_voltage = complex(1.0, 0.0)

    zbus, index_map = _safe_build_zbus(network)
    z1_kk = thevenin_impedance(zbus, index_map, faulted_bus)
    z2_kk = z1_kk
    z0_kk = _get_zero_sequence_impedance(network, faulted_bus)

    # Fault impedance appears in the negative-sequence branch; fault
    # impedance PLUS 3x ground impedance appears in the zero-sequence
    # branch (Saadat, Ch. 9): Z2' = Z2 + Zf,  Z0' = Z0 + Zf + 3*Zg.
    z2_prime = z2_kk + fault_impedance
    z0_prime = z0_kk + fault_impedance + 3 * ground_impedance
    z_parallel = (z2_prime * z0_prime) / (z2_prime + z0_prime)

    i1 = prefault_voltage / (z1_kk + fault_impedance + z_parallel)
    # Current divider: each branch's current is inversely weighted by
    # its OWN impedance relative to the total -- I2 takes the fraction
    # of I1 proportional to Z0', and I0 the fraction proportional to Z2'.
    i2 = -i1 * z0_prime / (z2_prime + z0_prime)
    i0 = -i1 * z2_prime / (z2_prime + z0_prime)

    v1_fault = prefault_voltage - (z1_kk + fault_impedance) * i1
    v2_fault = -z2_prime * i2
    v0_fault = -z0_prime * i0

    phase_currents = tuple(sequence_to_phase(np.array([i0, i1, i2])))
    phase_voltages = tuple(sequence_to_phase(np.array([v0_fault, v1_fault, v2_fault])))

    bus_voltages = _bus_voltages_during_fault(
        network, zbus, index_map, faulted_bus, prefault_voltage, i1, i2, i0
    )

    return FaultResult(
        fault_type=FaultType.DOUBLE_LINE_TO_GROUND,
        faulted_bus=faulted_bus,
        fault_impedance=complex(fault_impedance),
        prefault_voltage=prefault_voltage,
        sequence_currents=(i0, i1, i2),
        sequence_voltages=(v0_fault, v1_fault, v2_fault),
        phase_currents=phase_currents,
        phase_voltages=phase_voltages,
        bus_voltages_during_fault=bus_voltages,
    )


def _safe_build_zbus(
    network: PowerSystemNetwork,
) -> tuple[np.ndarray, dict[int, int]]:
    try:
        return _build_zbus(network)
    except ZBusError as exc:
        raise FaultAnalysisError(f"Cannot perform fault analysis: {exc}") from exc


def thevenin_impedance(
    zbus: np.ndarray, index_map: dict[int, int], bus_number: int
) -> complex:
    """Fault-analysis-facing wrapper around zbus.thevenin_impedance that
    raises FaultAnalysisError instead of leaking the lower-level
    ZBusError, so callers of this module only ever need to catch one
    exception type."""
    try:
        return _thevenin_impedance(zbus, index_map, bus_number)
    except ZBusError as exc:
        raise FaultAnalysisError(str(exc)) from exc


def _bus_voltages_during_fault(
    network: PowerSystemNetwork,
    zbus: np.ndarray,
    index_map: dict[int, int],
    faulted_bus: int,
    prefault_voltage: complex,
    i1: complex,
    i2: complex,
    i0: complex,
) -> dict[int, tuple[complex, complex, complex]]:
    """Compute voltage at every bus during the fault, in phase quantities.

    Voltage at bus i due to a fault at bus k (Saadat Eq. 9.14):

        V1_i = V_i(0) - Z1_ik * I1
        V2_i = -Z2_ik * I2
        V0_i = -Z0_ik * I0

    This project's Z-Bus is positive-sequence-only, so Z1_ik and Z2_ik
    are read from it under the Z1 = Z2 assumption. A network-wide
    zero-sequence Z-Bus is not built (only Z0_kk at the fault point is
    required as input), so V0 away from the fault bus is reported as
    zero -- exact for three-phase/line-to-line faults (i0 = 0 always)
    and an approximation elsewhere for SLG/DLG faults.
    """
    k = index_map[faulted_bus]
    voltages: dict[int, tuple[complex, complex, complex]] = {}

    for bus_number, i in index_map.items():
        z1_ik = zbus[i, k]
        z2_ik = z1_ik  # Z1 = Z2 assumption

        v1_i = prefault_voltage - z1_ik * i1
        v2_i = -z2_ik * i2
        v0_i = complex(0.0) if bus_number != faulted_bus else None

        if v0_i is None:
            # At the fault bus itself, the exact zero-sequence voltage
            # was already computed by the calling fault function; this
            # helper does not have direct access to it, so it is
            # recomputed here consistently using the same Z0_kk lookup
            # only when zero-sequence current is actually flowing.
            if i0 != 0:
                z0_kk = _get_zero_sequence_impedance(network, faulted_bus)
                v0_i = -z0_kk * i0
            else:
                v0_i = complex(0.0)

        voltages[bus_number] = tuple(
            sequence_to_phase(np.array([v0_i, v1_i, v2_i]))
        )

    return voltages
