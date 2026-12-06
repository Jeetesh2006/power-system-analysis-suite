"""
Per-Unit Calculator module.

Implements the standard per-unit normalization used throughout power
system analysis: expressing voltage, current, impedance, and power as
fractions of chosen base quantities, so that components rated on
different nameplate bases can be combined on one common system base.

Formulas (Saadat, "Power System Analysis", 3rd ed., Ch. 3):

    S_base      = chosen system base, MVA               [user-specified]
    V_base      = chosen system base, kV (line-to-line)  [user-specified]
    I_base      = S_base / (sqrt(3) * V_base)             [kA]
    Z_base      = V_base^2 / S_base                       [ohm]

    V_pu = V_actual / V_base
    I_pu = I_actual / I_base
    Z_pu = Z_actual / Z_base
    S_pu = S_actual / S_base

Base-change formula, for converting an impedance given on a component's
own nameplate base onto the new system base (Saadat Eq. 3.20):

    Z_pu_new = Z_pu_old * (S_base_new / S_base_old) * (V_base_old / V_base_new)^2

This module intentionally contains no GUI or network-topology logic --
it is a set of pure functions operating on plain numbers, so it can be
unit-tested in isolation (Section 22 of the proposal) and reused by
Y-Bus assembly (Phase 2) without any coupling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SystemBase:
    """The chosen system-wide per-unit base.

    Attributes:
        mva: System base apparent power, MVA (S_base).
        kv: System base line-to-line voltage, kV, *for a specific
            voltage level* (V_base). Multi-voltage-level networks
            (e.g. a network with a transformer) have a different
            V_base at each voltage level; base_kv on each Bus records
            which level that bus belongs to.
    """

    mva: float
    kv: float

    def __post_init__(self) -> None:
        if self.mva <= 0:
            raise ValueError(f"System base MVA must be positive, got {self.mva}.")
        if self.kv <= 0:
            raise ValueError(f"System base kV must be positive, got {self.kv}.")

    @property
    def base_current_ka(self) -> float:
        """Base current, kA: I_base = S_base / (sqrt(3) * V_base)."""
        return self.mva / (math.sqrt(3) * self.kv)

    @property
    def base_impedance_ohm(self) -> float:
        """Base impedance, ohm: Z_base = V_base^2 / S_base."""
        return (self.kv ** 2) / self.mva

    @property
    def base_admittance_siemens(self) -> float:
        """Base admittance, siemens: Y_base = 1 / Z_base."""
        return 1.0 / self.base_impedance_ohm


def voltage_to_pu(v_actual_kv: float, base: SystemBase) -> float:
    """Convert an actual line-to-line voltage (kV) to per-unit."""
    return v_actual_kv / base.kv


def voltage_from_pu(v_pu: float, base: SystemBase) -> float:
    """Convert a per-unit voltage back to actual kV."""
    return v_pu * base.kv


def current_to_pu(i_actual_ka: float, base: SystemBase) -> float:
    """Convert an actual current (kA) to per-unit."""
    return i_actual_ka / base.base_current_ka


def current_from_pu(i_pu: float, base: SystemBase) -> float:
    """Convert a per-unit current back to actual kA."""
    return i_pu * base.base_current_ka


def impedance_to_pu(z_actual_ohm: complex, base: SystemBase) -> complex:
    """Convert an actual impedance (ohm) to per-unit."""
    return z_actual_ohm / base.base_impedance_ohm


def impedance_from_pu(z_pu: complex, base: SystemBase) -> complex:
    """Convert a per-unit impedance back to actual ohm."""
    return z_pu * base.base_impedance_ohm


def power_to_pu(s_actual_mva: complex, base: SystemBase) -> complex:
    """Convert actual complex power (MVA) to per-unit."""
    return s_actual_mva / base.mva


def power_from_pu(s_pu: complex, base: SystemBase) -> complex:
    """Convert per-unit complex power back to actual MVA."""
    return s_pu * base.mva


def change_impedance_base(
    z_pu_old: complex,
    old_mva_base: float,
    old_kv_base: float,
    new_mva_base: float,
    new_kv_base: float,
) -> complex:
    """Re-base a per-unit impedance from one (MVA, kV) base to another.

    This is the formula used whenever a component's nameplate impedance
    (e.g. a generator's x_d' given on its own MVA rating) must be
    expressed on the network's chosen system base before it can be
    combined with other components in Y-Bus assembly.

    Z_pu_new = Z_pu_old * (S_new / S_old) * (V_old / V_new)^2

    Args:
        z_pu_old: Impedance in per-unit on the OLD base.
        old_mva_base: The OLD MVA base (e.g. generator's own rating).
        old_kv_base: The OLD kV base (e.g. generator's rated voltage).
        new_mva_base: The NEW (system) MVA base.
        new_kv_base: The NEW (system) kV base at that voltage level.

    Returns:
        Impedance in per-unit on the NEW base.
    """
    if old_mva_base <= 0 or new_mva_base <= 0:
        raise ValueError("MVA bases must be positive.")
    if old_kv_base <= 0 or new_kv_base <= 0:
        raise ValueError("kV bases must be positive.")
    return z_pu_old * (new_mva_base / old_mva_base) * ((old_kv_base / new_kv_base) ** 2)


def actual_impedance_to_system_pu(
    z_actual_ohm: complex,
    component_kv_base: float,
    system: SystemBase,
) -> complex:
    """Convert an impedance given in actual ohms (at a component's own
    rated voltage level) directly to per-unit on the system base.

    Equivalent to computing Z_base at the component's voltage level and
    dividing, which is correct as long as `component_kv_base` matches
    the voltage level `system.kv` refers to (i.e. no transformer sits
    between the two -- if it does, use a SystemBase with the matching
    kv for that side of the network instead).
    """
    return z_actual_ohm / system.base_impedance_ohm
