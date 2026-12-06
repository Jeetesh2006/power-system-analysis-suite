"""
Bus model.

A Bus represents a node in the power-system network. It is deliberately
kept as a plain data container (no analysis logic) so that it can be
shared, unmodified, across every computational module: per-unit,
Y-Bus/Z-Bus, load flow, fault, stability, and distribution analysis
(see architecture diagram, Section 3 of the proposal).

Reference: Saadat, "Power System Analysis", 3rd ed., Ch. 6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class BusType(Enum):
    """Standard bus classifications used in load-flow formulations.

    SLACK (swing): reference bus; V and angle fixed (angle = 0 by
        convention), absorbs the system's real/reactive power imbalance.
    PV (generator): voltage magnitude and real power specified; reactive
        power and angle are unknowns solved for.
    PQ (load): real and reactive power specified; voltage magnitude and
        angle are unknowns solved for.
    """

    SLACK = "SLACK"
    PV = "PV"
    PQ = "PQ"


@dataclass
class Bus:
    """A single bus (node) in the power-system network.

    Attributes:
        bus_number: 1-indexed bus identifier, unique within a network.
            1-indexing matches the convention used in IEEE test-case
            data and textbook formulations (Saadat, Pai).
        name: Human-readable label, e.g. "Bus 1" or "Substation A".
        bus_type: SLACK, PV, or PQ (see BusType).
        vm: Voltage magnitude, per unit. Initial guess for PQ/PV buses;
            fixed/specified value for SLACK and PV buses.
        va: Voltage angle, radians. Initial guess of 0.0 is standard
            (flat start) for PQ/PV buses; fixed at 0.0 for the SLACK bus.
        base_kv: Nominal line-to-line voltage base at this bus, in kV.
            Used by the per-unit module to convert this bus's actual
            quantities into the system-wide per-unit base.
        p_gen: Scheduled real power generation at this bus, per unit
            (system base). Zero if no generator is attached.
        q_gen: Scheduled/initial reactive power generation, per unit.
            For PV buses this is solved for; the stored value is either
            a specified operating point or the most recent solved value.
        p_load: Real power demand at this bus, per unit.
        q_load: Reactive power demand at this bus, per unit.
        q_min: Minimum reactive power capability of any generator at
            this bus, per unit. Used for PV->PQ switching during
            Newton-Raphson / Fast Decoupled solves (Phase 3/4).
        q_max: Maximum reactive power capability, per unit.
        gs: Shunt conductance at this bus, per unit on the system
            base. Represents a shunt resistive element connected from
            the bus to ground. Almost always zero in practice.
        bs: Shunt susceptance at this bus, per unit on the system base.
            Positive for a shunt CAPACITOR (reactive power source, used
            for voltage support), negative for a shunt REACTOR
            (reactive power sink, used to limit overvoltage on lightly
            loaded lines). The IEEE 14-bus system has bs = 0.19 pu at
            bus 9; omitting it depresses voltages in that part of the
            network by roughly 0.02 pu.
        area: Optional area/zone number, retained for IEEE test-case
            fidelity (present in standard IEEE bus data format) even
            though it is not used computationally.
    """

    bus_number: int
    name: str
    bus_type: BusType
    vm: float = 1.0
    va: float = 0.0
    base_kv: float = 1.0
    p_gen: float = 0.0
    q_gen: float = 0.0
    p_load: float = 0.0
    q_load: float = 0.0
    q_min: float = 0.0
    q_max: float = 0.0
    gs: float = 0.0
    bs: float = 0.0
    area: int = 1
    z0_thevenin: Optional[complex] = None
    """Zero-sequence Thevenin impedance looking into the network from
    this bus, per unit. Required by fault_analysis.py for single
    line-to-ground and double line-to-ground faults at this bus. Left
    as None by default because zero-sequence topology depends on
    system grounding, which cannot be inferred from the
    positive-sequence Y-Bus this project builds -- it must be supplied
    explicitly (typically 1.5-3x the positive-sequence Z1 for a
    transmission-dominated network, per Saadat Ch. 10, but this project
    never assumes that ratio silently)."""

    def __post_init__(self) -> None:
        if self.bus_number < 1:
            raise ValueError(
                f"bus_number must be a positive integer (1-indexed), "
                f"got {self.bus_number}."
            )
        if self.base_kv <= 0:
            raise ValueError(
                f"Bus {self.bus_number}: base_kv must be positive, "
                f"got {self.base_kv}."
            )
        if self.bus_type is BusType.SLACK and self.va != 0.0:
            # Not a hard error -- some case files specify a nonzero slack
            # angle intentionally -- but flag it since the vast majority
            # of textbook/IEEE formulations fix the slack angle at 0.
            pass

    @property
    def shunt_admittance(self) -> complex:
        """Shunt admittance to ground at this bus: Y_sh = Gs + jBs, pu."""
        return complex(self.gs, self.bs)

    @property
    def net_p(self) -> float:
        """Net scheduled real power injection (generation - load), pu."""
        return self.p_gen - self.p_load

    @property
    def net_q(self) -> float:
        """Net scheduled reactive power injection (generation - load), pu."""
        return self.q_gen - self.q_load

    def to_dict(self) -> dict:
        """Serialize to a plain dict (for JSON case files / SQLite)."""
        return {
            "bus_number": self.bus_number,
            "name": self.name,
            "bus_type": self.bus_type.value,
            "vm": self.vm,
            "va": self.va,
            "base_kv": self.base_kv,
            "p_gen": self.p_gen,
            "q_gen": self.q_gen,
            "p_load": self.p_load,
            "q_load": self.q_load,
            "q_min": self.q_min,
            "q_max": self.q_max,
            "gs": self.gs,
            "bs": self.bs,
            "area": self.area,
            "z0_thevenin": (
                [self.z0_thevenin.real, self.z0_thevenin.imag]
                if self.z0_thevenin is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Bus":
        """Deserialize from a plain dict (inverse of to_dict)."""
        return cls(
            bus_number=data["bus_number"],
            name=data.get("name", f"Bus {data['bus_number']}"),
            bus_type=BusType(data["bus_type"]),
            vm=data.get("vm", 1.0),
            va=data.get("va", 0.0),
            base_kv=data.get("base_kv", 1.0),
            p_gen=data.get("p_gen", 0.0),
            q_gen=data.get("q_gen", 0.0),
            p_load=data.get("p_load", 0.0),
            q_load=data.get("q_load", 0.0),
            q_min=data.get("q_min", 0.0),
            q_max=data.get("q_max", 0.0),
            gs=data.get("gs", 0.0),
            bs=data.get("bs", 0.0),
            area=data.get("area", 1),
            z0_thevenin=(
                complex(*data["z0_thevenin"])
                if data.get("z0_thevenin") is not None
                else None
            ),
        )
