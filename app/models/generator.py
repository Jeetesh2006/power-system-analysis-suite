"""
Generator model.

Represents a synchronous generator attached to a bus. Kept separate from
the Bus class (rather than folding generation directly into Bus fields)
because the Stability module (Phase 6) needs machine-specific dynamic
parameters -- inertia constant H, transient reactance x_d_prime -- that
have no meaning for a plain bus and would clutter it otherwise.

Reference: Saadat, "Power System Analysis", 3rd ed., Ch. 11 (per-unit
generator ratings); Kundur, "Power System Stability and Control" (H,
x_d' conventions used identically by Saadat's simplified swing-equation
treatment).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Generator:
    """A synchronous generator connected to a network bus.

    Attributes:
        bus_number: The bus this generator is attached to.
        name: Human-readable identifier, e.g. "G1".
        p_gen: Scheduled real power output, per unit (system base).
        q_gen: Reactive power output, per unit. Initial value for PV
            buses; solved for during load flow.
        vset: Voltage set-point magnitude, per unit. Only meaningful for
            PV/SLACK buses -- the load-flow solver holds |V| at this bus
            to this value each iteration.
        q_min: Minimum reactive power limit, per unit.
        q_max: Maximum reactive power limit, per unit.
        mva_rating: Nameplate apparent power rating, MVA. Used by the
            per-unit module to convert machine-base parameters (H,
            x_d_prime) onto the system MVA base.
        h_constant: Inertia constant H, seconds, on the generator's own
            MVA base. Required by the Stability module's swing equation
            (Phase 6): M = 2H/omega_s.
        x_d_prime: Direct-axis transient reactance, per unit on the
            generator's own MVA base. Used for the internal EMF /
            electrical power calculation in the swing equation and for
            fault-current contribution in the Fault module (Phase 5).
        in_service: Whether this generator is currently connected. Kept
            as a simple on/off flag so contingency-style "what if this
            unit trips" studies are possible later without touching the
            data model again.
    """

    bus_number: int
    name: str
    p_gen: float
    q_gen: float = 0.0
    vset: float = 1.0
    q_min: float = -9999.0
    q_max: float = 9999.0
    mva_rating: float = 100.0
    h_constant: float = 5.0
    x_d_prime: float = 0.20
    in_service: bool = True

    def __post_init__(self) -> None:
        if self.mva_rating <= 0:
            raise ValueError(
                f"Generator {self.name}: mva_rating must be positive, "
                f"got {self.mva_rating}."
            )
        if self.h_constant <= 0:
            raise ValueError(
                f"Generator {self.name}: h_constant must be positive, "
                f"got {self.h_constant}."
            )
        if self.q_min > self.q_max:
            raise ValueError(
                f"Generator {self.name}: q_min ({self.q_min}) exceeds "
                f"q_max ({self.q_max})."
            )

    def to_dict(self) -> dict:
        return {
            "bus_number": self.bus_number,
            "name": self.name,
            "p_gen": self.p_gen,
            "q_gen": self.q_gen,
            "vset": self.vset,
            "q_min": self.q_min,
            "q_max": self.q_max,
            "mva_rating": self.mva_rating,
            "h_constant": self.h_constant,
            "x_d_prime": self.x_d_prime,
            "in_service": self.in_service,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Generator":
        return cls(
            bus_number=data["bus_number"],
            name=data.get("name", f"G{data['bus_number']}"),
            p_gen=data.get("p_gen", 0.0),
            q_gen=data.get("q_gen", 0.0),
            vset=data.get("vset", 1.0),
            q_min=data.get("q_min", -9999.0),
            q_max=data.get("q_max", 9999.0),
            mva_rating=data.get("mva_rating", 100.0),
            h_constant=data.get("h_constant", 5.0),
            x_d_prime=data.get("x_d_prime", 0.20),
            in_service=data.get("in_service", True),
        )
