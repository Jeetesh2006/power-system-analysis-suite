"""
Load model.

Represents a static PQ load attached to a bus. Separated from Bus for
the same reason as Generator: the Distribution module (Phase 7) needs
per-phase/unbalanced load representation later, which would be awkward
to retrofit onto a flat Bus dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Load:
    """A static load connected to a network bus.

    Attributes:
        bus_number: The bus this load is attached to.
        name: Human-readable identifier, e.g. "Load 4".
        p_load: Real power demand, per unit (system base).
        q_load: Reactive power demand, per unit (system base).
        in_service: Whether the load is currently connected.
    """

    bus_number: int
    name: str
    p_load: float
    q_load: float = 0.0
    in_service: bool = True

    def to_dict(self) -> dict:
        return {
            "bus_number": self.bus_number,
            "name": self.name,
            "p_load": self.p_load,
            "q_load": self.q_load,
            "in_service": self.in_service,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Load":
        return cls(
            bus_number=data["bus_number"],
            name=data.get("name", f"Load {data['bus_number']}"),
            p_load=data.get("p_load", 0.0),
            q_load=data.get("q_load", 0.0),
            in_service=data.get("in_service", True),
        )
