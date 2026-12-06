"""
Transmission line model.

Stores series impedance and shunt charging admittance of a line in the
nominal-pi model, the standard representation used by Y-Bus formation
(Phase 2) for short/medium-length lines.

Reference: Saadat, "Power System Analysis", 3rd ed., Ch. 4 (line
parameters) & Ch. 6 (nominal-pi model / Y-Bus assembly).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TransmissionLine:
    """A transmission line connecting two buses (nominal-pi model).

    Attributes:
        from_bus: "From" bus number.
        to_bus: "To" bus number.
        name: Human-readable identifier, e.g. "Line 1-2".
        r: Series resistance, per unit (system base).
        x: Series reactance, per unit (system base).
        b: Total shunt charging susceptance, per unit (system base).
            Split as b/2 at each end in the nominal-pi model during
            Y-Bus assembly.
        rating_mva: Thermal/nameplate rating, MVA. Not used in Phase 1
            computation; retained for later overload-flagging in the
            Load Flow results screen (Phase 9).
        length_km: Optional physical length. Present for IEEE
            test-case fidelity and for a future long-line (ABCD
            parameter) model; not required for the nominal-pi model.
        in_service: Whether the line is currently connected. Supports
            contingency / N-1 style studies without touching the schema.
    """

    from_bus: int
    to_bus: int
    name: str
    r: float
    x: float
    b: float = 0.0
    rating_mva: float = 9999.0
    length_km: float = 0.0
    in_service: bool = True

    def __post_init__(self) -> None:
        if self.from_bus == self.to_bus:
            raise ValueError(
                f"Line {self.name}: from_bus and to_bus are identical "
                f"({self.from_bus}); a line must connect two distinct buses."
            )
        if self.r == 0.0 and self.x == 0.0:
            raise ValueError(
                f"Line {self.name}: r and x cannot both be zero "
                f"(results in an infinite/undefined admittance)."
            )

    @property
    def z(self) -> complex:
        """Series impedance, per unit, as a complex number (r + jx)."""
        return complex(self.r, self.x)

    @property
    def y_series(self) -> complex:
        """Series admittance, per unit: 1 / (r + jx)."""
        return 1.0 / self.z

    def to_dict(self) -> dict:
        return {
            "from_bus": self.from_bus,
            "to_bus": self.to_bus,
            "name": self.name,
            "r": self.r,
            "x": self.x,
            "b": self.b,
            "rating_mva": self.rating_mva,
            "length_km": self.length_km,
            "in_service": self.in_service,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TransmissionLine":
        return cls(
            from_bus=data["from_bus"],
            to_bus=data["to_bus"],
            name=data.get("name", f"Line {data['from_bus']}-{data['to_bus']}"),
            r=data.get("r", 0.0),
            x=data.get("x", 0.0),
            b=data.get("b", 0.0),
            rating_mva=data.get("rating_mva", 9999.0),
            length_km=data.get("length_km", 0.0),
            in_service=data.get("in_service", True),
        )
