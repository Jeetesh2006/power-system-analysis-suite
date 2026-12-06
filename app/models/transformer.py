"""
Transformer model.

Represents a two-winding transformer, including off-nominal tap ratio
and phase shift, using the standard pi-equivalent circuit for
non-unity-tap transformers used in Y-Bus assembly.

Reference: Saadat, "Power System Analysis", 3rd ed., Ch. 6.5
("The Transformer Model") -- the off-nominal turns-ratio pi-equivalent.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Transformer:
    """A two-winding transformer connecting two buses.

    Attributes:
        from_bus: Primary-side bus number.
        to_bus: Secondary-side bus number.
        name: Human-readable identifier, e.g. "T1".
        r: Series resistance, per unit (system base).
        x: Series reactance (leakage), per unit (system base).
        tap_ratio: Off-nominal tap ratio, per unit (1.0 = nominal, no
            tap offset). Applied on the from_bus side in the Y-Bus
            pi-equivalent formulation.
        phase_shift_deg: Phase-shifting angle, degrees (0.0 for a
            standard two-winding transformer with no phase shift).
            Retained for completeness/IEEE case fidelity; not required
            by the base Y-Bus formulation used in this project.
        rating_mva: Nameplate rating, MVA.
        in_service: Whether the transformer is currently connected.
    """

    from_bus: int
    to_bus: int
    name: str
    r: float
    x: float
    tap_ratio: float = 1.0
    phase_shift_deg: float = 0.0
    rating_mva: float = 9999.0
    in_service: bool = True

    def __post_init__(self) -> None:
        if self.from_bus == self.to_bus:
            raise ValueError(
                f"Transformer {self.name}: from_bus and to_bus are "
                f"identical ({self.from_bus})."
            )
        if self.x == 0.0 and self.r == 0.0:
            raise ValueError(
                f"Transformer {self.name}: r and x cannot both be zero."
            )
        if self.tap_ratio <= 0:
            raise ValueError(
                f"Transformer {self.name}: tap_ratio must be positive, "
                f"got {self.tap_ratio}."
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
            "tap_ratio": self.tap_ratio,
            "phase_shift_deg": self.phase_shift_deg,
            "rating_mva": self.rating_mva,
            "in_service": self.in_service,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Transformer":
        return cls(
            from_bus=data["from_bus"],
            to_bus=data["to_bus"],
            name=data.get("name", f"T-{data['from_bus']}-{data['to_bus']}"),
            r=data.get("r", 0.0),
            x=data.get("x", 0.0),
            tap_ratio=data.get("tap_ratio", 1.0),
            phase_shift_deg=data.get("phase_shift_deg", 0.0),
            rating_mva=data.get("rating_mva", 9999.0),
            in_service=data.get("in_service", True),
        )
