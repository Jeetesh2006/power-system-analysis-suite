"""
PowerSystemNetwork model.

This is the shared network data model referenced throughout the DA1
proposal (Section 3 architecture, Section 6 research gap): a single
object that every computational module -- per-unit, Y-Bus/Z-Bus, load
flow, fault, stability, distribution -- reads from and writes results
back to, so a network only has to be entered once.

Design choice: composition over inheritance. PowerSystemNetwork *owns*
plain lists of Bus/Generator/Load/TransmissionLine/Transformer objects
rather than each analysis module subclassing it. This keeps the model
usable unmodified by every module added in later phases.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.models.bus import Bus, BusType
from app.models.generator import Generator
from app.models.load import Load
from app.models.transmission_line import TransmissionLine
from app.models.transformer import Transformer


class NetworkValidationError(Exception):
    """Raised when a network fails a structural/data validation check.

    Deliberately a distinct exception type (rather than a bare
    ValueError) so the GUI layer (Phase 9) can catch validation errors
    specifically and show a friendly message, per Section 18 of the
    proposal ("do not expose Python stack traces to normal users").
    """


@dataclass
class PowerSystemNetwork:
    """Container for an entire power-system case.

    Attributes:
        name: Case name, e.g. "IEEE 14-Bus System".
        base_mva: System-wide apparent power base, MVA. All per-unit
            quantities in this network are expressed on this base.
        buses: All buses, keyed implicitly by Bus.bus_number.
        generators: All generators (a bus may have zero or more).
        loads: All loads (a bus may have zero or more).
        lines: All transmission lines.
        transformers: All transformers.
        description: Optional free-text notes about the case.
    """

    name: str
    base_mva: float = 100.0
    buses: list[Bus] = field(default_factory=list)
    generators: list[Generator] = field(default_factory=list)
    loads: list[Load] = field(default_factory=list)
    lines: list[TransmissionLine] = field(default_factory=list)
    transformers: list[Transformer] = field(default_factory=list)
    description: str = ""

    # --- Construction / mutation helpers --------------------------------

    def add_bus(self, bus: Bus) -> None:
        if self.get_bus(bus.bus_number) is not None:
            raise NetworkValidationError(
                f"Duplicate bus number {bus.bus_number}: a bus with this "
                f"number already exists in network '{self.name}'."
            )
        self.buses.append(bus)

    def add_generator(self, generator: Generator) -> None:
        if self.get_bus(generator.bus_number) is None:
            raise NetworkValidationError(
                f"Cannot add generator '{generator.name}': bus "
                f"{generator.bus_number} does not exist."
            )
        self.generators.append(generator)

    def add_load(self, load: Load) -> None:
        if self.get_bus(load.bus_number) is None:
            raise NetworkValidationError(
                f"Cannot add load '{load.name}': bus {load.bus_number} "
                f"does not exist."
            )
        self.loads.append(load)

    def add_line(self, line: TransmissionLine) -> None:
        for bus_num in (line.from_bus, line.to_bus):
            if self.get_bus(bus_num) is None:
                raise NetworkValidationError(
                    f"Cannot add line '{line.name}': bus {bus_num} does "
                    f"not exist."
                )
        self.lines.append(line)

    def add_transformer(self, transformer: Transformer) -> None:
        for bus_num in (transformer.from_bus, transformer.to_bus):
            if self.get_bus(bus_num) is None:
                raise NetworkValidationError(
                    f"Cannot add transformer '{transformer.name}': bus "
                    f"{bus_num} does not exist."
                )
        self.transformers.append(transformer)

    def remove_bus(self, bus_number: int) -> None:
        """Remove a bus and everything attached to it.

        Cascading delete keeps the network internally consistent -- a
        dangling line referencing a removed bus would otherwise crash
        Y-Bus assembly in Phase 2 with a confusing KeyError instead of a
        clean, user-facing message.
        """
        bus = self.get_bus(bus_number)
        if bus is None:
            raise NetworkValidationError(
                f"Cannot remove bus {bus_number}: it does not exist."
            )
        self.buses.remove(bus)
        self.generators = [g for g in self.generators if g.bus_number != bus_number]
        self.loads = [l for l in self.loads if l.bus_number != bus_number]
        self.lines = [
            ln for ln in self.lines
            if bus_number not in (ln.from_bus, ln.to_bus)
        ]
        self.transformers = [
            t for t in self.transformers
            if bus_number not in (t.from_bus, t.to_bus)
        ]

    # --- Lookups ----------------------------------------------------------

    def get_bus(self, bus_number: int) -> Optional[Bus]:
        for bus in self.buses:
            if bus.bus_number == bus_number:
                return bus
        return None

    @property
    def bus_count(self) -> int:
        return len(self.buses)

    @property
    def branch_count(self) -> int:
        """Total branches (lines + transformers), used by Y-Bus (Phase 2)."""
        return len(self.lines) + len(self.transformers)

    def slack_bus(self) -> Optional[Bus]:
        """Return the network's slack bus, or None if not yet assigned."""
        for bus in self.buses:
            if bus.bus_type is BusType.SLACK:
                return bus
        return None

    def generators_at(self, bus_number: int) -> list[Generator]:
        return [g for g in self.generators if g.bus_number == bus_number]

    def loads_at(self, bus_number: int) -> list[Load]:
        return [l for l in self.loads if l.bus_number == bus_number]

    def branches_at(self, bus_number: int) -> list:
        """All lines/transformers touching this bus (either end)."""
        result = []
        for ln in self.lines:
            if bus_number in (ln.from_bus, ln.to_bus):
                result.append(ln)
        for t in self.transformers:
            if bus_number in (t.from_bus, t.to_bus):
                result.append(t)
        return result

    # --- Validation ---------------------------------------------------

    def validate_topology(self) -> list[str]:
        """Run structural checks and return a list of human-readable
        problems (empty list = network is structurally sound).

        This does NOT raise -- it is meant to be called by the GUI
        before running any analysis, so all problems can be shown to
        the user at once (Section 18: "Handle... Disconnected buses,
        Invalid bus types... Display user-friendly error messages").
        """
        problems: list[str] = []

        if self.bus_count == 0:
            problems.append("Network has no buses.")
            return problems

        slack_buses = [b for b in self.buses if b.bus_type is BusType.SLACK]
        if len(slack_buses) == 0:
            problems.append(
                "No SLACK bus defined. Exactly one bus must be designated "
                "SLACK as the angle reference for load flow."
            )
        elif len(slack_buses) > 1:
            problems.append(
                f"{len(slack_buses)} SLACK buses defined "
                f"({[b.bus_number for b in slack_buses]}); exactly one is "
                f"required."
            )

        bus_numbers = [b.bus_number for b in self.buses]
        duplicates = {n for n in bus_numbers if bus_numbers.count(n) > 1}
        if duplicates:
            problems.append(f"Duplicate bus numbers found: {sorted(duplicates)}.")

        # Disconnected-bus check: every bus should appear in at least one
        # branch (line or transformer), unless the network has exactly
        # one bus (trivial single-bus case, still structurally valid).
        if self.bus_count > 1:
            connected_bus_numbers = set()
            for ln in self.lines:
                connected_bus_numbers.add(ln.from_bus)
                connected_bus_numbers.add(ln.to_bus)
            for t in self.transformers:
                connected_bus_numbers.add(t.from_bus)
                connected_bus_numbers.add(t.to_bus)
            isolated = [
                b.bus_number for b in self.buses
                if b.bus_number not in connected_bus_numbers
            ]
            if isolated:
                problems.append(
                    f"Bus(es) {isolated} have no line or transformer "
                    f"connection (isolated from the rest of the network)."
                )

        if self.branch_count == 0 and self.bus_count > 1:
            problems.append("Network has multiple buses but no branches.")

        return problems

    def is_valid(self) -> bool:
        return len(self.validate_topology()) == 0

    # --- Serialization (case files) -------------------------------------

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "base_mva": self.base_mva,
            "description": self.description,
            "buses": [b.to_dict() for b in self.buses],
            "generators": [g.to_dict() for g in self.generators],
            "loads": [l.to_dict() for l in self.loads],
            "lines": [ln.to_dict() for ln in self.lines],
            "transformers": [t.to_dict() for t in self.transformers],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PowerSystemNetwork":
        network = cls(
            name=data["name"],
            base_mva=data.get("base_mva", 100.0),
            description=data.get("description", ""),
        )
        for bus_data in data.get("buses", []):
            network.buses.append(Bus.from_dict(bus_data))
        for gen_data in data.get("generators", []):
            network.generators.append(Generator.from_dict(gen_data))
        for load_data in data.get("loads", []):
            network.loads.append(Load.from_dict(load_data))
        for line_data in data.get("lines", []):
            network.lines.append(TransmissionLine.from_dict(line_data))
        for xfmr_data in data.get("transformers", []):
            network.transformers.append(Transformer.from_dict(xfmr_data))
        return network

    def save_json(self, path: str | Path) -> None:
        """Write this network to a JSON case file."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path: str | Path) -> "PowerSystemNetwork":
        """Load a network from a JSON case file (e.g. test_cases/*.json)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Case file not found: {path}")
        data = json.loads(path.read_text())
        return cls.from_dict(data)

    def __repr__(self) -> str:
        return (
            f"PowerSystemNetwork(name={self.name!r}, "
            f"base_mva={self.base_mva}, buses={self.bus_count}, "
            f"generators={len(self.generators)}, loads={len(self.loads)}, "
            f"lines={len(self.lines)}, transformers={len(self.transformers)})"
        )
