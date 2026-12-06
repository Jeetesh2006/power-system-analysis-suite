"""
Case Repository.

Data-access layer for saving and loading complete PowerSystemNetwork
cases to/from SQLite. Supports the operations Section 16 of the DA1
proposal specifies: SAVE CASE, LOAD CASE, DELETE CASE, DUPLICATE CASE.

Kept as a clean repository layer (rather than scattering SQL through
the GUI code, per the proposal's Section 3 architecture: "Use a clean
repository/data-access layer") so the GUI (Phase 9) only ever calls
`save_case`, `load_case`, etc. and never writes SQL directly.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.database.database import DatabaseError, get_connection, transaction
from app.models.bus import Bus, BusType
from app.models.generator import Generator
from app.models.load import Load
from app.models.network import PowerSystemNetwork
from app.models.transformer import Transformer
from app.models.transmission_line import TransmissionLine


def _utc_now() -> str:
    """ISO-8601 UTC timestamp, used consistently for created_at/updated_at."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CaseRepository:
    """Repository for PowerSystemNetwork persistence.

    Args:
        db_path: Path to the SQLite file, or ":memory:" for an
            ephemeral database (used by the test suite). Defaults to
            the standard application database location.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._conn: sqlite3.Connection = get_connection(db_path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "CaseRepository":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # --- SAVE CASE -------------------------------------------------------

    def save_case(
        self, network: PowerSystemNetwork, case_id: int | None = None
    ) -> int:
        """Persist a network, creating a new case or overwriting an
        existing one.

        Args:
            network: The network to save.
            case_id: If provided, overwrites that existing case (all of
                its component rows are replaced with the network's
                current contents). If None, creates a new case.

        Returns:
            The case's id (newly created, or the same one passed in).

        Raises:
            DatabaseError: on any underlying database failure, or if
                case_id is given but does not exist.
        """
        now = _utc_now()

        with transaction(self._conn) as tx:
            if case_id is None:
                cursor = tx.execute(
                    "INSERT INTO cases (name, description, base_mva, "
                    "created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (network.name, network.description, network.base_mva, now, now),
                )
                case_id = cursor.lastrowid
            else:
                cursor = tx.execute(
                    "UPDATE cases SET name = ?, description = ?, base_mva = ?, "
                    "updated_at = ? WHERE id = ?",
                    (network.name, network.description, network.base_mva, now, case_id),
                )
                if cursor.rowcount == 0:
                    raise DatabaseError(
                        f"Cannot save: case {case_id} does not exist. Pass "
                        f"case_id=None to create a new case instead."
                    )
                # Replace all component rows -- see database.py's
                # transaction() docstring for why this is safe to do
                # inside one transaction rather than a two-step process.
                for table in (
                    "buses", "generators", "loads", "lines", "transformers"
                ):
                    tx.execute(f"DELETE FROM {table} WHERE case_id = ?", (case_id,))

            for bus in network.buses:
                z0_real = bus.z0_thevenin.real if bus.z0_thevenin is not None else None
                z0_imag = bus.z0_thevenin.imag if bus.z0_thevenin is not None else None
                tx.execute(
                    "INSERT INTO buses (case_id, bus_number, name, bus_type, vm, "
                    "va, base_kv, p_gen, q_gen, p_load, q_load, q_min, q_max, "
                    "gs, bs, area, z0_real, z0_imag) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        case_id, bus.bus_number, bus.name, bus.bus_type.value,
                        bus.vm, bus.va, bus.base_kv, bus.p_gen, bus.q_gen,
                        bus.p_load, bus.q_load, bus.q_min, bus.q_max,
                        bus.gs, bus.bs, bus.area, z0_real, z0_imag,
                    ),
                )

            for gen in network.generators:
                tx.execute(
                    "INSERT INTO generators (case_id, bus_number, name, p_gen, "
                    "q_gen, vset, q_min, q_max, mva_rating, h_constant, "
                    "x_d_prime, in_service) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        case_id, gen.bus_number, gen.name, gen.p_gen, gen.q_gen,
                        gen.vset, gen.q_min, gen.q_max, gen.mva_rating,
                        gen.h_constant, gen.x_d_prime, int(gen.in_service),
                    ),
                )

            for load in network.loads:
                tx.execute(
                    "INSERT INTO loads (case_id, bus_number, name, p_load, "
                    "q_load, in_service) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        case_id, load.bus_number, load.name, load.p_load,
                        load.q_load, int(load.in_service),
                    ),
                )

            for line in network.lines:
                tx.execute(
                    "INSERT INTO lines (case_id, from_bus, to_bus, name, r, x, "
                    "b, rating_mva, length_km, in_service) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        case_id, line.from_bus, line.to_bus, line.name, line.r,
                        line.x, line.b, line.rating_mva, line.length_km,
                        int(line.in_service),
                    ),
                )

            for xfmr in network.transformers:
                tx.execute(
                    "INSERT INTO transformers (case_id, from_bus, to_bus, name, "
                    "r, x, tap_ratio, phase_shift_deg, rating_mva, in_service) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        case_id, xfmr.from_bus, xfmr.to_bus, xfmr.name, xfmr.r,
                        xfmr.x, xfmr.tap_ratio, xfmr.phase_shift_deg,
                        xfmr.rating_mva, int(xfmr.in_service),
                    ),
                )

        return case_id

    # --- LOAD CASE ---------------------------------------------------------

    def load_case(self, case_id: int) -> PowerSystemNetwork:
        """Load a complete network back from the database.

        Raises:
            DatabaseError: if the case does not exist.
        """
        case_row = self._conn.execute(
            "SELECT * FROM cases WHERE id = ?", (case_id,)
        ).fetchone()
        if case_row is None:
            raise DatabaseError(f"Case {case_id} does not exist.")

        network = PowerSystemNetwork(
            name=case_row["name"],
            base_mva=case_row["base_mva"],
            description=case_row["description"],
        )

        for row in self._conn.execute(
            "SELECT * FROM buses WHERE case_id = ? ORDER BY bus_number", (case_id,)
        ):
            z0 = (
                complex(row["z0_real"], row["z0_imag"])
                if row["z0_real"] is not None
                else None
            )
            network.buses.append(
                Bus(
                    bus_number=row["bus_number"], name=row["name"],
                    bus_type=BusType(row["bus_type"]), vm=row["vm"], va=row["va"],
                    base_kv=row["base_kv"], p_gen=row["p_gen"], q_gen=row["q_gen"],
                    p_load=row["p_load"], q_load=row["q_load"],
                    q_min=row["q_min"], q_max=row["q_max"],
                    gs=row["gs"], bs=row["bs"], area=row["area"],
                    z0_thevenin=z0,
                )
            )

        for row in self._conn.execute(
            "SELECT * FROM generators WHERE case_id = ?", (case_id,)
        ):
            network.generators.append(
                Generator(
                    bus_number=row["bus_number"], name=row["name"],
                    p_gen=row["p_gen"], q_gen=row["q_gen"], vset=row["vset"],
                    q_min=row["q_min"], q_max=row["q_max"],
                    mva_rating=row["mva_rating"], h_constant=row["h_constant"],
                    x_d_prime=row["x_d_prime"], in_service=bool(row["in_service"]),
                )
            )

        for row in self._conn.execute(
            "SELECT * FROM loads WHERE case_id = ?", (case_id,)
        ):
            network.loads.append(
                Load(
                    bus_number=row["bus_number"], name=row["name"],
                    p_load=row["p_load"], q_load=row["q_load"],
                    in_service=bool(row["in_service"]),
                )
            )

        for row in self._conn.execute(
            "SELECT * FROM lines WHERE case_id = ?", (case_id,)
        ):
            network.lines.append(
                TransmissionLine(
                    from_bus=row["from_bus"], to_bus=row["to_bus"], name=row["name"],
                    r=row["r"], x=row["x"], b=row["b"], rating_mva=row["rating_mva"],
                    length_km=row["length_km"], in_service=bool(row["in_service"]),
                )
            )

        for row in self._conn.execute(
            "SELECT * FROM transformers WHERE case_id = ?", (case_id,)
        ):
            network.transformers.append(
                Transformer(
                    from_bus=row["from_bus"], to_bus=row["to_bus"], name=row["name"],
                    r=row["r"], x=row["x"], tap_ratio=row["tap_ratio"],
                    phase_shift_deg=row["phase_shift_deg"],
                    rating_mva=row["rating_mva"], in_service=bool(row["in_service"]),
                )
            )

        return network

    # --- LIST / METADATA -----------------------------------------------

    def list_cases(self) -> list[dict]:
        """Return summary metadata for every saved case, newest first
        (ties broken by id, since timestamps only have second resolution).

        Each row includes a live bus_count (via a subquery) so the GUI
        can show a case browser without loading every full network.
        """
        rows = self._conn.execute(
            "SELECT c.id, c.name, c.description, c.base_mva, c.created_at, "
            "c.updated_at, "
            "(SELECT COUNT(*) FROM buses b WHERE b.case_id = c.id) AS bus_count "
            "FROM cases c ORDER BY c.updated_at DESC, c.id DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def case_exists(self, case_id: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM cases WHERE id = ?", (case_id,)
        ).fetchone()
        return row is not None

    # --- DELETE CASE -------------------------------------------------------

    def delete_case(self, case_id: int) -> None:
        """Delete a case and all of its components/results/settings.

        Relies on ON DELETE CASCADE (declared in the schema) to remove
        every dependent row automatically -- foreign key enforcement is
        turned on in get_connection(), so this is a single statement
        rather than five manual DELETEs.

        Raises:
            DatabaseError: if the case does not exist.
        """
        with transaction(self._conn) as tx:
            cursor = tx.execute("DELETE FROM cases WHERE id = ?", (case_id,))
            if cursor.rowcount == 0:
                raise DatabaseError(f"Cannot delete: case {case_id} does not exist.")

    # --- DUPLICATE CASE ------------------------------------------------

    def duplicate_case(self, case_id: int, new_name: str | None = None) -> int:
        """Create a copy of an existing case under a new id.

        Args:
            case_id: The case to duplicate.
            new_name: Name for the copy. Defaults to "<original name> (copy)".

        Returns:
            The new case's id.

        Raises:
            DatabaseError: if the source case does not exist.
        """
        network = self.load_case(case_id)  # raises DatabaseError if missing
        network.name = new_name if new_name else f"{network.name} (copy)"
        return self.save_case(network, case_id=None)
