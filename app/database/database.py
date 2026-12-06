"""
Database connection management and schema definition.

Uses SQLite for lightweight, file-based persistence (Section 16 of the
DA1 proposal), avoiding the overhead of a client-server database while
still enabling structured queries and case-file reuse across sessions.

SCHEMA DESIGN
-------------
The schema is fully NORMALIZED across the network's component types
(buses, generators, loads, lines, transformers each get their own
table, foreign-keyed to a case), rather than storing a single JSON blob
per case. This matches the proposal's explicit schema request (Section
16: "Store: Network cases, Buses, Generators, Loads, Lines,
Transformers...") and allows queries like "how many buses does case X
have" without deserializing anything.

Analysis RESULTS are the one place JSON is used inside a column
(`result_json`) rather than further normalization: a load flow result
contains per-bus arrays, a fault result contains sequence/phase
complex numbers, and a stability result contains a full time-series --
three very different shapes that would need three different result
tables to normalize properly. Storing the already-validated,
already-tested result object as JSON avoids that schema explosion while
keeping the case/component data (which every analysis reads and which
benefits most from being queryable) properly relational.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import DATABASE_PATH


class DatabaseError(Exception):
    """Raised for any database operation failure.

    A single exception type wraps all sqlite3 errors so calling code
    (and eventually the GUI) never needs to know it's SQLite underneath,
    and so a raw sqlite3.Error never reaches the user as a stack trace
    (Section 18 of the proposal).
    """


SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    base_mva REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS buses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    bus_number INTEGER NOT NULL,
    name TEXT NOT NULL,
    bus_type TEXT NOT NULL,
    vm REAL NOT NULL,
    va REAL NOT NULL,
    base_kv REAL NOT NULL,
    p_gen REAL NOT NULL,
    q_gen REAL NOT NULL,
    p_load REAL NOT NULL,
    q_load REAL NOT NULL,
    q_min REAL NOT NULL,
    q_max REAL NOT NULL,
    gs REAL NOT NULL DEFAULT 0.0,
    bs REAL NOT NULL DEFAULT 0.0,
    area INTEGER NOT NULL DEFAULT 1,
    z0_real REAL,
    z0_imag REAL
);
CREATE INDEX IF NOT EXISTS idx_buses_case_id ON buses(case_id);

CREATE TABLE IF NOT EXISTS generators (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    bus_number INTEGER NOT NULL,
    name TEXT NOT NULL,
    p_gen REAL NOT NULL,
    q_gen REAL NOT NULL,
    vset REAL NOT NULL,
    q_min REAL NOT NULL,
    q_max REAL NOT NULL,
    mva_rating REAL NOT NULL,
    h_constant REAL NOT NULL,
    x_d_prime REAL NOT NULL,
    in_service INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_generators_case_id ON generators(case_id);

CREATE TABLE IF NOT EXISTS loads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    bus_number INTEGER NOT NULL,
    name TEXT NOT NULL,
    p_load REAL NOT NULL,
    q_load REAL NOT NULL,
    in_service INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_loads_case_id ON loads(case_id);

CREATE TABLE IF NOT EXISTS lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    from_bus INTEGER NOT NULL,
    to_bus INTEGER NOT NULL,
    name TEXT NOT NULL,
    r REAL NOT NULL,
    x REAL NOT NULL,
    b REAL NOT NULL DEFAULT 0.0,
    rating_mva REAL NOT NULL,
    length_km REAL NOT NULL DEFAULT 0.0,
    in_service INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_lines_case_id ON lines(case_id);

CREATE TABLE IF NOT EXISTS transformers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    from_bus INTEGER NOT NULL,
    to_bus INTEGER NOT NULL,
    name TEXT NOT NULL,
    r REAL NOT NULL,
    x REAL NOT NULL,
    tap_ratio REAL NOT NULL DEFAULT 1.0,
    phase_shift_deg REAL NOT NULL DEFAULT 0.0,
    rating_mva REAL NOT NULL,
    in_service INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_transformers_case_id ON transformers(case_id);

CREATE TABLE IF NOT EXISTS analysis_settings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    analysis_type TEXT NOT NULL,
    tolerance REAL,
    max_iterations INTEGER,
    extra_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_settings_case_id ON analysis_settings(case_id);

CREATE TABLE IF NOT EXISTS analysis_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    analysis_type TEXT NOT NULL,
    method TEXT NOT NULL DEFAULT '',
    converged INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_results_case_id ON analysis_results(case_id);
"""


def initialize_schema(conn: sqlite3.Connection) -> None:
    """Create every table (and index) if it does not already exist.

    Safe to call on every application startup: CREATE TABLE IF NOT
    EXISTS makes this idempotent, so it never disturbs existing data.
    """
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to initialize database schema: {exc}") from exc


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and schema ready.

    Args:
        db_path: Path to the database file. Defaults to the standard
            location under app/database/ (see app.config.DATABASE_PATH).
            Pass ":memory:" for an ephemeral in-memory database, which
            the test suite uses so tests never touch disk or interfere
            with each other.

    Returns:
        An open sqlite3.Connection with row factory set to sqlite3.Row
        (so results can be accessed by column name) and foreign key
        enforcement turned on (SQLite disables it by default).
    """
    path = str(db_path) if db_path is not None else str(DATABASE_PATH)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    try:
        conn = sqlite3.connect(path)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to open database at '{path}': {exc}") from exc

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    initialize_schema(conn)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Context manager wrapping a block of writes in a single
    commit-or-rollback transaction.

    Usage:
        with transaction(conn) as tx:
            tx.execute("INSERT INTO ...")
            tx.execute("INSERT INTO ...")
        # commits here if no exception was raised; rolls back otherwise

    This is what makes `CaseRepository.save_case` atomic: deleting a
    case's old component rows and inserting the new ones either all
    succeed together or all roll back together, so a crash mid-save can
    never leave a case with half its buses missing.
    """
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database transaction failed and was rolled back: {exc}") from exc
    except Exception:
        conn.rollback()
        raise
