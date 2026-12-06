"""
Result Repository.

Data-access layer for persisting analysis settings and results
(Section 16: "Analysis settings, Analysis results, timestamps") and
supporting "VIEW ANALYSIS HISTORY".

Result payloads are stored as JSON (see database.py's schema docstring
for why), using a small custom encoder/decoder so the complex numbers,
NumPy arrays, and Enum values that the analysis modules naturally
produce round-trip cleanly without every caller having to convert them
by hand first.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from app.database.database import DatabaseError, get_connection, transaction


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _ResultJSONEncoder(json.JSONEncoder):
    """Encodes the value types analysis results actually contain.

    - complex -> {"__complex__": [real, imag]}
    - numpy arrays -> plain lists (via .tolist())
    - numpy scalar types -> plain Python numbers
    - Enum members -> their .value
    """

    def default(self, obj: Any) -> Any:
        if isinstance(obj, complex):
            return {"__complex__": [obj.real, obj.imag]}
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.complexfloating):
            return {"__complex__": [float(obj.real), float(obj.imag)]}
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, tuple):
            return list(obj)
        return super().default(obj)


def _result_json_decoder(pairs: list[tuple[str, Any]]) -> dict:
    """object_pairs_hook that reconstructs complex numbers encoded above."""
    d = dict(pairs)
    if set(d.keys()) == {"__complex__"}:
        real, imag = d["__complex__"]
        return complex(real, imag)
    return d


def encode_result(data: dict) -> str:
    """Serialize an analysis result dict to a JSON string.

    Exposed as a standalone function (not just used internally) so
    calling code -- and the unit tests -- can verify round-tripping
    without going through the database at all.
    """
    return json.dumps(data, cls=_ResultJSONEncoder)


def decode_result(raw: str) -> dict:
    """Deserialize a JSON string back into an analysis result dict."""
    return json.loads(raw, object_pairs_hook=_result_json_decoder)


class ResultRepository:
    """Repository for analysis settings and result history.

    Args:
        db_path: Path to the SQLite file, or ":memory:" for an
            ephemeral database. Defaults to the standard application
            database location.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._conn: sqlite3.Connection = get_connection(db_path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ResultRepository":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # --- Analysis settings -----------------------------------------------

    def save_settings(
        self,
        case_id: int,
        analysis_type: str,
        tolerance: float | None = None,
        max_iterations: int | None = None,
        extra: dict | None = None,
    ) -> int:
        """Save (or update) the solver settings used for one analysis
        type on one case, e.g. tolerance and max_iterations for
        Newton-Raphson on case 3.

        Only one settings row is kept per (case_id, analysis_type) pair
        -- saving again overwrites the previous settings for that
        combination, since "what tolerance did I last use for load
        flow on this case" is the question this supports, not a full
        history of every value ever tried.
        """
        extra_json = json.dumps(extra or {})
        now = _utc_now()

        with transaction(self._conn) as tx:
            existing = tx.execute(
                "SELECT id FROM analysis_settings WHERE case_id = ? AND "
                "analysis_type = ?",
                (case_id, analysis_type),
            ).fetchone()

            if existing:
                tx.execute(
                    "UPDATE analysis_settings SET tolerance = ?, "
                    "max_iterations = ?, extra_json = ?, updated_at = ? "
                    "WHERE id = ?",
                    (tolerance, max_iterations, extra_json, now, existing["id"]),
                )
                return existing["id"]

            cursor = tx.execute(
                "INSERT INTO analysis_settings (case_id, analysis_type, "
                "tolerance, max_iterations, extra_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (case_id, analysis_type, tolerance, max_iterations, extra_json, now),
            )
            return cursor.lastrowid

    def get_settings(self, case_id: int, analysis_type: str) -> dict | None:
        """Return the saved settings for (case_id, analysis_type), or
        None if none have been saved yet."""
        row = self._conn.execute(
            "SELECT * FROM analysis_settings WHERE case_id = ? AND "
            "analysis_type = ?",
            (case_id, analysis_type),
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["extra"] = json.loads(result.pop("extra_json"))
        return result

    # --- Analysis results / history --------------------------------------

    def save_result(
        self,
        case_id: int,
        analysis_type: str,
        result_data: dict,
        method: str = "",
        converged: bool = True,
    ) -> int:
        """Persist one analysis result, appended to that case's history.

        Unlike settings, EVERY call creates a new row -- "VIEW ANALYSIS
        HISTORY" (Section 16) means the full sequence of past runs is
        kept, not just the most recent one.

        Args:
            case_id: The case this result belongs to.
            analysis_type: e.g. "load_flow", "fault", "stability",
                "distribution".
            result_data: The result payload as a plain dict (typically
                built by calling `dataclasses.asdict()` on a result
                object, or hand-assembled by the caller).
            method: e.g. "Newton-Raphson", "Fast Decoupled", "Three-Phase".
            converged: Whether the analysis converged/succeeded.

        Returns:
            The new result row's id.
        """
        with transaction(self._conn) as tx:
            cursor = tx.execute(
                "INSERT INTO analysis_results (case_id, analysis_type, method, "
                "converged, result_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    case_id, analysis_type, method, int(converged),
                    encode_result(result_data), _utc_now(),
                ),
            )
            return cursor.lastrowid

    def get_result(self, result_id: int) -> dict:
        """Retrieve one result by id, with the payload decoded back
        into Python objects (complex numbers reconstructed, etc.)."""
        row = self._conn.execute(
            "SELECT * FROM analysis_results WHERE id = ?", (result_id,)
        ).fetchone()
        if row is None:
            raise DatabaseError(f"Result {result_id} does not exist.")
        return {
            "id": row["id"],
            "case_id": row["case_id"],
            "analysis_type": row["analysis_type"],
            "method": row["method"],
            "converged": bool(row["converged"]),
            "created_at": row["created_at"],
            "data": decode_result(row["result_json"]),
        }

    def list_results(
        self, case_id: int, analysis_type: str | None = None
    ) -> list[dict]:
        """List result history for a case, newest first (ties broken by id,
        since timestamps only have second resolution).

        Args:
            case_id: The case to list results for.
            analysis_type: If given, restrict to just that type (e.g.
                only "fault" results); otherwise return every type.

        Returns:
            Summary rows (id, analysis_type, method, converged,
            created_at) WITHOUT the full result_json payload -- call
            `get_result` for the full data. Keeping the history list
            lightweight matters once a case has many runs.
        """
        if analysis_type is not None:
            rows = self._conn.execute(
                "SELECT id, case_id, analysis_type, method, converged, "
                "created_at FROM analysis_results WHERE case_id = ? AND "
                "analysis_type = ? ORDER BY created_at DESC, id DESC",
                (case_id, analysis_type),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, case_id, analysis_type, method, converged, "
                "created_at FROM analysis_results WHERE case_id = ? "
                "ORDER BY created_at DESC, id DESC",
                (case_id,),
            ).fetchall()
        return [
            {**dict(row), "converged": bool(row["converged"])} for row in rows
        ]

    def delete_result(self, result_id: int) -> None:
        with transaction(self._conn) as tx:
            cursor = tx.execute(
                "DELETE FROM analysis_results WHERE id = ?", (result_id,)
            )
            if cursor.rowcount == 0:
                raise DatabaseError(f"Cannot delete: result {result_id} does not exist.")
