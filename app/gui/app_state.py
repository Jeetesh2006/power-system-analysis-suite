"""
Shared GUI application state.

Every page (Network Editor, Y-Bus/Z-Bus, Load Flow, Fault, Stability,
Distribution, History) reads from and, where applicable, writes to ONE
AppState instance owned by the MainWindow. This is the GUI-layer
expression of the same principle the data model was built around back
in Phase 1: one PowerSystemNetwork flows unchanged through every
analysis module, rather than each screen keeping its own copy.

AppState is a QObject so it can emit Qt signals when the current
network changes -- every page connects to `network_changed` and
refreshes itself, rather than the MainWindow having to manually push
updates into each page individually.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from app.config import DATABASE_PATH
from app.database.case_repository import CaseRepository
from app.database.result_repository import ResultRepository
from app.models.network import PowerSystemNetwork


class AppState(QObject):
    """Holds the currently loaded network and the shared repositories.

    Signals:
        network_changed: emitted whenever `network` is replaced (a new
            case loaded, a fresh blank network started, or a case
            reloaded from the database). Pages connect to this to
            refresh their displayed data.
        network_modified: emitted when the CURRENT network's contents
            change without being replaced outright (e.g. a bus edited
            in place). Distinguished from network_changed so a page
            that only cares about "is there unsaved work" doesn't need
            to re-fetch everything on every keystroke.
    """

    network_changed = pyqtSignal()
    network_modified = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.network: PowerSystemNetwork = PowerSystemNetwork(
            name="Untitled Case", base_mva=100.0
        )
        self.current_case_id: int | None = None
        self.case_repo = CaseRepository(DATABASE_PATH)
        self.result_repo = ResultRepository(DATABASE_PATH)
        self.unsaved_changes: bool = False

        # Cache of the most recent result from each analysis type, kept
        # in memory (not just in the database) so pages like Fault or
        # Stability can immediately show "based on the load flow you
        # just ran" without a round trip through SQLite.
        self.last_load_flow_result = None
        self.last_fault_result = None
        self.last_stability_result = None
        self.last_distribution_result = None

    def set_network(self, network: PowerSystemNetwork, case_id: int | None = None) -> None:
        """Replace the current network entirely and notify every page."""
        self.network = network
        self.current_case_id = case_id
        self.unsaved_changes = False
        self.last_load_flow_result = None
        self.last_fault_result = None
        self.last_stability_result = None
        self.last_distribution_result = None
        self.network_changed.emit()

    def mark_modified(self) -> None:
        """Flag that the in-memory network differs from what's saved."""
        self.unsaved_changes = True
        self.network_modified.emit()

    def load_case(self, case_id: int) -> None:
        network = self.case_repo.load_case(case_id)
        self.set_network(network, case_id=case_id)

    def save_current_case(self) -> int:
        """Save the current network, creating a new case if none is
        associated yet, or overwriting the associated one otherwise.

        Returns:
            The case id (new or existing).
        """
        if self.current_case_id is not None and self.case_repo.case_exists(
            self.current_case_id
        ):
            self.case_repo.save_case(self.network, case_id=self.current_case_id)
        else:
            self.current_case_id = self.case_repo.save_case(self.network)
        self.unsaved_changes = False
        return self.current_case_id

    def load_sample_case(self, json_path: str | Path) -> None:
        """Load one of the bundled IEEE test cases (or any case file)
        directly from JSON, without going through the database."""
        network = PowerSystemNetwork.load_json(json_path)
        self.set_network(network, case_id=None)

    def close(self) -> None:
        self.case_repo.close()
        self.result_repo.close()
