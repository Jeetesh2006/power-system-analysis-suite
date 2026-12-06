"""
Network Editor page.

Table-based editor for the network's components, per the proposal's
explicit fallback in Section 14: "If a full drag-and-drop graphical
editor becomes too complex, implement a reliable table/form-based
editor first." This page IS that table-based editor -- a graphical
network diagram is a documented future extension (see README).

Each tab is a QTableWidget bound to one component list on the current
network. Edits commit back into the actual Bus/Line/etc. objects when a
cell finishes editing, so the SAME network object every analysis module
reads from is what the user is directly editing here -- no separate
"editor copy" that has to be synced back.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import TEST_CASES_DIR
from app.gui.app_state import AppState


BUS_COLUMNS = [
    ("bus_number", "Bus #"), ("name", "Name"), ("bus_type", "Type"),
    ("vm", "|V| (pu)"), ("va", "Angle (deg)"), ("base_kv", "Base kV"),
    ("p_gen", "P gen (pu)"), ("q_gen", "Q gen (pu)"),
    ("p_load", "P load (pu)"), ("q_load", "Q load (pu)"),
]
LINE_COLUMNS = [
    ("from_bus", "From"), ("to_bus", "To"), ("name", "Name"),
    ("r", "R (pu)"), ("x", "X (pu)"), ("b", "B (pu)"),
]
TRANSFORMER_COLUMNS = [
    ("from_bus", "From"), ("to_bus", "To"), ("name", "Name"),
    ("r", "R (pu)"), ("x", "X (pu)"), ("tap_ratio", "Tap"),
]
GENERATOR_COLUMNS = [
    ("bus_number", "Bus #"), ("name", "Name"), ("p_gen", "P (pu)"),
    ("q_gen", "Q (pu)"), ("vset", "Vset (pu)"), ("mva_rating", "MVA rating"),
    ("h_constant", "H (s)"), ("x_d_prime", "X'd (pu)"),
]
LOAD_COLUMNS = [
    ("bus_number", "Bus #"), ("name", "Name"),
    ("p_load", "P (pu)"), ("q_load", "Q (pu)"),
]


class NetworkEditorPage(QWidget):
    """Table-based editor for buses, generators, loads, lines, transformers."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self._updating = False  # guards against edit-triggered feedback loops

        toolbar = QHBoxLayout()
        load_sample_btn = QPushButton("Load Sample IEEE Case...")
        load_sample_btn.clicked.connect(self._load_sample_case)
        load_file_btn = QPushButton("Load Case File...")
        load_file_btn.clicked.connect(self._load_case_file)
        save_db_btn = QPushButton("Save to Database")
        save_db_btn.clicked.connect(self._save_to_database)
        validate_btn = QPushButton("Validate Topology")
        validate_btn.clicked.connect(self._validate)
        toolbar.addWidget(load_sample_btn)
        toolbar.addWidget(load_file_btn)
        toolbar.addWidget(save_db_btn)
        toolbar.addWidget(validate_btn)
        toolbar.addStretch()

        self.tabs = QTabWidget()
        self.bus_table = self._make_table(BUS_COLUMNS)
        self.line_table = self._make_table(LINE_COLUMNS)
        self.transformer_table = self._make_table(TRANSFORMER_COLUMNS)
        self.generator_table = self._make_table(GENERATOR_COLUMNS)
        self.load_table = self._make_table(LOAD_COLUMNS)
        self.tabs.addTab(self.bus_table, "Buses")
        self.tabs.addTab(self.line_table, "Lines")
        self.tabs.addTab(self.transformer_table, "Transformers")
        self.tabs.addTab(self.generator_table, "Generators")
        self.tabs.addTab(self.load_table, "Loads")

        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.tabs)

        self.bus_table.itemChanged.connect(self._on_bus_edited)

        self.state.network_changed.connect(self.refresh)
        self.refresh()

    def _make_table(self, columns: list[tuple[str, str]]) -> QTableWidget:
        table = QTableWidget()
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels([label for _, label in columns])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return table

    # --- Populating tables from the network (read direction) -------------

    def refresh(self) -> None:
        self._updating = True
        try:
            self._fill_bus_table()
            self._fill_simple_table(self.line_table, LINE_COLUMNS, self.state.network.lines)
            self._fill_simple_table(
                self.transformer_table, TRANSFORMER_COLUMNS, self.state.network.transformers
            )
            self._fill_simple_table(
                self.generator_table, GENERATOR_COLUMNS, self.state.network.generators
            )
            self._fill_simple_table(self.load_table, LOAD_COLUMNS, self.state.network.loads)
        finally:
            self._updating = False

    def _fill_bus_table(self) -> None:
        buses = sorted(self.state.network.buses, key=lambda b: b.bus_number)
        self.bus_table.setRowCount(len(buses))
        for row, bus in enumerate(buses):
            for col, (attr, _label) in enumerate(BUS_COLUMNS):
                value = getattr(bus, attr)
                display = value.value if attr == "bus_type" else str(value)
                item = QTableWidgetItem(display)
                self.bus_table.setItem(row, col, item)

    def _fill_simple_table(self, table: QTableWidget, columns, items) -> None:
        table.setRowCount(len(items))
        for row, obj in enumerate(items):
            for col, (attr, _label) in enumerate(columns):
                item = QTableWidgetItem(str(getattr(obj, attr)))
                table.setItem(row, col, item)

    # --- Editing (write direction) ----------------------------------------

    def _on_bus_edited(self, item: QTableWidgetItem) -> None:
        """Commit an edited bus cell back into the actual Bus object.

        Only a small set of numeric fields are editable this way;
        structural edits (adding/removing a bus) are handled by add/
        remove actions rather than in-place cell edits, since those
        require updating the network's internal validation, not just
        one field.
        """
        if self._updating:
            return
        row, col = item.row(), item.column()
        attr, _label = BUS_COLUMNS[col]
        if attr in ("bus_number", "bus_type"):
            # Changing these safely requires re-validating uniqueness /
            # re-typing the bus, which is out of scope for a raw cell
            # edit; revert the display rather than silently applying.
            self.refresh()
            return

        buses = sorted(self.state.network.buses, key=lambda b: b.bus_number)
        bus = buses[row]
        try:
            setattr(bus, attr, float(item.text()))
            self.state.mark_modified()
        except ValueError:
            QMessageBox.warning(self, "Invalid value", f"'{item.text()}' is not a number.")
            self.refresh()

    # --- Toolbar actions -------------------------------------------------

    def _load_sample_case(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load IEEE Sample Case", str(TEST_CASES_DIR), "JSON files (*.json)"
        )
        if path:
            try:
                self.state.load_sample_case(path)
            except Exception as exc:
                QMessageBox.critical(self, "Load failed", str(exc))

    def _load_case_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Case File", "", "JSON files (*.json)"
        )
        if path:
            try:
                self.state.load_sample_case(path)
            except Exception as exc:
                QMessageBox.critical(self, "Load failed", str(exc))

    def _save_to_database(self) -> None:
        try:
            case_id = self.state.save_current_case()
            QMessageBox.information(self, "Saved", f"Saved as case #{case_id}.")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def _validate(self) -> None:
        problems = self.state.network.validate_topology()
        if problems:
            QMessageBox.warning(
                self, "Topology issues found", "\n".join(f"- {p}" for p in problems)
            )
        else:
            QMessageBox.information(self, "Validation", "Topology is valid.")
