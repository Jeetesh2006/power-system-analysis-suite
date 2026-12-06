"""
History page.

Two panels: saved cases in the database (with load/duplicate/delete),
and the analysis result history for whichever case is currently loaded
-- "VIEW ANALYSIS HISTORY" from Section 16.
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

from app.database.database import DatabaseError
from app.gui.app_state import AppState


class HistoryPage(QWidget):
    """Browse saved cases and view analysis history for the current one."""

    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state

        cases_label = QLabel("Saved Cases")
        cases_label.setStyleSheet("font-weight: 600; font-size: 14px;")
        self.cases_table = QTableWidget()
        case_headers = ["ID", "Name", "Buses", "Updated"]
        self.cases_table.setColumnCount(len(case_headers))
        self.cases_table.setHorizontalHeaderLabels(case_headers)
        self.cases_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.cases_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        case_buttons = QHBoxLayout()
        load_btn = QPushButton("Load Selected")
        load_btn.clicked.connect(self._load_selected_case)
        duplicate_btn = QPushButton("Duplicate")
        duplicate_btn.clicked.connect(self._duplicate_selected_case)
        delete_btn = QPushButton("Delete")
        delete_btn.clicked.connect(self._delete_selected_case)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)
        case_buttons.addWidget(load_btn)
        case_buttons.addWidget(duplicate_btn)
        case_buttons.addWidget(delete_btn)
        case_buttons.addWidget(refresh_btn)
        case_buttons.addStretch()

        cases_panel = QVBoxLayout()
        cases_panel.addWidget(cases_label)
        cases_panel.addWidget(self.cases_table)
        cases_panel.addLayout(case_buttons)
        cases_widget = QWidget()
        cases_widget.setLayout(cases_panel)

        history_label = QLabel("Analysis History (current case)")
        history_label.setStyleSheet("font-weight: 600; font-size: 14px;")
        self.history_table = QTableWidget()
        history_headers = ["ID", "Type", "Method", "Converged", "When"]
        self.history_table.setColumnCount(len(history_headers))
        self.history_table.setHorizontalHeaderLabels(history_headers)
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        history_panel = QVBoxLayout()
        history_panel.addWidget(history_label)
        history_panel.addWidget(self.history_table)
        history_widget = QWidget()
        history_widget.setLayout(history_panel)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(cases_widget)
        splitter.addWidget(history_widget)

        layout = QVBoxLayout(self)
        layout.addWidget(splitter)

        self.state.network_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        cases = self.state.case_repo.list_cases()
        self.cases_table.setRowCount(len(cases))
        for row, case in enumerate(cases):
            values = [
                str(case["id"]), case["name"], str(case["bus_count"]),
                case["updated_at"],
            ]
            for col, value in enumerate(values):
                self.cases_table.setItem(row, col, QTableWidgetItem(value))

        if self.state.current_case_id is not None:
            history = self.state.result_repo.list_results(self.state.current_case_id)
        else:
            history = []
        self.history_table.setRowCount(len(history))
        for row, entry in enumerate(history):
            values = [
                str(entry["id"]), entry["analysis_type"], entry["method"],
                "yes" if entry["converged"] else "no", entry["created_at"],
            ]
            for col, value in enumerate(values):
                self.history_table.setItem(row, col, QTableWidgetItem(value))

    def _selected_case_id(self) -> int | None:
        row = self.cases_table.currentRow()
        if row < 0:
            return None
        item = self.cases_table.item(row, 0)
        return int(item.text()) if item else None

    def _load_selected_case(self) -> None:
        case_id = self._selected_case_id()
        if case_id is None:
            QMessageBox.information(self, "No selection", "Select a case first.")
            return
        try:
            self.state.load_case(case_id)
        except DatabaseError as exc:
            QMessageBox.critical(self, "Load failed", str(exc))

    def _duplicate_selected_case(self) -> None:
        case_id = self._selected_case_id()
        if case_id is None:
            QMessageBox.information(self, "No selection", "Select a case first.")
            return
        try:
            self.state.case_repo.duplicate_case(case_id)
            self.refresh()
        except DatabaseError as exc:
            QMessageBox.critical(self, "Duplicate failed", str(exc))

    def _delete_selected_case(self) -> None:
        case_id = self._selected_case_id()
        if case_id is None:
            QMessageBox.information(self, "No selection", "Select a case first.")
            return
        confirm = QMessageBox.question(
            self, "Confirm delete",
            f"Delete case #{case_id} and all of its analysis history? "
            f"This cannot be undone.",
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        try:
            self.state.case_repo.delete_case(case_id)
            if self.state.current_case_id == case_id:
                self.state.current_case_id = None
            self.refresh()
        except DatabaseError as exc:
            QMessageBox.critical(self, "Delete failed", str(exc))
