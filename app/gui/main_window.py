"""
Main application window.

Assembles every page behind a sidebar navigation list and a
QStackedWidget content area, per the layout sketched in Section 13 of
the proposal:

    | File | Network | Analysis | Tools | Help  |
    | Sidebar | Main Workspace                  |
    | Status Bar: System Ready                   |

The window itself holds no analysis logic -- it only wires the shared
AppState to each page and switches which page is visible. This keeps
the "no mathematical calculations inside GUI button callbacks" rule
from Section 3 honest: every Run/Calculate button lives on its own page
and calls straight into app.analysis / app.core, never into
main_window.py.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QStatusBar,
    QWidget,
)

from app.config import APP_NAME, APP_VERSION, TEST_CASES_DIR
from app.gui.app_state import AppState
from app.gui.pages.dashboard_page import DashboardPage
from app.gui.pages.distribution_page import DistributionPage
from app.gui.pages.fault_page import FaultPage
from app.gui.pages.history_page import HistoryPage
from app.gui.pages.load_flow_page import LoadFlowPage
from app.gui.pages.network_editor_page import NetworkEditorPage
from app.gui.pages.stability_page import StabilityPage
from app.gui.pages.ybus_zbus_page import YBusZBusPage

# (internal page key, sidebar label, page-constructor)
PAGE_DEFINITIONS = [
    ("dashboard", "Dashboard", DashboardPage),
    ("network_editor", "Network Editor", NetworkEditorPage),
    ("ybus_zbus", "Y-Bus / Z-Bus", YBusZBusPage),
    ("load_flow", "Load Flow", LoadFlowPage),
    ("fault", "Fault Analysis", FaultPage),
    ("stability", "Stability", StabilityPage),
    ("distribution", "Distribution", DistributionPage),
    ("history", "History / Cases", HistoryPage),
]


class MainWindow(QMainWindow):
    """The application's top-level window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1200, 800)

        self.state = AppState()

        self.sidebar = QListWidget()
        self.sidebar.setFixedWidth(180)
        self.sidebar.setStyleSheet(
            "QListWidget { background-color: #21295c; color: white; "
            "border: none; font-size: 13px; }"
            "QListWidget::item { padding: 12px; }"
            "QListWidget::item:selected { background-color: #1c7293; }"
        )

        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {}
        for key, label, page_cls in PAGE_DEFINITIONS:
            if key == "dashboard":
                page = page_cls(self.state, self.navigate_to)
            else:
                page = page_cls(self.state)
            self.pages[key] = page
            self.stack.addWidget(page)
            self.sidebar.addItem(QListWidgetItem(label))

        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.sidebar.setCurrentRow(0)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.sidebar)
        layout.addWidget(self.stack)
        self.setCentralWidget(central)

        self._build_menu_bar()

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("System Ready")
        self.state.network_changed.connect(self._update_status_bar)
        self.state.network_modified.connect(self._update_status_bar)
        self._update_status_bar()

    # --- Navigation --------------------------------------------------------

    def navigate_to(self, page_key: str) -> None:
        """Switch the visible page. Used by the Dashboard's shortcut
        buttons and available for any future cross-page navigation."""
        keys = [key for key, _label, _cls in PAGE_DEFINITIONS]
        if page_key in keys:
            self.sidebar.setCurrentRow(keys.index(page_key))

    # --- Menu bar ------------------------------------------------------

    def _build_menu_bar(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("&File")
        new_action = QAction("New Case", self)
        new_action.triggered.connect(self._new_case)
        open_action = QAction("Open Case File...", self)
        open_action.triggered.connect(self._open_case_file)
        save_action = QAction("Save to Database", self)
        save_action.triggered.connect(self._save_case)
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(new_action)
        file_menu.addAction(open_action)
        file_menu.addAction(save_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

        network_menu = menu_bar.addMenu("&Network")
        editor_action = QAction("Open Network Editor", self)
        editor_action.triggered.connect(lambda: self.navigate_to("network_editor"))
        network_menu.addAction(editor_action)

        analysis_menu = menu_bar.addMenu("&Analysis")
        for key, label, _cls in PAGE_DEFINITIONS[2:-1]:  # ybus_zbus .. distribution
            action = QAction(label, self)
            action.triggered.connect(lambda _checked, k=key: self.navigate_to(k))
            analysis_menu.addAction(action)

        tools_menu = menu_bar.addMenu("&Tools")
        history_action = QAction("Analysis History", self)
        history_action.triggered.connect(lambda: self.navigate_to("history"))
        tools_menu.addAction(history_action)

        help_menu = menu_bar.addMenu("&Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    # --- File menu actions -----------------------------------------------

    def _new_case(self) -> None:
        from app.models.network import PowerSystemNetwork

        if self.state.unsaved_changes:
            confirm = QMessageBox.question(
                self, "Unsaved changes",
                "The current case has unsaved changes. Discard them?",
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
        self.state.set_network(PowerSystemNetwork(name="Untitled Case", base_mva=100.0))
        self.navigate_to("network_editor")

    def _open_case_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Case File", str(TEST_CASES_DIR), "JSON files (*.json)"
        )
        if path:
            try:
                self.state.load_sample_case(path)
            except Exception as exc:
                QMessageBox.critical(self, "Open failed", str(exc))

    def _save_case(self) -> None:
        try:
            case_id = self.state.save_current_case()
            self.status_bar.showMessage(f"Saved as case #{case_id}", 5000)
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def _show_about(self) -> None:
        QMessageBox.information(
            self, "About",
            f"{APP_NAME} v{APP_VERSION}\n\n"
            "An integrated tool for power system modeling, load flow, "
            "fault, and stability analysis.\n\n"
            "Built with Python, PyQt6, NumPy, SciPy, Matplotlib, and SQLite.",
        )

    def _update_status_bar(self) -> None:
        name = self.state.network.name
        unsaved = " (unsaved changes)" if self.state.unsaved_changes else ""
        self.status_bar.showMessage(f"Current case: {name}{unsaved}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.state.unsaved_changes:
            confirm = QMessageBox.question(
                self, "Unsaved changes",
                "You have unsaved changes. Exit without saving?",
            )
            if confirm != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self.state.close()
        event.accept()
