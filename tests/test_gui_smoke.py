"""
GUI smoke tests.

Unlike every other test file in this project, these tests require
PyQt6 and a working Qt platform plugin to actually run -- something the
development sandbox this project was built in could not install (no
network access to fetch PyQt6's binary wheel). They are written to be
run by the STUDENT in their own environment, where `pip install -r
requirements.txt` already succeeds (confirmed working in Phase 1).

Qt's real "offscreen" platform plugin (QT_QPA_PLATFORM=offscreen, set
below before any Qt import) lets these run without an actual display --
useful for running this file in a terminal, over SSH, or in a CI
pipeline, while `run_gui.py` itself still opens a normal visible window
when run normally.

If PyQt6 is not installed, every test in this file is skipped rather
than failing, so `pytest tests/` still runs cleanly for anyone who
hasn't set up the GUI dependencies yet.
"""

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pyqt6 = pytest.importorskip("PyQt6", reason="PyQt6 not installed -- GUI tests skipped")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from app.config import TEST_CASES_DIR  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    """One QApplication for the whole test module (Qt only allows one
    per process)."""
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture
def main_window(qapp, tmp_path, monkeypatch):
    """A fresh MainWindow backed by a throwaway database, so these
    tests never touch the student's real saved cases."""
    import app.config as cfg

    monkeypatch.setattr(cfg, "DATABASE_PATH", tmp_path / "test_gui.db")

    from app.gui.main_window import MainWindow

    window = MainWindow()
    yield window
    window.state.close()


class TestMainWindowConstruction:
    def test_window_constructs_with_all_pages(self, main_window):
        expected_pages = {
            "dashboard", "network_editor", "ybus_zbus", "load_flow",
            "fault", "stability", "distribution", "history",
        }
        assert set(main_window.pages.keys()) == expected_pages

    def test_default_network_is_valid_empty_case(self, main_window):
        assert main_window.state.network.name == "Untitled Case"

    def test_navigation_switches_stack_index(self, main_window):
        main_window.navigate_to("load_flow")
        keys = list(main_window.pages.keys())
        assert main_window.sidebar.currentRow() == keys.index("load_flow")


class TestLoadCaseFlow:
    def test_loading_ieee_case_updates_dashboard(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_14_bus.json")
        assert main_window.state.network.bus_count == 14
        assert "14-Bus" in main_window.pages["dashboard"].title_label.text()

    def test_loading_case_populates_network_editor_tables(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_14_bus.json")
        editor = main_window.pages["network_editor"]
        assert editor.bus_table.rowCount() == 14
        assert editor.line_table.rowCount() == 17
        assert editor.transformer_table.rowCount() == 3

    def test_fault_page_bus_list_matches_network(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_6_bus.json")
        assert main_window.pages["fault"].bus_combo.count() == 6


class TestLoadFlowPage:
    def test_running_load_flow_populates_results(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_14_bus.json")
        page = main_window.pages["load_flow"]
        page._run()
        assert page.results_table.rowCount() == 14
        assert "CONVERGED" in page.status_label.text()

    def test_fast_decoupled_selectable(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_14_bus.json")
        page = main_window.pages["load_flow"]
        page.method_combo.setCurrentIndex(1)  # Fast Decoupled
        page._run()
        assert page.state.last_load_flow_result.method.value == "Fast Decoupled"


class TestFaultPage:
    def test_three_phase_fault_runs(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_6_bus.json")
        page = main_window.pages["fault"]
        page.fault_type_combo.setCurrentIndex(0)
        page._run()
        assert page.state.last_fault_result is not None
        assert page.bus_voltage_table.rowCount() == 6


class TestStabilityPage:
    def test_default_parameters_run_successfully(self, main_window):
        page = main_window.pages["stability"]
        page._run()
        assert page.state.last_stability_result is not None


class TestDistributionPage:
    def test_radial_feeder_runs(self, main_window):
        main_window.state.load_sample_case(
            TEST_CASES_DIR / "sample_radial_feeder_12_bus.json"
        )
        page = main_window.pages["distribution"]
        page._run()
        assert page.results_table.rowCount() == 12


class TestPersistence:
    def test_save_and_reload_case(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_6_bus.json")
        case_id = main_window.state.save_current_case()

        main_window.state.set_network(
            main_window.state.network.__class__(name="blank", base_mva=100.0)
        )
        main_window.state.load_case(case_id)
        assert main_window.state.network.bus_count == 6

    def test_history_page_lists_saved_case(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_6_bus.json")
        main_window.state.save_current_case()
        history_page = main_window.pages["history"]
        history_page.refresh()
        assert history_page.cases_table.rowCount() >= 1


class TestLoadFlowIterationDisplay:
    def test_banner_and_table_show_iterations_for_both_methods(self, main_window):
        main_window.state.load_sample_case(TEST_CASES_DIR / "ieee_14_bus.json")
        page = main_window.pages["load_flow"]
        page._run_both()
        text = page.iter_label.text()
        assert "Newton-Raphson" in text and "Fast Decoupled" in text
        assert "not run yet" not in text
        assert page.compare_table.rowCount() == 2
