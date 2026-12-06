"""
Application-wide configuration constants.

Kept deliberately small in Phase 1. GUI-related paths, database paths,
and logging configuration will be extended in later phases (Phase 8: SQLite,
Phase 9: PyQt6 GUI) without needing to touch the computational engine.
"""

from pathlib import Path

# --- Project paths -----------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
TEST_CASES_DIR: Path = PROJECT_ROOT / "test_cases"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DATABASE_PATH: Path = PROJECT_ROOT / "app" / "database" / "power_system.db"

# --- Default numerical settings ----------------------------------------
DEFAULT_BASE_MVA: float = 100.0
DEFAULT_TOLERANCE: float = 1e-6
DEFAULT_MAX_ITERATIONS: int = 20

# --- Application metadata ----------------------------------------------
APP_NAME: str = "Power System Analysis Suite"
APP_VERSION: str = "0.1.0"
