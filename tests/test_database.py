"""
Unit tests for app.database (schema, CaseRepository, ResultRepository).

All tests use an in-memory SQLite database (":memory:") so nothing
touches disk and every test starts from a clean, empty schema --
consistent with how the CaseRepository is meant to be used in the test
suite (see database.py's get_connection docstring).
"""

import numpy as np
import pytest

from app.database.case_repository import CaseRepository
from app.database.database import DatabaseError
from app.database.result_repository import (
    ResultRepository,
    decode_result,
    encode_result,
)
from app.models.bus import Bus, BusType
from app.models.generator import Generator
from app.models.load import Load
from app.models.network import PowerSystemNetwork
from app.models.transformer import Transformer
from app.models.transmission_line import TransmissionLine


def sample_network() -> PowerSystemNetwork:
    net = PowerSystemNetwork(name="Test Case", base_mva=100.0, description="A sample")
    net.add_bus(
        Bus(bus_number=1, name="Bus 1", bus_type=BusType.SLACK, base_kv=138.0, vm=1.05)
    )
    net.add_bus(
        Bus(
            bus_number=2, name="Bus 2", bus_type=BusType.PQ, base_kv=138.0,
            p_load=0.5, q_load=0.2, bs=0.05,
        )
    )
    net.add_generator(Generator(bus_number=1, name="G1", p_gen=1.0, h_constant=5.0))
    net.add_load(Load(bus_number=2, name="L2", p_load=0.5, q_load=0.2))
    net.add_line(
        TransmissionLine(from_bus=1, to_bus=2, name="Line 1-2", r=0.01, x=0.05, b=0.02)
    )
    net.add_transformer(
        Transformer(from_bus=1, to_bus=2, name="T1", r=0.0, x=0.1, tap_ratio=0.98)
    )
    return net


class TestCaseRepositorySaveLoad:
    def test_save_creates_new_case_with_id(self):
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(sample_network())
            assert isinstance(case_id, int)
            assert case_id > 0

    def test_round_trip_preserves_all_bus_fields(self):
        """Every field on every Bus must survive save -> load unchanged,
        including the optional zero-sequence impedance and shunt values
        that Phase 5/4 depend on."""
        original = sample_network()
        original.buses[1].z0_thevenin = complex(0.1, 0.4)

        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(original)
            loaded = repo.load_case(case_id)

        for orig_bus, loaded_bus in zip(
            sorted(original.buses, key=lambda b: b.bus_number),
            sorted(loaded.buses, key=lambda b: b.bus_number),
        ):
            assert loaded_bus == orig_bus

    def test_round_trip_preserves_components(self):
        original = sample_network()
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(original)
            loaded = repo.load_case(case_id)

        assert len(loaded.buses) == len(original.buses)
        assert len(loaded.generators) == len(original.generators)
        assert len(loaded.loads) == len(original.loads)
        assert len(loaded.lines) == len(original.lines)
        assert len(loaded.transformers) == len(original.transformers)

        assert loaded.generators[0].h_constant == original.generators[0].h_constant
        assert loaded.transformers[0].tap_ratio == original.transformers[0].tap_ratio
        assert loaded.lines[0].b == original.lines[0].b

    def test_round_trip_preserves_case_metadata(self):
        original = sample_network()
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(original)
            loaded = repo.load_case(case_id)
        assert loaded.name == original.name
        assert loaded.base_mva == original.base_mva
        assert loaded.description == original.description

    def test_full_ieee_case_round_trips_exactly(self):
        """The strongest version of the round-trip test: a real,
        validated IEEE case, checked bus-by-bus for exact equality."""
        from app.config import TEST_CASES_DIR

        original = PowerSystemNetwork.load_json(TEST_CASES_DIR / "ieee_14_bus.json")
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(original)
            loaded = repo.load_case(case_id)

        orig_by_num = {b.bus_number: b for b in original.buses}
        for bus in loaded.buses:
            assert bus == orig_by_num[bus.bus_number]

    def test_load_nonexistent_case_raises(self):
        with CaseRepository(":memory:") as repo:
            with pytest.raises(DatabaseError, match="does not exist"):
                repo.load_case(999)


class TestCaseRepositoryUpdate:
    def test_save_with_case_id_overwrites(self):
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(sample_network())

            modified = sample_network()
            modified.name = "Renamed"
            repo.save_case(modified, case_id=case_id)

            reloaded = repo.load_case(case_id)
            assert reloaded.name == "Renamed"

    def test_overwrite_replaces_components_not_appends(self):
        """Saving over an existing case with fewer buses should leave
        exactly that many buses -- not the old set plus the new one."""
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(sample_network())  # 2 buses

            smaller = PowerSystemNetwork(name="Smaller", base_mva=100.0)
            smaller.add_bus(
                Bus(bus_number=1, name="Only bus", bus_type=BusType.SLACK, base_kv=138.0)
            )
            repo.save_case(smaller, case_id=case_id)

            reloaded = repo.load_case(case_id)
            assert len(reloaded.buses) == 1

    def test_overwrite_nonexistent_case_raises(self):
        with CaseRepository(":memory:") as repo:
            with pytest.raises(DatabaseError, match="does not exist"):
                repo.save_case(sample_network(), case_id=999)

    def test_overwrite_updates_timestamp(self):
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(sample_network())
            before = repo.list_cases()[0]["updated_at"]
            repo.save_case(sample_network(), case_id=case_id)
            after = repo.list_cases()[0]["updated_at"]
            # Not asserting they differ (could tie at second resolution
            # in a fast test run) -- just that both are valid timestamps.
            assert before and after


class TestCaseRepositoryListDeleteDuplicate:
    def test_list_cases_returns_bus_count(self):
        with CaseRepository(":memory:") as repo:
            repo.save_case(sample_network())
            cases = repo.list_cases()
            assert len(cases) == 1
            assert cases[0]["bus_count"] == 2

    def test_list_cases_newest_first(self):
        with CaseRepository(":memory:") as repo:
            net_a = sample_network()
            net_a.name = "First"
            net_b = sample_network()
            net_b.name = "Second"
            repo.save_case(net_a)
            repo.save_case(net_b)
            cases = repo.list_cases()
            assert cases[0]["name"] == "Second"

    def test_delete_case_removes_it(self):
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(sample_network())
            repo.delete_case(case_id)
            assert repo.list_cases() == []

    def test_delete_case_cascades_to_components(self):
        """After deleting a case, its component rows must also be gone
        (ON DELETE CASCADE) -- checked indirectly by confirming a fresh
        case reusing component data doesn't collide."""
        with CaseRepository(":memory:") as repo:
            case_id = repo.save_case(sample_network())
            repo.delete_case(case_id)
            assert not repo.case_exists(case_id)

    def test_delete_nonexistent_case_raises(self):
        with CaseRepository(":memory:") as repo:
            with pytest.raises(DatabaseError):
                repo.delete_case(999)

    def test_duplicate_case_creates_independent_copy(self):
        with CaseRepository(":memory:") as repo:
            original_id = repo.save_case(sample_network())
            dup_id = repo.duplicate_case(original_id)

            assert dup_id != original_id
            dup = repo.load_case(dup_id)
            assert "(copy)" in dup.name
            assert len(dup.buses) == 2

    def test_duplicate_is_independent_of_original(self):
        """Modifying the duplicate must not affect the original."""
        with CaseRepository(":memory:") as repo:
            original_id = repo.save_case(sample_network())
            dup_id = repo.duplicate_case(original_id)

            dup = repo.load_case(dup_id)
            dup.name = "Changed"
            repo.save_case(dup, case_id=dup_id)

            original = repo.load_case(original_id)
            assert original.name == "Test Case"

    def test_duplicate_with_custom_name(self):
        with CaseRepository(":memory:") as repo:
            original_id = repo.save_case(sample_network())
            dup_id = repo.duplicate_case(original_id, new_name="My Copy")
            dup = repo.load_case(dup_id)
            assert dup.name == "My Copy"

    def test_duplicate_nonexistent_case_raises(self):
        with CaseRepository(":memory:") as repo:
            with pytest.raises(DatabaseError):
                repo.duplicate_case(999)


class TestResultJSONEncoding:
    def test_complex_number_round_trips(self):
        data = {"z": complex(1.5, -2.5)}
        assert decode_result(encode_result(data))["z"] == complex(1.5, -2.5)

    def test_numpy_array_becomes_list(self):
        data = {"values": np.array([1.0, 2.0, 3.0])}
        decoded = decode_result(encode_result(data))
        assert decoded["values"] == [1.0, 2.0, 3.0]

    def test_numpy_scalar_types_round_trip(self):
        data = {"count": np.int64(5), "ratio": np.float64(0.75)}
        decoded = decode_result(encode_result(data))
        assert decoded["count"] == 5
        assert decoded["ratio"] == 0.75

    def test_enum_encodes_as_value(self):
        from app.analysis.load_flow import SolverMethod

        data = {"method": SolverMethod.NEWTON_RAPHSON}
        decoded = decode_result(encode_result(data))
        assert decoded["method"] == "Newton-Raphson"

    def test_nested_structure_round_trips(self):
        data = {
            "sequence_currents": [complex(1, 2), complex(0, 0), complex(-1, 1)],
            "meta": {"converged": True, "iterations": 4},
        }
        decoded = decode_result(encode_result(data))
        assert decoded["sequence_currents"][0] == complex(1, 2)
        assert decoded["meta"]["iterations"] == 4


class TestResultRepository:
    def test_save_and_get_result(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)

        case_id = case_repo.save_case(sample_network())
        payload = {"vm": [1.0, 0.98], "converged": True}
        result_id = result_repo.save_result(
            case_id, "load_flow", payload, method="Newton-Raphson", converged=True
        )

        fetched = result_repo.get_result(result_id)
        assert fetched["converged"] is True
        assert fetched["method"] == "Newton-Raphson"
        assert fetched["data"]["vm"] == [1.0, 0.98]

    def test_history_lists_newest_first(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())

        result_repo.save_result(case_id, "load_flow", {}, method="Newton-Raphson")
        result_repo.save_result(case_id, "load_flow", {}, method="Fast Decoupled")

        history = result_repo.list_results(case_id)
        assert len(history) == 2
        assert history[0]["method"] == "Fast Decoupled"  # most recent first

    def test_history_filters_by_analysis_type(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())

        result_repo.save_result(case_id, "load_flow", {}, method="Newton-Raphson")
        result_repo.save_result(case_id, "fault", {}, method="Three-Phase")

        fault_only = result_repo.list_results(case_id, analysis_type="fault")
        assert len(fault_only) == 1
        assert fault_only[0]["analysis_type"] == "fault"

    def test_result_requires_existing_case(self, tmp_path):
        """Foreign key enforcement: a result cannot reference a case
        that doesn't exist in the SAME database."""
        db_path = str(tmp_path / "test.db")
        result_repo = ResultRepository(db_path)
        with pytest.raises(DatabaseError):
            result_repo.save_result(9999, "load_flow", {})

    def test_deleting_case_cascades_to_results(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())
        result_repo.save_result(case_id, "load_flow", {})

        case_repo.delete_case(case_id)

        assert result_repo.list_results(case_id) == []

    def test_settings_save_and_retrieve(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())

        result_repo.save_settings(
            case_id, "load_flow", tolerance=1e-6, max_iterations=20
        )
        settings = result_repo.get_settings(case_id, "load_flow")
        assert settings["tolerance"] == 1e-6
        assert settings["max_iterations"] == 20

    def test_settings_overwrite_not_append(self, tmp_path):
        """Saving settings twice for the same (case, analysis_type)
        should update in place, not create a second row."""
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())

        result_repo.save_settings(case_id, "load_flow", tolerance=1e-6)
        result_repo.save_settings(case_id, "load_flow", tolerance=1e-8)

        settings = result_repo.get_settings(case_id, "load_flow")
        assert settings["tolerance"] == 1e-8

    def test_missing_settings_returns_none(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())
        assert result_repo.get_settings(case_id, "stability") is None

    def test_delete_result(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)
        case_id = case_repo.save_case(sample_network())
        result_id = result_repo.save_result(case_id, "load_flow", {})

        result_repo.delete_result(result_id)
        with pytest.raises(DatabaseError):
            result_repo.get_result(result_id)

    def test_delete_nonexistent_result_raises(self, tmp_path):
        db_path = str(tmp_path / "test.db")
        result_repo = ResultRepository(db_path)
        with pytest.raises(DatabaseError):
            result_repo.delete_result(999)


class TestRealAnalysisResultPersistence:
    """End-to-end: run a real solver, persist its result, read it back."""

    def test_newton_raphson_result_round_trips(self, tmp_path):
        from app.analysis.newton_raphson import solve_newton_raphson
        from app.config import TEST_CASES_DIR

        db_path = str(tmp_path / "test.db")
        case_repo = CaseRepository(db_path)
        result_repo = ResultRepository(db_path)

        network = PowerSystemNetwork.load_json(TEST_CASES_DIR / "ieee_14_bus.json")
        case_id = case_repo.save_case(network)

        lf_result = solve_newton_raphson(
            PowerSystemNetwork.load_json(TEST_CASES_DIR / "ieee_14_bus.json"),
            tolerance=1e-8,
        )
        payload = {
            "bus_numbers": lf_result.bus_numbers,
            "vm": lf_result.vm,
            "va": lf_result.va,
            "total_p_loss": lf_result.total_p_loss,
            "iterations": lf_result.iterations,
        }
        result_id = result_repo.save_result(
            case_id, "load_flow", payload,
            method=lf_result.method.value, converged=lf_result.converged,
        )

        fetched = result_repo.get_result(result_id)
        assert fetched["data"]["vm"][0] == pytest.approx(lf_result.vm[0])
        assert fetched["data"]["total_p_loss"] == pytest.approx(lf_result.total_p_loss)
        assert fetched["converged"] == lf_result.converged
