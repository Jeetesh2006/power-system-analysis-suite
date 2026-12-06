"""
Unit tests for app.models (Bus, Generator, Load, TransmissionLine,
Transformer, PowerSystemNetwork).

Covers construction, validation rules from Section 18 of the proposal
(duplicate bus numbers, disconnected buses, invalid topology), and
round-trip JSON serialization used by the case-file save/load feature.
"""

import json

import pytest

from app.models.bus import Bus, BusType
from app.models.generator import Generator
from app.models.load import Load
from app.models.transmission_line import TransmissionLine
from app.models.transformer import Transformer
from app.models.network import PowerSystemNetwork, NetworkValidationError


def make_minimal_network() -> PowerSystemNetwork:
    net = PowerSystemNetwork(name="Test Network", base_mva=100.0)
    net.add_bus(Bus(bus_number=1, name="Bus 1", bus_type=BusType.SLACK, base_kv=138.0))
    net.add_bus(Bus(bus_number=2, name="Bus 2", bus_type=BusType.PQ, base_kv=138.0))
    net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="Line 1-2", r=0.01, x=0.05, b=0.01))
    return net


class TestBus:
    def test_valid_bus_construction(self):
        bus = Bus(bus_number=1, name="Bus 1", bus_type=BusType.SLACK, base_kv=138.0)
        assert bus.bus_number == 1
        assert bus.bus_type is BusType.SLACK

    def test_rejects_nonpositive_bus_number(self):
        with pytest.raises(ValueError):
            Bus(bus_number=0, name="Bad", bus_type=BusType.PQ, base_kv=138.0)

    def test_rejects_nonpositive_base_kv(self):
        with pytest.raises(ValueError):
            Bus(bus_number=1, name="Bad", bus_type=BusType.PQ, base_kv=0.0)

    def test_net_p_and_q(self):
        bus = Bus(
            bus_number=1, name="B", bus_type=BusType.PQ, base_kv=138.0,
            p_gen=1.0, p_load=0.4, q_gen=0.5, q_load=0.1,
        )
        assert bus.net_p == pytest.approx(0.6)
        assert bus.net_q == pytest.approx(0.4)

    def test_dict_round_trip(self):
        bus = Bus(bus_number=3, name="B3", bus_type=BusType.PV, base_kv=132.0, vm=1.02)
        restored = Bus.from_dict(bus.to_dict())
        assert restored == bus


class TestTransmissionLine:
    def test_rejects_self_loop(self):
        with pytest.raises(ValueError):
            TransmissionLine(from_bus=1, to_bus=1, name="Bad", r=0.01, x=0.05)

    def test_rejects_zero_impedance(self):
        with pytest.raises(ValueError):
            TransmissionLine(from_bus=1, to_bus=2, name="Bad", r=0.0, x=0.0)

    def test_series_admittance(self):
        line = TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.0, x=0.1)
        assert line.y_series == pytest.approx(complex(0.0, -10.0))


class TestTransformer:
    def test_rejects_self_loop(self):
        with pytest.raises(ValueError):
            Transformer(from_bus=1, to_bus=1, name="Bad", r=0.0, x=0.1)

    def test_rejects_nonpositive_tap(self):
        with pytest.raises(ValueError):
            Transformer(from_bus=1, to_bus=2, name="T", r=0.0, x=0.1, tap_ratio=0.0)


class TestPowerSystemNetwork:
    def test_add_bus_and_lookup(self):
        net = make_minimal_network()
        assert net.bus_count == 2
        assert net.get_bus(1).bus_type is BusType.SLACK
        assert net.get_bus(99) is None

    def test_duplicate_bus_number_rejected(self):
        net = make_minimal_network()
        with pytest.raises(NetworkValidationError):
            net.add_bus(Bus(bus_number=1, name="Dup", bus_type=BusType.PQ, base_kv=138.0))

    def test_line_to_nonexistent_bus_rejected(self):
        net = make_minimal_network()
        with pytest.raises(NetworkValidationError):
            net.add_line(TransmissionLine(from_bus=1, to_bus=99, name="Bad", r=0.01, x=0.05))

    def test_remove_bus_cascades(self):
        net = make_minimal_network()
        net.add_load(Load(bus_number=2, name="Load 2", p_load=0.5, q_load=0.1))
        net.remove_bus(2)
        assert net.get_bus(2) is None
        assert net.loads == []
        assert net.lines == []

    def test_validate_topology_no_slack(self):
        net = PowerSystemNetwork(name="No Slack")
        net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.PQ, base_kv=138.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=138.0))
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.01, x=0.05))
        problems = net.validate_topology()
        assert any("SLACK" in p for p in problems)

    def test_validate_topology_isolated_bus(self):
        net = make_minimal_network()
        net.add_bus(Bus(bus_number=3, name="Isolated", bus_type=BusType.PQ, base_kv=138.0))
        problems = net.validate_topology()
        assert any("isolated" in p.lower() or "3" in p for p in problems)

    def test_validate_topology_clean_network_passes(self):
        net = make_minimal_network()
        net.get_bus(1)  # sanity
        assert net.is_valid()

    def test_json_round_trip(self, tmp_path):
        net = make_minimal_network()
        net.add_generator(Generator(bus_number=1, name="G1", p_gen=1.0))
        path = tmp_path / "case.json"
        net.save_json(path)

        loaded = PowerSystemNetwork.load_json(path)
        assert loaded.name == net.name
        assert loaded.bus_count == net.bus_count
        assert len(loaded.generators) == 1
        assert loaded.generators[0].name == "G1"

    def test_load_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PowerSystemNetwork.load_json(tmp_path / "does_not_exist.json")


class TestIEEETestCases:
    """Smoke tests that the shipped IEEE case files load and validate."""

    @pytest.mark.parametrize(
        "filename,expected_buses",
        [
            ("ieee_6_bus.json", 6),
            ("ieee_14_bus.json", 14),
            ("ieee_30_bus.json", 30),
        ],
    )
    def test_case_loads_with_correct_bus_count(self, filename, expected_buses):
        from app.config import TEST_CASES_DIR

        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        assert net.bus_count == expected_buses

    @pytest.mark.parametrize(
        "filename", ["ieee_6_bus.json", "ieee_14_bus.json", "ieee_30_bus.json"]
    )
    def test_case_has_exactly_one_slack_bus(self, filename):
        from app.config import TEST_CASES_DIR

        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        slack_buses = [b for b in net.buses if b.bus_type is BusType.SLACK]
        assert len(slack_buses) == 1

    @pytest.mark.parametrize(
        "filename", ["ieee_6_bus.json", "ieee_14_bus.json", "ieee_30_bus.json"]
    )
    def test_case_topology_is_valid(self, filename):
        from app.config import TEST_CASES_DIR

        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        problems = net.validate_topology()
        assert problems == [], f"{filename} failed validation: {problems}"
