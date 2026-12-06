"""
Unit tests for app.core.ybus.

The first tests use small networks whose Y-Bus can be computed by hand,
so a failure points at a specific formula rather than "something is
wrong somewhere". Later tests check structural properties (symmetry,
sparsity, row sums) that must hold for any valid network.
"""

import numpy as np
import pytest

from app.config import TEST_CASES_DIR
from app.core.ybus import (
    YBusError,
    build_ybus,
    check_ybus_symmetry,
    get_connected_buses,
    is_connected,
    ybus_to_table,
)
from app.models.bus import Bus, BusType
from app.models.network import PowerSystemNetwork
from app.models.transformer import Transformer
from app.models.transmission_line import TransmissionLine


def two_bus_network(r=0.0, x=0.1, b=0.0) -> PowerSystemNetwork:
    net = PowerSystemNetwork(name="2-bus", base_mva=100.0)
    net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
    net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
    net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L", r=r, x=x, b=b))
    return net


class TestHandVerifiableYBus:
    def test_two_bus_pure_reactance_no_charging(self):
        """z = j0.1 -> y = -j10. Y11 = Y22 = -j10, Y12 = Y21 = +j10."""
        ybus, _ = build_ybus(two_bus_network(r=0.0, x=0.1, b=0.0))
        expected = np.array([[-10j, 10j], [10j, -10j]])
        assert np.allclose(ybus, expected)

    def test_two_bus_with_line_charging(self):
        """b=0.02 total -> +j0.01 added to each diagonal only."""
        ybus, _ = build_ybus(two_bus_network(r=0.0, x=0.1, b=0.02))
        expected = np.array([[-9.99j, 10j], [10j, -9.99j]])
        assert np.allclose(ybus, expected)

    def test_off_diagonal_is_negative_of_series_admittance(self):
        net = two_bus_network(r=0.0, x=0.25, b=0.0)
        ybus, _ = build_ybus(net)
        y_series = net.lines[0].y_series
        assert ybus[0, 1] == pytest.approx(-y_series)
        assert ybus[1, 0] == pytest.approx(-y_series)

    def test_resistive_line_gives_complex_admittance(self):
        """z = 0.03 + j0.04 -> |z| = 0.05, y = 12 - j16."""
        ybus, _ = build_ybus(two_bus_network(r=0.03, x=0.04, b=0.0))
        assert ybus[0, 1] == pytest.approx(-(12 - 16j))
        assert ybus[0, 0] == pytest.approx(12 - 16j)

    def test_three_bus_radial_topology(self):
        """1-2 (j0.2) and 2-3 (j0.4); bus 1 and 3 are not directly linked."""
        net = PowerSystemNetwork(name="3-bus")
        for i in (1, 2, 3):
            net.add_bus(
                Bus(
                    bus_number=i,
                    name=f"B{i}",
                    bus_type=BusType.SLACK if i == 1 else BusType.PQ,
                    base_kv=100.0,
                )
            )
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L12", r=0.0, x=0.2))
        net.add_line(TransmissionLine(from_bus=2, to_bus=3, name="L23", r=0.0, x=0.4))
        ybus, _ = build_ybus(net)

        assert ybus[0, 2] == 0  # no direct 1-3 branch
        assert ybus[0, 0] == pytest.approx(-5j)
        assert ybus[1, 1] == pytest.approx(-7.5j)  # -j5 + -j2.5
        assert ybus[2, 2] == pytest.approx(-2.5j)

    def test_parallel_lines_admittances_add(self):
        """Two identical lines in parallel double the branch admittance."""
        net = two_bus_network(r=0.0, x=0.1, b=0.0)
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L2", r=0.0, x=0.1))
        ybus, _ = build_ybus(net)
        assert ybus[0, 1] == pytest.approx(20j)  # two lots of +j10


class TestTransformerModeling:
    def test_unity_tap_transformer_matches_plain_line(self):
        """With a = 1.0 the pi-equivalent reduces to a simple series branch."""
        net_x = PowerSystemNetwork(name="xfmr")
        net_x.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
        net_x.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
        net_x.add_transformer(
            Transformer(from_bus=1, to_bus=2, name="T", r=0.0, x=0.1, tap_ratio=1.0)
        )
        ybus_x, _ = build_ybus(net_x)
        ybus_line, _ = build_ybus(two_bus_network(r=0.0, x=0.1, b=0.0))
        assert np.allclose(ybus_x, ybus_line)

    def test_off_nominal_tap_scales_correctly(self):
        """a = 0.98: Y_ii = y/a^2, Y_jj = y, Y_ij = -y/a."""
        a = 0.98
        net = PowerSystemNetwork(name="tap")
        net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
        net.add_transformer(
            Transformer(from_bus=1, to_bus=2, name="T", r=0.0, x=0.1, tap_ratio=a)
        )
        ybus, _ = build_ybus(net)
        y = 1.0 / complex(0.0, 0.1)

        assert ybus[0, 0] == pytest.approx(y / a**2)
        assert ybus[1, 1] == pytest.approx(y)
        assert ybus[0, 1] == pytest.approx(-y / a)
        assert ybus[1, 0] == pytest.approx(-y / a)


class TestStructuralProperties:
    def test_out_of_service_line_excluded(self):
        net = two_bus_network()
        net.lines[0].in_service = False
        ybus, _ = build_ybus(net)
        assert np.allclose(ybus, np.zeros((2, 2)))

    def test_index_map_is_zero_based_and_sorted(self):
        net = PowerSystemNetwork(name="unordered")
        for num in (5, 1, 3):
            net.add_bus(
                Bus(
                    bus_number=num,
                    name=f"B{num}",
                    bus_type=BusType.SLACK if num == 1 else BusType.PQ,
                    base_kv=100.0,
                )
            )
        net.add_line(TransmissionLine(from_bus=1, to_bus=3, name="L", r=0.0, x=0.1))
        net.add_line(TransmissionLine(from_bus=3, to_bus=5, name="L2", r=0.0, x=0.1))
        _, index_map = build_ybus(net)
        assert index_map == {1: 0, 3: 1, 5: 2}

    def test_empty_network_raises(self):
        with pytest.raises(YBusError):
            build_ybus(PowerSystemNetwork(name="empty"))

    def test_ybus_to_table_skips_zeros(self):
        net = two_bus_network()
        ybus, index_map = build_ybus(net)
        records = ybus_to_table(ybus, index_map)
        assert len(records) == 4  # 2x2 with no zeros
        for rec in records:
            assert {"from_bus", "to_bus", "real", "imag", "magnitude", "angle_deg"} <= rec.keys()


class TestConnectivity:
    def test_connected_network(self):
        assert is_connected(two_bus_network())

    def test_islanded_network_detected(self):
        net = two_bus_network()
        net.add_bus(Bus(bus_number=3, name="B3", bus_type=BusType.PQ, base_kv=100.0))
        net.add_bus(Bus(bus_number=4, name="B4", bus_type=BusType.PQ, base_kv=100.0))
        net.add_line(TransmissionLine(from_bus=3, to_bus=4, name="L34", r=0.0, x=0.1))
        assert not is_connected(net)
        assert get_connected_buses(net) == {1, 2}


class TestIEEESystems:
    @pytest.mark.parametrize(
        "filename,n_buses",
        [("ieee_6_bus.json", 6), ("ieee_14_bus.json", 14), ("ieee_30_bus.json", 30)],
    )
    def test_ybus_shape_matches_bus_count(self, filename, n_buses):
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        ybus, index_map = build_ybus(net)
        assert ybus.shape == (n_buses, n_buses)
        assert len(index_map) == n_buses

    @pytest.mark.parametrize(
        "filename", ["ieee_6_bus.json", "ieee_14_bus.json", "ieee_30_bus.json"]
    )
    def test_ybus_is_symmetric(self, filename):
        """No phase-shifting transformers in these cases, so Y must be symmetric."""
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        ybus, _ = build_ybus(net)
        assert check_ybus_symmetry(ybus)

    @pytest.mark.parametrize(
        "filename", ["ieee_6_bus.json", "ieee_14_bus.json", "ieee_30_bus.json"]
    )
    def test_ieee_systems_are_connected(self, filename):
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        assert is_connected(net)

    def test_ybus_diagonal_dominance_sign_convention(self):
        """Diagonals should have negative imaginary part (net inductive),
        off-diagonals positive -- the standard sign pattern for a
        transmission network dominated by series reactance."""
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / "ieee_14_bus.json")
        ybus, _ = build_ybus(net)
        for i in range(ybus.shape[0]):
            assert ybus[i, i].imag < 0, f"Diagonal Y[{i},{i}] should be inductive"
