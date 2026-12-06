"""
Unit tests for app.core.zbus.

The central correctness property is that Z_bus . Y_bus == I. Beyond
that, these tests check the Thevenin-impedance accessor that the fault
module will depend on, and confirm singular networks fail with a clear
message rather than a raw LinAlgError.
"""

import numpy as np
import pytest

from app.config import TEST_CASES_DIR
from app.core.ybus import build_ybus
from app.core.zbus import (
    ZBusError,
    build_zbus,
    build_zbus_from_ybus,
    thevenin_impedance,
    verify_zbus,
    zbus_to_table,
)
from app.models.bus import Bus, BusType
from app.models.network import PowerSystemNetwork
from app.models.transmission_line import TransmissionLine


def two_bus_with_charging() -> PowerSystemNetwork:
    """A 2-bus network WITH line charging, so Y-Bus is invertible."""
    net = PowerSystemNetwork(name="2-bus", base_mva=100.0)
    net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
    net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
    net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.01, x=0.1, b=0.02))
    return net


class TestInversionCorrectness:
    def test_zbus_times_ybus_is_identity(self):
        net = two_bus_with_charging()
        ybus, _ = build_ybus(net)
        zbus = build_zbus_from_ybus(ybus)
        passed, max_error = verify_zbus(ybus, zbus)
        assert passed
        assert max_error < 1e-9

    def test_build_zbus_wrapper_matches_manual_path(self):
        net = two_bus_with_charging()
        ybus, _ = build_ybus(net)
        zbus_manual = build_zbus_from_ybus(ybus)
        zbus_direct, _ = build_zbus(net)
        assert np.allclose(zbus_manual, zbus_direct)

    def test_zbus_is_symmetric_for_reciprocal_network(self):
        """Inverse of a symmetric matrix is symmetric."""
        zbus, _ = build_zbus(two_bus_with_charging())
        assert np.allclose(zbus, zbus.T)

    def test_zbus_is_dense_even_though_ybus_is_sparse(self):
        """The inverse of a sparse matrix is generally full -- worth
        asserting, since it drives the GUI display decision to show all
        Z-Bus elements rather than filtering zeros."""
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / "ieee_14_bus.json")
        ybus, _ = build_ybus(net)
        zbus, _ = build_zbus(net)
        ybus_zeros = np.count_nonzero(ybus == 0)
        zbus_zeros = np.count_nonzero(zbus == 0)
        assert ybus_zeros > 0
        assert zbus_zeros < ybus_zeros


class TestErrorHandling:
    def test_singular_ybus_raises_descriptive_error(self):
        """A network with no shunt path to ground gives a singular Y-Bus."""
        net = PowerSystemNetwork(name="no ground")
        net.add_bus(Bus(bus_number=1, name="B1", bus_type=BusType.SLACK, base_kv=100.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=100.0))
        net.add_line(
            TransmissionLine(from_bus=1, to_bus=2, name="L", r=0.0, x=0.1, b=0.0)
        )
        with pytest.raises(ZBusError, match="singular|ill-conditioned"):
            build_zbus(net)

    def test_non_square_matrix_raises(self):
        with pytest.raises(ZBusError, match="square"):
            build_zbus_from_ybus(np.zeros((2, 3), dtype=complex))

    def test_thevenin_unknown_bus_raises(self):
        zbus, index_map = build_zbus(two_bus_with_charging())
        with pytest.raises(ZBusError, match="not present"):
            thevenin_impedance(zbus, index_map, bus_number=99)


class TestTheveninImpedance:
    def test_thevenin_returns_diagonal_element(self):
        zbus, index_map = build_zbus(two_bus_with_charging())
        z11 = thevenin_impedance(zbus, index_map, 1)
        assert z11 == pytest.approx(zbus[index_map[1], index_map[1]])

    @pytest.mark.parametrize(
        "filename", ["ieee_6_bus.json", "ieee_14_bus.json", "ieee_30_bus.json"]
    )
    def test_thevenin_impedance_is_inductive_at_every_bus(self, filename):
        """In a transmission network dominated by series reactance, the
        Thevenin impedance seen at each bus should be inductive
        (negative imaginary part in this sign convention). A positive
        value would indicate a data or assembly error."""
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        zbus, index_map = build_zbus(net)
        for bus_number in index_map:
            z_th = thevenin_impedance(zbus, index_map, bus_number)
            assert z_th.imag < 0, f"{filename} bus {bus_number}: Z_th not inductive"


class TestIEEESystems:
    @pytest.mark.parametrize(
        "filename,n_buses",
        [("ieee_6_bus.json", 6), ("ieee_14_bus.json", 14), ("ieee_30_bus.json", 30)],
    )
    def test_zbus_shape(self, filename, n_buses):
        zbus, _ = build_zbus(PowerSystemNetwork.load_json(TEST_CASES_DIR / filename))
        assert zbus.shape == (n_buses, n_buses)

    @pytest.mark.parametrize(
        "filename", ["ieee_6_bus.json", "ieee_14_bus.json", "ieee_30_bus.json"]
    )
    def test_inversion_verified_on_ieee_systems(self, filename):
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / filename)
        ybus, _ = build_ybus(net)
        zbus, _ = build_zbus(net)
        passed, max_error = verify_zbus(ybus, zbus)
        assert passed, f"{filename}: Z*Y != I, max error {max_error:.3e}"

    def test_zbus_to_table_returns_every_element(self):
        net = PowerSystemNetwork.load_json(TEST_CASES_DIR / "ieee_6_bus.json")
        zbus, index_map = build_zbus(net)
        records = zbus_to_table(zbus, index_map)
        assert len(records) == 36  # 6x6, all elements
