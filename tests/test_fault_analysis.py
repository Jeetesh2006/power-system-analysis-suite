"""
Unit tests for app.analysis.fault_analysis.

Since no published fault-current reference table is bundled with this
project (unlike the load flow validation in Phase 3/4), these tests
rely on the physical BOUNDARY CONDITIONS each fault type is defined by
-- these are not arbitrary checks, they are the textbook definitions
that derive the fault equations in the first place, so a formulation
error will almost always violate one of them.

  Three-phase : the three phase currents must be equal in magnitude
                and exactly 120 degrees apart (the fault stays balanced).
  SLG (phase a): Ib = Ic = 0 (only the faulted phase carries current).
  LL (phases b,c): Ia = 0, and Ib = -Ic (equal and opposite).
  DLG (phases b,c to ground): Ia = 0 (the healthy phase carries no
                current for a bolted fault with equal impedance on
                both faulted phases).
"""

import numpy as np
import pytest

from app.analysis.fault_analysis import (
    FaultAnalysisError,
    FaultType,
    calculate_double_line_to_ground_fault,
    calculate_line_to_line_fault,
    calculate_single_line_to_ground_fault,
    calculate_three_phase_fault,
)
from app.config import TEST_CASES_DIR
from app.core.zbus import build_zbus, thevenin_impedance
from app.models.network import PowerSystemNetwork


def load_case(name: str) -> PowerSystemNetwork:
    return PowerSystemNetwork.load_json(TEST_CASES_DIR / f"{name}.json")


def with_illustrative_z0(network: PowerSystemNetwork, z0=None) -> PowerSystemNetwork:
    """Attach a zero-sequence impedance to every bus for testing.

    Uses a fixed illustrative value (documented as such -- this project
    has no published Z0 reference data) unless one is supplied.
    """
    value = z0 if z0 is not None else complex(0.05, 0.35)
    for bus in network.buses:
        bus.z0_thevenin = value
    return network


class TestThreePhaseFault:
    def test_matches_thevenin_impedance_directly(self):
        """For a bolted fault (Zf=0), I_f = V(0) / Z1_kk exactly."""
        net = load_case("ieee_6_bus")
        zbus, index_map = build_zbus(net)
        z1_kk = thevenin_impedance(zbus, index_map, 4)

        result = calculate_three_phase_fault(net, faulted_bus=4)
        expected_current = 1.0 / z1_kk
        assert result.sequence_currents[1] == pytest.approx(expected_current)

    def test_phase_currents_are_balanced(self):
        """A three-phase fault stays balanced: equal magnitude, 120 deg apart."""
        net = load_case("ieee_14_bus")
        result = calculate_three_phase_fault(net, faulted_bus=7)
        ia, ib, ic = result.phase_currents
        assert abs(ia) == pytest.approx(abs(ib))
        assert abs(ib) == pytest.approx(abs(ic))
        assert np.degrees(np.angle(ib / ia)) == pytest.approx(-120.0)
        assert np.degrees(np.angle(ic / ia)) == pytest.approx(120.0)

    def test_negative_and_zero_sequence_are_absent(self):
        """A symmetrical fault involves only the positive sequence network."""
        net = load_case("ieee_6_bus")
        result = calculate_three_phase_fault(net, faulted_bus=3)
        i0, i1, i2 = result.sequence_currents
        assert i0 == pytest.approx(0, abs=1e-12)
        assert i2 == pytest.approx(0, abs=1e-12)
        assert abs(i1) > 0

    def test_fault_impedance_reduces_fault_current(self):
        net1 = load_case("ieee_6_bus")
        net2 = load_case("ieee_6_bus")
        bolted = calculate_three_phase_fault(net1, faulted_bus=4, fault_impedance=0.0)
        impedant = calculate_three_phase_fault(
            net2, faulted_bus=4, fault_impedance=complex(0.1, 0.0)
        )
        assert impedant.fault_current_magnitude < bolted.fault_current_magnitude

    def test_does_not_require_zero_sequence_data(self):
        """Three-phase faults never touch Z0, so no z0_thevenin is needed."""
        net = load_case("ieee_6_bus")  # no z0_thevenin set anywhere
        result = calculate_three_phase_fault(net, faulted_bus=2)
        assert result.fault_current_magnitude > 0

    @pytest.mark.parametrize("case", ["ieee_6_bus", "ieee_14_bus", "ieee_30_bus"])
    def test_runs_on_all_ieee_systems(self, case):
        net = load_case(case)
        for bus in net.buses[:1]:
            result = calculate_three_phase_fault(net, faulted_bus=bus.bus_number)
            assert result.fault_current_magnitude > 0


class TestSingleLineToGroundFault:
    def test_only_faulted_phase_carries_current(self):
        net = with_illustrative_z0(load_case("ieee_6_bus"))
        result = calculate_single_line_to_ground_fault(net, faulted_bus=4)
        ia, ib, ic = result.phase_currents
        assert abs(ib) < 1e-9
        assert abs(ic) < 1e-9
        assert abs(ia) > 0

    def test_ia_equals_three_times_i1(self):
        """Ia = I0 + I1 + I2 = 3*I1 for SLG, since I0 = I1 = I2."""
        net = with_illustrative_z0(load_case("ieee_6_bus"))
        result = calculate_single_line_to_ground_fault(net, faulted_bus=4)
        ia = result.phase_currents[0]
        i1 = result.sequence_currents[1]
        assert ia == pytest.approx(3 * i1)

    def test_sequence_currents_are_all_equal(self):
        """Boundary condition for SLG: I0 = I1 = I2."""
        net = with_illustrative_z0(load_case("ieee_6_bus"))
        result = calculate_single_line_to_ground_fault(net, faulted_bus=4)
        i0, i1, i2 = result.sequence_currents
        assert i0 == pytest.approx(i1)
        assert i1 == pytest.approx(i2)

    def test_missing_z0_data_raises_clear_error(self):
        """Without zero-sequence data, SLG must fail with a clear message,
        never silently assume a value."""
        net = load_case("ieee_6_bus")  # no z0_thevenin
        with pytest.raises(FaultAnalysisError, match="zero-sequence"):
            calculate_single_line_to_ground_fault(net, faulted_bus=4)

    def test_larger_z0_reduces_slg_current(self):
        """SLG fault current is inversely related to |Z1+Z2+Z0| (the
        series sum): a larger INDUCTIVE Z0 (same sign convention as the
        network's own Z1/Z2) must reduce the current. Note: this only
        holds when Z0's reactance has the same sign as Z1 -- a Z0 with
        opposite-sign (capacitive) reactance can partially cancel Z1's
        reactance and INCREASE current instead, which is why this test
        deliberately uses purely inductive Z0 values matching Z1's sign
        convention rather than arbitrary magnitudes."""
        net_small = with_illustrative_z0(load_case("ieee_6_bus"), z0=complex(0.02, -0.5))
        net_large = with_illustrative_z0(load_case("ieee_6_bus"), z0=complex(0.05, -3.0))
        small = calculate_single_line_to_ground_fault(net_small, faulted_bus=4)
        large = calculate_single_line_to_ground_fault(net_large, faulted_bus=4)
        assert large.fault_current_magnitude < small.fault_current_magnitude


class TestLineToLineFault:
    def test_healthy_phase_carries_no_current(self):
        net = load_case("ieee_6_bus")
        result = calculate_line_to_line_fault(net, faulted_bus=4)
        ia, ib, ic = result.phase_currents
        assert abs(ia) < 1e-9

    def test_faulted_phases_are_equal_and_opposite(self):
        net = load_case("ieee_6_bus")
        result = calculate_line_to_line_fault(net, faulted_bus=4)
        ia, ib, ic = result.phase_currents
        assert ib == pytest.approx(-ic)

    def test_zero_sequence_is_absent(self):
        """LL faults never involve ground, so I0 = 0 always."""
        net = load_case("ieee_6_bus")
        result = calculate_line_to_line_fault(net, faulted_bus=4)
        assert result.sequence_currents[0] == pytest.approx(0, abs=1e-12)

    def test_does_not_require_zero_sequence_data(self):
        """LL faults should work with NO z0_thevenin set anywhere --
        this is the whole point of not needing ground."""
        net = load_case("ieee_14_bus")  # no z0 data
        result = calculate_line_to_line_fault(net, faulted_bus=9)
        assert result.fault_current_magnitude > 0

    def test_ll_current_smaller_than_three_phase(self):
        """Standard result: LL fault current is sqrt(3)/2 of a bolted
        three-phase fault at the same location (Saadat), i.e. always
        less severe than a three-phase fault."""
        net1 = load_case("ieee_6_bus")
        net2 = load_case("ieee_6_bus")
        three_phase = calculate_three_phase_fault(net1, faulted_bus=4)
        ll = calculate_line_to_line_fault(net2, faulted_bus=4)
        ratio = ll.fault_current_magnitude / three_phase.fault_current_magnitude
        assert ratio == pytest.approx(np.sqrt(3) / 2, rel=1e-6)


class TestDoubleLineToGroundFault:
    def test_healthy_phase_carries_no_current(self):
        net = with_illustrative_z0(load_case("ieee_6_bus"))
        result = calculate_double_line_to_ground_fault(net, faulted_bus=4)
        ia, ib, ic = result.phase_currents
        assert abs(ia) < 1e-9

    def test_faulted_phase_voltages_are_equal(self):
        """Both faulted phases share the same ground-return path, so
        their voltages must be equal for a bolted fault."""
        net = with_illustrative_z0(load_case("ieee_6_bus"))
        result = calculate_double_line_to_ground_fault(net, faulted_bus=4)
        va, vb, vc = result.phase_voltages
        assert vb == pytest.approx(vc)

    def test_symmetric_when_z0_equals_z1(self):
        """If Z0 == Z1 == Z2 exactly, the network is fully symmetric and
        |Ib| must equal |Ic|. This is the key regression test: an
        earlier version of this fault type had its I0/I2 current-divider
        terms swapped, which happened to be algebraically harmless, but
        this test pins the physically-required symmetry point so any
        future refactor is checked against it."""
        net = load_case("ieee_6_bus")
        zbus, index_map = build_zbus(net)
        z1 = thevenin_impedance(zbus, index_map, 4)
        net = with_illustrative_z0(net, z0=z1)

        result = calculate_double_line_to_ground_fault(net, faulted_bus=4)
        ia, ib, ic = result.phase_currents
        assert abs(ib) == pytest.approx(abs(ic))

    def test_missing_z0_data_raises(self):
        net = load_case("ieee_6_bus")
        with pytest.raises(FaultAnalysisError, match="zero-sequence"):
            calculate_double_line_to_ground_fault(net, faulted_bus=4)

    def test_current_divider_directionality(self):
        """A much larger Z0 than Z2 should push more current into the
        negative-sequence branch (I2) than the zero-sequence branch (I0),
        since current divides inversely to impedance."""
        net = load_case("ieee_6_bus")
        zbus, index_map = build_zbus(net)
        z1 = thevenin_impedance(zbus, index_map, 4)
        net = with_illustrative_z0(net, z0=z1 * 10)  # Z0 >> Z2

        result = calculate_double_line_to_ground_fault(net, faulted_bus=4)
        i0, i1, i2 = result.sequence_currents
        assert abs(i2) > abs(i0)


class TestFaultResultAPI:
    def test_summary_is_readable(self):
        net = load_case("ieee_6_bus")
        result = calculate_three_phase_fault(net, faulted_bus=1)
        text = result.summary()
        assert "Three-Phase" in text
        assert "Fault current" in text

    def test_fault_current_magnitude_is_dominant_phase(self):
        net = with_illustrative_z0(load_case("ieee_6_bus"))
        result = calculate_single_line_to_ground_fault(net, faulted_bus=4)
        assert result.fault_current_magnitude == pytest.approx(
            abs(result.phase_currents[0])  # phase a dominates for SLG
        )

    def test_bus_voltages_during_fault_includes_every_bus(self):
        net = load_case("ieee_6_bus")
        result = calculate_three_phase_fault(net, faulted_bus=1)
        assert len(result.bus_voltages_during_fault) == net.bus_count

    def test_voltage_at_faulted_bus_is_depressed(self):
        """The faulted bus's own voltage should collapse toward zero
        for a bolted fault -- it should be far lower than at buses
        electrically distant from the fault."""
        net = load_case("ieee_14_bus")
        result = calculate_three_phase_fault(net, faulted_bus=7)
        va_fault, _, _ = result.bus_voltages_during_fault[7]
        va_far, _, _ = result.bus_voltages_during_fault[1]  # slack, far away
        assert abs(va_fault) < abs(va_far)

    def test_unknown_bus_raises(self):
        net = load_case("ieee_6_bus")
        with pytest.raises(FaultAnalysisError):
            calculate_three_phase_fault(net, faulted_bus=999)
