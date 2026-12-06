"""
Unit tests for app.analysis.distribution.

Verification approach: rather than relying on a published distribution
benchmark (none is bundled with this project), correctness is checked
two ways:
  1. A 2-bus feeder's converged voltage is compared against a manually
     written, completely independent fixed-point iteration -- the same
     physics, coded a second time from scratch, in the test file.
  2. Kirchhoff's Current Law is checked directly on a branching feeder:
     the current flowing into a junction bus must exactly equal the
     sum of the currents flowing out to its children.
"""

import numpy as np
import pytest

from app.analysis.distribution import (
    DistributionAnalysisError,
    build_feeder_topology,
    solve_radial_distribution,
)
from app.models.bus import Bus, BusType
from app.models.load import Load
from app.models.network import PowerSystemNetwork
from app.models.transmission_line import TransmissionLine


def two_bus_feeder(r=0.01, x=0.02, p_load=0.1, q_load=0.05) -> PowerSystemNetwork:
    net = PowerSystemNetwork(name="2-bus feeder")
    net.add_bus(Bus(bus_number=1, name="Source", bus_type=BusType.SLACK, base_kv=11.0, vm=1.0))
    net.add_bus(Bus(bus_number=2, name="Load bus", bus_type=BusType.PQ, base_kv=11.0))
    net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L12", r=r, x=x))
    net.add_load(Load(bus_number=2, name="Load2", p_load=p_load, q_load=q_load))
    return net


def branching_feeder() -> PowerSystemNetwork:
    """1 (source) -> 2 -> 3
                      -> 4"""
    net = PowerSystemNetwork(name="branching feeder")
    net.add_bus(Bus(bus_number=1, name="Source", bus_type=BusType.SLACK, base_kv=11.0, vm=1.0))
    for i in (2, 3, 4):
        net.add_bus(Bus(bus_number=i, name=f"B{i}", bus_type=BusType.PQ, base_kv=11.0))
    net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L12", r=0.02, x=0.04))
    net.add_line(TransmissionLine(from_bus=2, to_bus=3, name="L23", r=0.03, x=0.05))
    net.add_line(TransmissionLine(from_bus=2, to_bus=4, name="L24", r=0.025, x=0.045))
    net.add_load(Load(bus_number=3, name="L3", p_load=0.08, q_load=0.04))
    net.add_load(Load(bus_number=4, name="L4", p_load=0.06, q_load=0.03))
    return net


class TestFeederTopology:
    def test_identifies_source_as_slack_by_default(self):
        topo = build_feeder_topology(two_bus_feeder())
        assert topo.source_bus == 1

    def test_parent_child_relationships(self):
        topo = build_feeder_topology(branching_feeder())
        assert topo.parent_of[2] == 1
        assert topo.parent_of[3] == 2
        assert topo.parent_of[4] == 2
        assert set(topo.children_of[2]) == {3, 4}
        assert topo.children_of[3] == []

    def test_processing_order_processes_leaves_before_parents(self):
        """Every bus must appear in processing_order AFTER all of its
        own children (so their currents are accumulated first). The
        source bus is excluded from processing_order by design (it is
        never itself processed in the backward sweep, only accumulated
        INTO), so it is treated as coming last for this check."""
        topo = build_feeder_topology(branching_feeder())
        position = {bus: i for i, bus in enumerate(topo.processing_order)}
        source_position = len(topo.processing_order)  # sorts after everything
        for parent, children in topo.children_of.items():
            parent_position = position.get(parent, source_position)
            for child in children:
                assert position[child] < parent_position

    def test_loop_is_detected(self):
        net = PowerSystemNetwork(name="looped")
        net.add_bus(Bus(bus_number=1, name="S", bus_type=BusType.SLACK, base_kv=11.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=11.0))
        net.add_bus(Bus(bus_number=3, name="B3", bus_type=BusType.PQ, base_kv=11.0))
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L12", r=0.01, x=0.02))
        net.add_line(TransmissionLine(from_bus=2, to_bus=3, name="L23", r=0.01, x=0.02))
        net.add_line(TransmissionLine(from_bus=3, to_bus=1, name="L31", r=0.01, x=0.02))
        with pytest.raises(DistributionAnalysisError, match="not radial"):
            build_feeder_topology(net)

    def test_disconnected_bus_is_detected(self):
        net = two_bus_feeder()
        net.add_bus(Bus(bus_number=3, name="Isolated", bus_type=BusType.PQ, base_kv=11.0))
        with pytest.raises(DistributionAnalysisError, match="not reachable"):
            build_feeder_topology(net)

    def test_unknown_source_bus_raises(self):
        with pytest.raises(DistributionAnalysisError):
            build_feeder_topology(two_bus_feeder(), source_bus=999)

    def test_empty_network_raises(self):
        with pytest.raises(DistributionAnalysisError):
            build_feeder_topology(PowerSystemNetwork(name="empty"))


class TestBackwardForwardSweep:
    def test_matches_independent_manual_iteration(self):
        """A second, independently written fixed-point iteration of the
        exact same physics should match the module's result closely."""
        r, x, p_load, q_load = 0.01, 0.02, 0.1, 0.05
        result = solve_radial_distribution(
            two_bus_feeder(r, x, p_load, q_load), tolerance=1e-12, max_iterations=200
        )

        v1 = complex(1.0, 0.0)
        z = complex(r, x)
        s = complex(p_load, q_load)
        v2 = v1
        for _ in range(500):
            i = np.conj(s / v2)
            v2 = v1 - i * z

        assert result.bus_voltages[2] == pytest.approx(v2, abs=1e-8)

    def test_converges(self):
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-8)
        assert result.converged
        assert result.iterations > 0

    def test_voltage_drops_below_source(self):
        """With any real load, the load bus voltage must be lower than
        the source voltage -- current flowing through a resistive/
        reactive branch always causes some drop."""
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-10)
        assert abs(result.bus_voltages[2]) < abs(result.source_voltage)

    def test_losses_are_positive(self):
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-10)
        assert result.total_p_loss > 0
        assert result.total_q_loss > 0

    def test_larger_load_causes_larger_drop(self):
        light = solve_radial_distribution(
            two_bus_feeder(p_load=0.02, q_load=0.01), tolerance=1e-10
        )
        heavy = solve_radial_distribution(
            two_bus_feeder(p_load=0.3, q_load=0.15), tolerance=1e-10
        )
        assert heavy.voltage_drop_percent_at(2) > light.voltage_drop_percent_at(2)

    def test_zero_load_gives_zero_drop(self):
        """With no load anywhere, no current flows, so every bus should
        sit exactly at the source voltage."""
        result = solve_radial_distribution(
            two_bus_feeder(p_load=0.0, q_load=0.0), tolerance=1e-12
        )
        assert abs(result.bus_voltages[2]) == pytest.approx(abs(result.source_voltage))
        assert result.total_p_loss == pytest.approx(0.0, abs=1e-12)

    def test_kcl_holds_at_branching_bus(self):
        """The current flowing INTO a junction bus must exactly equal
        the sum of currents flowing OUT to each of its children --
        Kirchhoff's Current Law, checked directly against the sweep's
        own output rather than assumed."""
        result = solve_radial_distribution(branching_feeder(), tolerance=1e-10)
        i_in = next(b.current for b in result.branches if b.from_bus == 1 and b.to_bus == 2)
        i_out_3 = next(b.current for b in result.branches if b.to_bus == 3)
        i_out_4 = next(b.current for b in result.branches if b.to_bus == 4)
        assert i_in == pytest.approx(i_out_3 + i_out_4, abs=1e-8)

    def test_farther_bus_has_lower_voltage(self):
        """On a feeder with loads only at the leaves, the electrically
        farthest bus (more series impedance from source) should show
        at least as much voltage drop as a nearer bus."""
        result = solve_radial_distribution(branching_feeder(), tolerance=1e-10)
        assert result.voltage_drop_percent_at(3) > result.voltage_drop_percent_at(2)
        assert result.voltage_drop_percent_at(4) > result.voltage_drop_percent_at(2)

    def test_non_radial_network_rejected_at_solve_time(self):
        net = PowerSystemNetwork(name="looped")
        net.add_bus(Bus(bus_number=1, name="S", bus_type=BusType.SLACK, base_kv=11.0))
        net.add_bus(Bus(bus_number=2, name="B2", bus_type=BusType.PQ, base_kv=11.0))
        net.add_bus(Bus(bus_number=3, name="B3", bus_type=BusType.PQ, base_kv=11.0))
        net.add_line(TransmissionLine(from_bus=1, to_bus=2, name="L12", r=0.01, x=0.02))
        net.add_line(TransmissionLine(from_bus=2, to_bus=3, name="L23", r=0.01, x=0.02))
        net.add_line(TransmissionLine(from_bus=3, to_bus=1, name="L31", r=0.01, x=0.02))
        with pytest.raises(DistributionAnalysisError):
            solve_radial_distribution(net)

    def test_invalid_tolerance_rejected(self):
        with pytest.raises(DistributionAnalysisError):
            solve_radial_distribution(two_bus_feeder(), tolerance=0.0)

    def test_invalid_iteration_limit_rejected(self):
        with pytest.raises(DistributionAnalysisError):
            solve_radial_distribution(two_bus_feeder(), max_iterations=0)

    def test_high_r_over_x_ratio_still_converges(self):
        """The whole point of this method (vs. Fast Decoupled) is that
        it does not require X >> R. A feeder with R > X should still
        converge reliably."""
        result = solve_radial_distribution(
            two_bus_feeder(r=0.5, x=0.05, p_load=0.1, q_load=0.02),
            tolerance=1e-8,
        )
        assert result.converged


class TestResultAPI:
    def test_summary_is_readable(self):
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-10)
        text = result.summary()
        assert "CONVERGED" in text
        assert "Min voltage" in text

    def test_min_voltage_is_the_load_bus_on_simple_feeder(self):
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-10)
        bus, voltage = result.min_voltage()
        assert bus == 2

    def test_unknown_bus_raises(self):
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-10)
        with pytest.raises(DistributionAnalysisError):
            result.voltage_magnitude_at(999)

    def test_branch_p_loss_matches_i_squared_r(self):
        result = solve_radial_distribution(two_bus_feeder(), tolerance=1e-10)
        branch = result.branches[0]
        expected = (abs(branch.current) ** 2) * branch.impedance.real
        assert branch.p_loss == pytest.approx(expected)
