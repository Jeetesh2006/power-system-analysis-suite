"""
Unit tests for app.analysis.stability.

Two kinds of verification here:
1. Physical sanity checks against the swing equation's known behaviour
   (equilibrium exists, short faults are stable, long faults are not).
2. A cross-check between two INDEPENDENTLY implemented methods: the
   equal-area criterion (pure algebra/quadrature, no time integration)
   and time-domain numerical integration. Agreement between two
   different mathematical approaches is meaningful evidence neither has
   a hidden error -- exactly the same logic used for the Newton-Raphson
   vs Fast Decoupled cross-check in Phase 3/4.
"""

import math

import numpy as np
import pytest

from app.analysis.stability import (
    EqualAreaResult,
    StabilityError,
    StabilityStatus,
    SwingEquationParams,
    equal_area_criterion,
    find_critical_clearing_angle,
    find_critical_clearing_time,
    power_angle_curve,
    simulate_swing_equation,
)


def default_params(**overrides) -> SwingEquationParams:
    base = dict(
        h_constant=5.0,
        p_mechanical=0.8,
        e_internal=1.2,
        x_prefault=0.65,
        x_fault=50.0,
        x_postfault=0.8,
        frequency_hz=50.0,
    )
    base.update(overrides)
    return SwingEquationParams(**base)


class TestSwingEquationParams:
    def test_p_max_formula(self):
        """P_max = E' * V_inf / X, with V_inf = 1.0 pu."""
        params = default_params(e_internal=1.2)
        assert params.p_max(0.6) == pytest.approx(1.2 / 0.6)

    def test_p_max_zero_for_zero_reactance(self):
        """A bolted terminal fault (x -> 0) gives P_e = 0, not infinity."""
        params = default_params()
        assert params.p_max(0.0) == 0.0

    def test_equilibrium_angle_satisfies_power_balance(self):
        """At the equilibrium angle, P_e(delta_0) must equal P_m exactly."""
        params = default_params()
        delta_0 = params.equilibrium_angle(params.x_prefault)
        p_e = params.electrical_power(delta_0, params.x_prefault)
        assert p_e == pytest.approx(params.p_mechanical)

    def test_equilibrium_angle_in_first_quadrant(self):
        """The stable pre-fault equilibrium is always between 0 and 90 deg."""
        params = default_params()
        delta_0 = params.equilibrium_angle(params.x_prefault)
        assert 0 < delta_0 < math.pi / 2

    def test_impossible_power_transfer_raises(self):
        """P_mechanical exceeding P_max at any reactance has no equilibrium."""
        params = default_params(p_mechanical=10.0)
        with pytest.raises(StabilityError, match="No equilibrium"):
            params.equilibrium_angle(params.x_prefault)

    def test_rejects_invalid_parameters(self):
        with pytest.raises(StabilityError):
            default_params(h_constant=0.0)
        with pytest.raises(StabilityError):
            default_params(e_internal=-1.0)
        with pytest.raises(StabilityError):
            default_params(x_prefault=-0.1)
        with pytest.raises(StabilityError):
            default_params(frequency_hz=0.0)


class TestSwingEquationIntegration:
    def test_short_clearing_time_is_stable(self):
        """A fault cleared quickly should not cause loss of synchronism."""
        params = default_params()
        curve = simulate_swing_equation(params, clearing_time=0.05, simulation_time=2.0)
        assert curve.status is StabilityStatus.STABLE
        assert curve.max_angle_deg < 180.0

    def test_long_clearing_time_is_unstable(self):
        """A fault held too long should cause loss of synchronism."""
        params = default_params()
        curve = simulate_swing_equation(params, clearing_time=0.5, simulation_time=2.0)
        assert curve.status is StabilityStatus.UNSTABLE
        assert curve.max_angle_deg > 180.0

    def test_rotor_starts_at_equilibrium_angle(self):
        params = default_params()
        curve = simulate_swing_equation(params, clearing_time=0.1, simulation_time=1.0)
        expected_delta_0 = params.equilibrium_angle(params.x_prefault)
        assert curve.delta[0] == pytest.approx(expected_delta_0)

    def test_rotor_starts_at_synchronous_speed(self):
        """Pre-disturbance, the machine is at exactly synchronous speed,
        so the initial speed deviation must be zero."""
        params = default_params()
        curve = simulate_swing_equation(params, clearing_time=0.1, simulation_time=1.0)
        assert curve.omega[0] == pytest.approx(0.0, abs=1e-9)

    def test_angle_increases_during_fault(self):
        """With P_m > P_e during the fault, the rotor must accelerate,
        so the angle should be monotonically increasing while the fault
        is on (before any possible post-fault deceleration)."""
        params = default_params()
        curve = simulate_swing_equation(params, clearing_time=0.1, simulation_time=1.0)
        fault_phase = curve.delta[curve.time <= 0.1]
        assert np.all(np.diff(fault_phase) >= -1e-12)

    def test_invalid_clearing_time_rejected(self):
        params = default_params()
        with pytest.raises(StabilityError):
            simulate_swing_equation(params, clearing_time=-0.1, simulation_time=1.0)
        with pytest.raises(StabilityError):
            simulate_swing_equation(params, clearing_time=2.0, simulation_time=1.0)

    def test_more_severe_fault_is_less_stable(self):
        """A fault that reduces P_max more severely should reach a
        higher peak angle for the same clearing time."""
        mild = default_params(x_fault=2.0)
        severe = default_params(x_fault=50.0)
        curve_mild = simulate_swing_equation(mild, clearing_time=0.15, simulation_time=2.0)
        curve_severe = simulate_swing_equation(severe, clearing_time=0.15, simulation_time=2.0)
        assert curve_severe.max_angle_deg > curve_mild.max_angle_deg

    def test_higher_inertia_swings_less_for_same_fault(self):
        """More inertia (H) means the rotor accelerates more slowly for
        the same power imbalance, so the peak angle should be lower."""
        low_h = default_params(h_constant=3.0)
        high_h = default_params(h_constant=8.0)
        curve_low = simulate_swing_equation(low_h, clearing_time=0.15, simulation_time=2.0)
        curve_high = simulate_swing_equation(high_h, clearing_time=0.15, simulation_time=2.0)
        assert curve_high.max_angle_deg < curve_low.max_angle_deg


class TestCriticalClearingTime:
    def test_cct_separates_stable_from_unstable(self):
        """Just below the CCT should be stable; just above, unstable."""
        params = default_params()
        cct = find_critical_clearing_time(
            params, simulation_time=2.0, search_upper_bound=1.0, precision=0.001
        )
        below = simulate_swing_equation(params, cct - 0.02, simulation_time=2.0)
        above = simulate_swing_equation(params, cct + 0.02, simulation_time=2.0)
        assert below.status is StabilityStatus.STABLE
        assert above.status is StabilityStatus.UNSTABLE

    def test_always_unstable_system_raises(self):
        """If even a near-zero clearing time is unstable, there is no CCT."""
        params = default_params(x_fault=1000.0, p_mechanical=1.5, x_postfault=1.6)
        # Construct a case where prefault equilibrium barely exists but
        # post-fault cannot sustain Pm at all.
        with pytest.raises(StabilityError):
            find_critical_clearing_time(params, simulation_time=1.0)

    def test_invalid_precision_rejected(self):
        params = default_params()
        with pytest.raises(StabilityError):
            find_critical_clearing_time(params, precision=0.0)


class TestEqualAreaCriterion:
    def test_small_clearing_angle_is_stable(self):
        """Clearing very close to the initial angle leaves almost no
        accelerating area, so it must be stable."""
        params = default_params()
        delta_0 = params.equilibrium_angle(params.x_prefault)
        result = equal_area_criterion(params, delta_0 + math.radians(2))
        assert result.stable

    def test_clearing_near_max_possible_angle_is_unstable(self):
        """Clearing just short of the point where no decelerating area
        remains at all must be unstable."""
        params = default_params()
        p_max_post = params.p_max(params.x_postfault)
        delta_max_possible = math.pi - math.asin(params.p_mechanical / p_max_post)
        result = equal_area_criterion(
            params, delta_max_possible - math.radians(1)
        )
        assert not result.stable

    def test_margin_sign_matches_stability(self):
        params = default_params()
        delta_0 = params.equilibrium_angle(params.x_prefault)
        stable_result = equal_area_criterion(params, delta_0 + math.radians(5))
        assert stable_result.margin > 0
        assert stable_result.stable

    def test_delta_max_exceeds_clearing_angle_when_stable(self):
        """If stable, the rotor must swing further than the clearing
        angle before decelerating back (delta_max > delta_clearing)."""
        params = default_params()
        delta_0 = params.equilibrium_angle(params.x_prefault)
        result = equal_area_criterion(params, delta_0 + math.radians(20))
        assert result.delta_max > result.delta_clearing

    def test_impossible_postfault_transfer_raises(self):
        params = default_params(p_mechanical=1.5, x_postfault=5.0)
        delta_0 = params.equilibrium_angle(params.x_prefault) if params.p_mechanical <= params.p_max(params.x_prefault) else 0.1
        with pytest.raises(StabilityError):
            equal_area_criterion(params, 1.0)


class TestCrossValidation:
    """The critical test: two independently coded methods (time-domain
    integration and the equal-area criterion) should agree on where the
    stability boundary lies."""

    def test_critical_clearing_angle_matches_time_domain_method(self):
        """The equal-area method's critical clearing ANGLE, and the
        angle reached by the time-domain method at its own
        independently-computed critical clearing TIME, should agree to
        within a few degrees.

        Note: exact agreement is not expected. `find_critical_clearing_time`
        classifies stability by whether the rotor angle stays below 180
        degrees within a FINITE simulation window; a genuinely marginal
        trajectory can look stable within that window even though it
        would eventually diverge given more time. This gives the
        time-domain method a small bias toward a slightly longer CCT
        than the true (equal-area) value. A gap of a few degrees between
        the two methods is therefore expected and is itself informative
        -- not a discrepancy to be tuned away.
        """
        params = default_params()

        critical_angle = find_critical_clearing_angle(params, precision=1e-6)

        cct = find_critical_clearing_time(
            params, simulation_time=2.0, search_upper_bound=1.0, precision=0.0002
        )
        curve = simulate_swing_equation(
            params, clearing_time=cct, simulation_time=2.0, time_step=0.001
        )
        angle_at_cct = curve.delta[curve.time <= cct][-1]

        difference_deg = abs(math.degrees(critical_angle) - math.degrees(angle_at_cct))
        assert difference_deg < 5.0, (
            f"Equal-area and time-domain critical angles disagree by "
            f"{difference_deg:.2f} degrees, more than expected."
        )

    def test_equal_area_result_at_computed_critical_angle_is_marginal(self):
        """At its own critical clearing angle, the equal-area margin
        should be approximately zero by construction."""
        params = default_params()
        critical_angle = find_critical_clearing_angle(params, precision=1e-6)
        result = equal_area_criterion(params, critical_angle)
        assert abs(result.margin) < 0.01


class TestPowerAngleCurve:
    def test_curve_spans_0_to_180_degrees(self):
        delta_deg, p_e = power_angle_curve(p_max=1.5)
        assert delta_deg[0] == pytest.approx(0.0)
        assert delta_deg[-1] == pytest.approx(180.0)

    def test_curve_peaks_at_90_degrees(self):
        delta_deg, p_e = power_angle_curve(p_max=1.5, n_points=181)
        peak_index = int(np.argmax(p_e))
        assert delta_deg[peak_index] == pytest.approx(90.0, abs=1.0)

    def test_curve_amplitude_matches_p_max(self):
        delta_deg, p_e = power_angle_curve(p_max=2.0, n_points=181)
        assert np.max(p_e) == pytest.approx(2.0, abs=1e-6)
