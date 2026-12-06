"""
Unit tests for app.core.transmission_line.

Checks the geometry-to-parameter formulas against hand-computed values,
the length-based model classification, and the ABCD parameter identity
AD - BC = 1 which must hold for any passive reciprocal line.
"""

import cmath
import math

import pytest

from app.core.transmission_line import (
    EPSILON_0,
    LineModel,
    abcd_parameters,
    calculate_line_parameters,
    capacitance_per_metre,
    classify_line,
    geometric_mean_distance,
    inductance_per_metre,
    long_line_correction,
    solid_conductor_gmr,
)


class TestGeometry:
    def test_gmd_equilateral_spacing(self):
        """Equal spacing on all three sides -> GMD equals that spacing."""
        assert geometric_mean_distance(5.0, 5.0, 5.0) == pytest.approx(5.0)

    def test_gmd_unequal_spacing(self):
        """GMD = cube_root(2 * 4 * 8) = cube_root(64) = 4."""
        assert geometric_mean_distance(2.0, 4.0, 8.0) == pytest.approx(4.0)

    def test_gmd_rejects_nonpositive(self):
        with pytest.raises(ValueError):
            geometric_mean_distance(0.0, 4.0, 8.0)

    def test_solid_conductor_gmr_factor(self):
        """D_s = 0.7788 * r for a solid round conductor."""
        r = 0.01
        assert solid_conductor_gmr(r) == pytest.approx(0.7788 * r, rel=1e-3)

    def test_gmr_rejects_nonpositive_radius(self):
        with pytest.raises(ValueError):
            solid_conductor_gmr(-0.01)


class TestInductance:
    def test_inductance_formula(self):
        """L = 2e-7 * ln(GMD/GMR)."""
        gmd, gmr = 5.0, 0.01
        expected = 2e-7 * math.log(gmd / gmr)
        assert inductance_per_metre(gmd, gmr) == pytest.approx(expected)

    def test_inductance_increases_with_spacing(self):
        """Wider phase spacing means more flux linkage, so more inductance."""
        l_near = inductance_per_metre(3.0, 0.01)
        l_far = inductance_per_metre(9.0, 0.01)
        assert l_far > l_near

    def test_gmd_below_gmr_rejected(self):
        with pytest.raises(ValueError, match="must exceed"):
            inductance_per_metre(0.005, 0.01)


class TestCapacitance:
    def test_capacitance_formula(self):
        """C = 2*pi*eps_0 / ln(GMD/r)."""
        gmd, radius = 5.0, 0.01
        expected = (2 * math.pi * EPSILON_0) / math.log(gmd / radius)
        assert capacitance_per_metre(gmd, radius) == pytest.approx(expected)

    def test_capacitance_decreases_with_spacing(self):
        """Wider spacing means weaker coupling, so less capacitance."""
        c_near = capacitance_per_metre(3.0, 0.01)
        c_far = capacitance_per_metre(9.0, 0.01)
        assert c_far < c_near

    def test_capacitance_uses_physical_radius_not_gmr(self):
        """Capacitance with r must differ from capacitance with GMR,
        since charge sits on the conductor surface. Compared as a
        relative difference rather than via approx(), because absolute
        capacitance values (~1e-11 F/m) are small enough that a default
        absolute tolerance would mask a genuine discrepancy."""
        radius = 0.01
        gmr = solid_conductor_gmr(radius)
        c_radius = capacitance_per_metre(5.0, radius)
        c_gmr = capacitance_per_metre(5.0, gmr)
        relative_difference = abs(c_radius - c_gmr) / c_radius
        assert relative_difference > 0.01, (
            "Using GMR instead of the physical radius should change "
            "capacitance by a few percent."
        )


class TestLineClassification:
    @pytest.mark.parametrize(
        "length,expected",
        [
            (10.0, LineModel.SHORT),
            (80.0, LineModel.SHORT),
            (150.0, LineModel.MEDIUM),
            (250.0, LineModel.MEDIUM),
            (400.0, LineModel.LONG),
        ],
    )
    def test_classification_boundaries(self, length, expected):
        assert classify_line(length) is expected

    def test_negative_length_rejected(self):
        with pytest.raises(ValueError):
            classify_line(-5.0)


class TestFullParameterCalculation:
    def test_short_line_neglects_capacitance(self):
        params = calculate_line_parameters(
            length_km=50.0,
            gmd_m=5.0,
            gmr_m=0.008,
            radius_m=0.01,
            resistance_ohm_per_km=0.1,
            frequency_hz=50.0,
        )
        assert params.model is LineModel.SHORT
        assert params.susceptance_siemens == 0.0
        assert params.resistance_ohm == pytest.approx(5.0)  # 0.1 * 50

    def test_medium_line_includes_capacitance(self):
        params = calculate_line_parameters(
            length_km=150.0,
            gmd_m=5.0,
            gmr_m=0.008,
            radius_m=0.01,
            resistance_ohm_per_km=0.1,
            frequency_hz=50.0,
        )
        assert params.model is LineModel.MEDIUM
        assert params.susceptance_siemens > 0

    def test_reactance_scales_with_length(self):
        kwargs = dict(gmd_m=5.0, gmr_m=0.008, radius_m=0.01, resistance_ohm_per_km=0.1)
        p100 = calculate_line_parameters(length_km=100.0, **kwargs)
        p200 = calculate_line_parameters(length_km=200.0, **kwargs)
        assert p200.reactance_ohm == pytest.approx(2 * p100.reactance_ohm)

    def test_frequency_affects_reactance(self):
        kwargs = dict(
            length_km=100.0, gmd_m=5.0, gmr_m=0.008, radius_m=0.01,
            resistance_ohm_per_km=0.1,
        )
        p50 = calculate_line_parameters(frequency_hz=50.0, **kwargs)
        p60 = calculate_line_parameters(frequency_hz=60.0, **kwargs)
        assert p60.reactance_ohm == pytest.approx(p50.reactance_ohm * 60 / 50)

    def test_series_impedance_property(self):
        params = calculate_line_parameters(
            length_km=100.0, gmd_m=5.0, gmr_m=0.008, radius_m=0.01,
            resistance_ohm_per_km=0.1,
        )
        z = params.series_impedance_ohm
        assert z.real == pytest.approx(params.resistance_ohm)
        assert z.imag == pytest.approx(params.reactance_ohm)

    def test_invalid_inputs_rejected(self):
        base = dict(gmd_m=5.0, gmr_m=0.008, radius_m=0.01, resistance_ohm_per_km=0.1)
        with pytest.raises(ValueError):
            calculate_line_parameters(length_km=0.0, **base)
        with pytest.raises(ValueError):
            calculate_line_parameters(length_km=100.0, frequency_hz=0.0, **base)


class TestABCDParameters:
    """AD - BC = 1 must hold for any passive, reciprocal two-port."""

    def test_short_line_identity(self):
        z = complex(5.0, 20.0)
        a, b, c, d = abcd_parameters(z, 0j, LineModel.SHORT)
        assert a * d - b * c == pytest.approx(1.0)
        assert b == pytest.approx(z)
        assert c == 0

    def test_medium_line_identity(self):
        z = complex(5.0, 20.0)
        y = complex(0.0, 1e-4)
        a, b, c, d = abcd_parameters(z, y, LineModel.MEDIUM)
        assert a * d - b * c == pytest.approx(1.0, abs=1e-9)

    def test_long_line_identity(self):
        z = complex(10.0, 80.0)
        y = complex(0.0, 5e-4)
        a, b, c, d = abcd_parameters(z, y, LineModel.LONG)
        assert a * d - b * c == pytest.approx(1.0, abs=1e-9)

    def test_long_line_requires_shunt_admittance(self):
        with pytest.raises(ValueError):
            abcd_parameters(complex(10.0, 80.0), 0j, LineModel.LONG)


class TestLongLineCorrection:
    def test_correction_changes_impedance(self):
        z = complex(10.0, 80.0)
        y = complex(0.0, 5e-4)
        z_pi, y_pi = long_line_correction(z, y)
        # Correction should be a modest adjustment, not a wild change.
        assert z_pi != pytest.approx(z)
        assert abs(z_pi) == pytest.approx(abs(z), rel=0.15)

    def test_correction_approaches_lumped_for_short_electrical_length(self):
        """As gamma*l -> 0, sinh(x)/x -> 1, so the corrected values
        converge on the lumped ones."""
        z = complex(0.1, 1.0)
        y = complex(0.0, 1e-8)
        z_pi, y_pi = long_line_correction(z, y)
        assert z_pi == pytest.approx(z, rel=1e-6)
        assert y_pi == pytest.approx(y, rel=1e-6)

    def test_zero_shunt_admittance_rejected(self):
        with pytest.raises(ValueError):
            long_line_correction(complex(10.0, 80.0), 0j)
