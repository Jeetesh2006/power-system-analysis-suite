"""
Unit tests for app.analysis.sequence_components.

The core correctness properties: the transformation is invertible, a
perfectly balanced set decomposes to pure positive sequence, and a
purely single-phase disturbance decomposes into equal parts of all
three sequences (the textbook illustration of why unsymmetrical faults
need all three sequence networks at once).
"""

import numpy as np
import pytest

from app.analysis.sequence_components import (
    A_OPERATOR,
    balanced_positive_sequence_set,
    phase_to_sequence,
    sequence_to_phase,
    verify_transformation_is_invertible,
)


class TestOperator:
    def test_a_operator_is_unit_magnitude(self):
        assert abs(A_OPERATOR) == pytest.approx(1.0)

    def test_a_cubed_is_one(self):
        """a is a cube root of unity: a^3 = 1."""
        assert A_OPERATOR**3 == pytest.approx(1.0 + 0j)

    def test_a_operator_is_120_degrees(self):
        assert np.degrees(np.angle(A_OPERATOR)) == pytest.approx(120.0)


class TestInvertibility:
    def test_round_trip(self):
        assert verify_transformation_is_invertible()

    def test_round_trip_arbitrary_vector(self):
        v = np.array([3.0 - 1j, -2.0 + 4j, 0.5 + 0.5j])
        assert np.allclose(sequence_to_phase(phase_to_sequence(v)), v)

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            phase_to_sequence(np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            sequence_to_phase(np.array([1.0, 2.0, 3.0, 4.0]))


class TestBalancedSet:
    def test_balanced_positive_sequence_decomposes_to_pure_v1(self):
        """A perfectly balanced ABC set has zero negative and zero
        sequence content -- this is the definition of 'balanced'."""
        va = 1.0 + 0j
        vb = va * np.exp(-1j * 2 * np.pi / 3)
        vc = va * np.exp(1j * 2 * np.pi / 3)
        v0, v1, v2 = phase_to_sequence(np.array([va, vb, vc]))
        assert v0 == pytest.approx(0, abs=1e-9)
        assert v2 == pytest.approx(0, abs=1e-9)
        assert v1 == pytest.approx(va)

    def test_balanced_set_constructor_matches_manual_construction(self):
        v1 = 1.05 + 0.1j
        constructed = balanced_positive_sequence_set(v1)
        manual_seq = phase_to_sequence(constructed)
        assert manual_seq[1] == pytest.approx(v1)
        assert manual_seq[0] == pytest.approx(0, abs=1e-9)
        assert manual_seq[2] == pytest.approx(0, abs=1e-9)

    def test_negative_sequence_set_has_opposite_rotation(self):
        """A set with only negative-sequence content should have phase
        b LEADING phase a by 120 degrees (opposite of positive sequence,
        where phase b lags by 120 degrees)."""
        v2 = 1.0 + 0j
        phases = sequence_to_phase(np.array([0, 0, v2]))
        va, vb, vc = phases
        angle_diff = np.degrees(np.angle(vb / va))
        assert angle_diff == pytest.approx(120.0)


class TestSingleValueDecomposition:
    def test_single_phase_disturbance_splits_equally(self):
        """A disturbance on phase a alone (Vb = Vc = 0) decomposes into
        EQUAL parts of all three sequences -- V0 = V1 = V2 = Va/3. This
        is the textbook illustration of why a single line-to-ground
        fault requires all three sequence networks."""
        va = 3.0 + 0j
        v0, v1, v2 = phase_to_sequence(np.array([va, 0, 0]))
        assert v0 == pytest.approx(1.0)
        assert v1 == pytest.approx(1.0)
        assert v2 == pytest.approx(1.0)
