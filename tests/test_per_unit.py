"""
Unit tests for app.core.per_unit.

Covers the formulas specified in Section 6 of the proposal: base current,
base impedance, and per-unit conversions of voltage/current/impedance/power,
plus the base-change formula used when re-basing a component's nameplate
impedance onto the system base.
"""

import math

import pytest

from app.core.per_unit import (
    SystemBase,
    voltage_to_pu,
    voltage_from_pu,
    current_to_pu,
    impedance_to_pu,
    impedance_from_pu,
    power_to_pu,
    power_from_pu,
    change_impedance_base,
)


class TestSystemBase:
    def test_base_current_formula(self):
        # I_base = S_base / (sqrt(3) * V_base)
        base = SystemBase(mva=100.0, kv=138.0)
        expected = 100.0 / (math.sqrt(3) * 138.0)
        assert base.base_current_ka == pytest.approx(expected)

    def test_base_impedance_formula(self):
        # Z_base = V_base^2 / S_base
        base = SystemBase(mva=100.0, kv=138.0)
        expected = (138.0 ** 2) / 100.0
        assert base.base_impedance_ohm == pytest.approx(expected)

    def test_base_admittance_is_reciprocal_of_impedance(self):
        base = SystemBase(mva=100.0, kv=138.0)
        assert base.base_admittance_siemens == pytest.approx(
            1.0 / base.base_impedance_ohm
        )

    def test_rejects_nonpositive_mva(self):
        with pytest.raises(ValueError):
            SystemBase(mva=0.0, kv=138.0)

    def test_rejects_nonpositive_kv(self):
        with pytest.raises(ValueError):
            SystemBase(mva=100.0, kv=-1.0)


class TestVoltageConversion:
    def test_voltage_to_pu(self):
        base = SystemBase(mva=100.0, kv=138.0)
        assert voltage_to_pu(138.0, base) == pytest.approx(1.0)
        assert voltage_to_pu(145.0, base) == pytest.approx(145.0 / 138.0)

    def test_voltage_round_trip(self):
        base = SystemBase(mva=100.0, kv=138.0)
        v_pu = voltage_to_pu(140.0, base)
        assert voltage_from_pu(v_pu, base) == pytest.approx(140.0)


class TestCurrentConversion:
    def test_current_to_pu_at_rated_conditions(self):
        # At rated V and S, per-unit current should equal per-unit voltage
        # (both = 1.0) for a balanced three-phase system at unity operation.
        base = SystemBase(mva=100.0, kv=138.0)
        i_pu = current_to_pu(base.base_current_ka, base)
        assert i_pu == pytest.approx(1.0)


class TestImpedanceConversion:
    def test_impedance_to_pu(self):
        base = SystemBase(mva=100.0, kv=138.0)
        z_actual = complex(base.base_impedance_ohm, 0.0)
        assert impedance_to_pu(z_actual, base) == pytest.approx(1.0 + 0j)

    def test_impedance_round_trip(self):
        base = SystemBase(mva=100.0, kv=138.0)
        z_actual = complex(5.0, 20.0)
        z_pu = impedance_to_pu(z_actual, base)
        z_back = impedance_from_pu(z_pu, base)
        assert z_back == pytest.approx(z_actual)


class TestPowerConversion:
    def test_power_round_trip(self):
        base = SystemBase(mva=100.0, kv=138.0)
        s_actual = complex(50.0, 25.0)
        s_pu = power_to_pu(s_actual, base)
        assert s_pu == pytest.approx(complex(0.5, 0.25))
        assert power_from_pu(s_pu, base) == pytest.approx(s_actual)


class TestChangeImpedanceBase:
    def test_same_base_is_identity(self):
        z = complex(0.1, 0.2)
        z_new = change_impedance_base(z, 100.0, 138.0, 100.0, 138.0)
        assert z_new == pytest.approx(z)

    def test_mva_base_scaling(self):
        # Doubling the new MVA base (with kV base unchanged) should double
        # the per-unit impedance value, per Z_new = Z_old * (S_new/S_old).
        z = complex(0.1, 0.2)
        z_new = change_impedance_base(z, 100.0, 138.0, 200.0, 138.0)
        assert z_new == pytest.approx(z * 2.0)

    def test_kv_base_scaling(self):
        # Z_new = Z_old * (V_old / V_new)^2
        z = complex(0.0, 0.10)
        z_new = change_impedance_base(z, 100.0, 100.0, 100.0, 200.0)
        assert z_new == pytest.approx(z * (100.0 / 200.0) ** 2)

    def test_rejects_nonpositive_bases(self):
        with pytest.raises(ValueError):
            change_impedance_base(complex(0.1, 0.1), 0.0, 138.0, 100.0, 138.0)
        with pytest.raises(ValueError):
            change_impedance_base(complex(0.1, 0.1), 100.0, 138.0, 100.0, 0.0)
