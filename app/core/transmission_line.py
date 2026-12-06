"""
Transmission Line Analysis Module.

Computes the electrical parameters of a transmission line from its
physical construction (conductor geometry, spacing, length), and
applies the short / medium / long line models.

This module answers a different question from `models/transmission_line.py`:
that class STORES a line's r, x, b values; this module CALCULATES them
from physical data when the user has conductor geometry rather than
ready-made impedance values.

SERIES INDUCTANCE (Saadat, Ch. 4)
----------------------------------
For a single-phase-equivalent three-phase line:

    L = 2e-7 * ln(D_eq / D_s)      henry per metre

where:
    D_eq = geometric mean distance (GMD) between the three phase
           conductors = cube_root(D_ab * D_bc * D_ca)
    D_s  = geometric mean radius (GMR) of the conductor, a
           manufacturer-supplied value accounting for internal flux
           linkage. For a solid round conductor, D_s = r * e^(-1/4)
           = 0.7788 * r.

Inductive reactance then follows as X_L = 2 * pi * f * L * length.

SHUNT CAPACITANCE
-----------------
    C = 2 * pi * epsilon_0 / ln(D_eq / r)     farad per metre

where r is the PHYSICAL outside radius of the conductor (not the GMR --
capacitance depends on the actual surface, since charge resides on the
conductor surface rather than being distributed through it, which is
precisely why GMR is used for inductance and r for capacitance).

Capacitive susceptance is B = 2 * pi * f * C * length.

LINE LENGTH MODELS
------------------
  Short  (< ~80 km):  shunt capacitance neglected entirely; the line is
                      just a series impedance Z = R + jX.
  Medium (80-250 km): nominal-pi model -- full series impedance with
                      half the total shunt admittance at each end. This
                      is the model the Y-Bus module uses.
  Long   (> 250 km):  distributed-parameter model using hyperbolic
                      corrections, since lumping the parameters
                      introduces meaningful error at this scale:

                          Z_c    = sqrt(z / y)          (characteristic impedance)
                          gamma  = sqrt(z * y)          (propagation constant)
                          Z_pi   = Z_c * sinh(gamma*l)
                          Y_pi/2 = (1/Z_c) * tanh(gamma*l / 2)

ASSUMPTIONS
-----------
- Balanced three-phase operation throughout.
- Fully transposed lines, so GMD adequately represents the geometry.
- Conductor resistance is taken as a user-supplied per-km value rather
  than derived from resistivity and temperature; temperature correction
  is out of scope for this project.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from enum import Enum

# Physical constants
EPSILON_0 = 8.854e-12  # permittivity of free space, F/m
MU_0_OVER_2PI = 2e-7  # mu_0 / (2*pi), H/m -- the constant in the inductance formula

# Length thresholds for model selection, kilometres
SHORT_LINE_MAX_KM = 80.0
MEDIUM_LINE_MAX_KM = 250.0


class LineModel(Enum):
    """Transmission line model classification by length."""

    SHORT = "SHORT"
    MEDIUM = "MEDIUM"
    LONG = "LONG"


@dataclass(frozen=True)
class LineParameters:
    """Computed electrical parameters of a transmission line.

    Attributes:
        resistance_ohm: Total series resistance R, ohm.
        reactance_ohm: Total series inductive reactance X_L, ohm.
        susceptance_siemens: Total shunt capacitive susceptance B, siemens.
        inductance_h_per_m: Series inductance per metre, H/m.
        capacitance_f_per_m: Shunt capacitance per metre, F/m.
        model: Which length model applies.
        length_km: Line length used in the calculation.
    """

    resistance_ohm: float
    reactance_ohm: float
    susceptance_siemens: float
    inductance_h_per_m: float
    capacitance_f_per_m: float
    model: LineModel
    length_km: float

    @property
    def series_impedance_ohm(self) -> complex:
        """Total series impedance Z = R + jX, ohm."""
        return complex(self.resistance_ohm, self.reactance_ohm)

    @property
    def shunt_admittance_siemens(self) -> complex:
        """Total shunt admittance Y = jB, siemens (purely capacitive)."""
        return complex(0.0, self.susceptance_siemens)


def classify_line(length_km: float) -> LineModel:
    """Select the appropriate line model from the line's length."""
    if length_km < 0:
        raise ValueError(f"Line length cannot be negative, got {length_km} km.")
    if length_km <= SHORT_LINE_MAX_KM:
        return LineModel.SHORT
    if length_km <= MEDIUM_LINE_MAX_KM:
        return LineModel.MEDIUM
    return LineModel.LONG


def geometric_mean_distance(d_ab: float, d_bc: float, d_ca: float) -> float:
    """Compute GMD (D_eq) from the three inter-phase spacings.

    D_eq = cube_root(D_ab * D_bc * D_ca)

    For a symmetrically spaced (equilateral) line all three distances
    are equal and D_eq equals that common spacing.

    Args:
        d_ab, d_bc, d_ca: Distances between phase conductor pairs, metres.

    Returns:
        Geometric mean distance, metres.
    """
    for name, d in (("d_ab", d_ab), ("d_bc", d_bc), ("d_ca", d_ca)):
        if d <= 0:
            raise ValueError(f"Phase spacing {name} must be positive, got {d} m.")
    return (d_ab * d_bc * d_ca) ** (1.0 / 3.0)


def solid_conductor_gmr(radius_m: float) -> float:
    """GMR of a solid round conductor: D_s = 0.7788 * r.

    The factor e^(-1/4) = 0.7788 accounts for internal flux linkage
    within the conductor body. Real stranded ACSR conductors have GMR
    values supplied by the manufacturer, which should be used directly
    in preference to this idealisation.
    """
    if radius_m <= 0:
        raise ValueError(f"Conductor radius must be positive, got {radius_m} m.")
    return radius_m * math.exp(-0.25)


def inductance_per_metre(gmd_m: float, gmr_m: float) -> float:
    """Series inductance per metre: L = 2e-7 * ln(GMD / GMR), H/m."""
    if gmd_m <= 0 or gmr_m <= 0:
        raise ValueError("GMD and GMR must both be positive.")
    if gmd_m <= gmr_m:
        raise ValueError(
            f"GMD ({gmd_m:.4f} m) must exceed GMR ({gmr_m:.4f} m). A GMD "
            f"smaller than the conductor's own GMR is physically "
            f"impossible -- check the spacing and conductor data."
        )
    return MU_0_OVER_2PI * math.log(gmd_m / gmr_m)


def capacitance_per_metre(gmd_m: float, radius_m: float) -> float:
    """Shunt capacitance per metre: C = 2*pi*eps_0 / ln(GMD / r), F/m.

    Note this uses the PHYSICAL radius, not GMR -- see module docstring.
    """
    if gmd_m <= 0 or radius_m <= 0:
        raise ValueError("GMD and conductor radius must both be positive.")
    if gmd_m <= radius_m:
        raise ValueError(
            f"GMD ({gmd_m:.4f} m) must exceed the conductor radius "
            f"({radius_m:.4f} m)."
        )
    return (2 * math.pi * EPSILON_0) / math.log(gmd_m / radius_m)


def calculate_line_parameters(
    length_km: float,
    gmd_m: float,
    gmr_m: float,
    radius_m: float,
    resistance_ohm_per_km: float,
    frequency_hz: float = 50.0,
) -> LineParameters:
    """Compute a line's full electrical parameters from its geometry.

    Args:
        length_km: Line length, kilometres.
        gmd_m: Geometric mean distance between phases, metres.
        gmr_m: Geometric mean radius of the conductor, metres.
        radius_m: Physical outside radius of the conductor, metres.
        resistance_ohm_per_km: AC resistance per km per phase, ohm/km.
        frequency_hz: System frequency. Defaults to 50 Hz (Indian /
            European standard); use 60.0 for North American systems.

    Returns:
        A LineParameters record with total R, X, B and the per-metre
        inductance and capacitance.
    """
    if length_km <= 0:
        raise ValueError(f"Line length must be positive, got {length_km} km.")
    if resistance_ohm_per_km < 0:
        raise ValueError(
            f"Resistance per km cannot be negative, got {resistance_ohm_per_km}."
        )
    if frequency_hz <= 0:
        raise ValueError(f"Frequency must be positive, got {frequency_hz} Hz.")

    length_m = length_km * 1000.0
    omega = 2 * math.pi * frequency_hz

    inductance = inductance_per_metre(gmd_m, gmr_m)
    capacitance = capacitance_per_metre(gmd_m, radius_m)

    resistance = resistance_ohm_per_km * length_km
    reactance = omega * inductance * length_m
    susceptance = omega * capacitance * length_m

    model = classify_line(length_km)

    # For short lines, shunt capacitance is neglected by definition.
    if model is LineModel.SHORT:
        susceptance = 0.0

    return LineParameters(
        resistance_ohm=resistance,
        reactance_ohm=reactance,
        susceptance_siemens=susceptance,
        inductance_h_per_m=inductance,
        capacitance_f_per_m=capacitance,
        model=model,
        length_km=length_km,
    )


def long_line_correction(
    series_impedance_ohm: complex, shunt_admittance_siemens: complex
) -> tuple[complex, complex]:
    """Apply distributed-parameter correction for long lines.

    Converts the lumped total series impedance and shunt admittance into
    the equivalent-pi values that correctly represent a long line:

        Z_pi     = Z_c * sinh(gamma * l)
        Y_pi / 2 = (1 / Z_c) * tanh(gamma * l / 2)

    Since the inputs are already TOTAL (length-multiplied) quantities,
    the product gamma*l is obtained directly as sqrt(Z_total * Y_total).

    Args:
        series_impedance_ohm: Total series impedance Z = R + jX, ohm.
        shunt_admittance_siemens: Total shunt admittance Y = jB, siemens.

    Returns:
        (z_pi, y_pi_total) -- the corrected equivalent-pi series
        impedance and TOTAL shunt admittance (i.e. y_pi_total/2 sits at
        each end), both suitable for direct use in Y-Bus assembly.

    Raises:
        ValueError: if shunt admittance is zero, which makes the
            characteristic impedance undefined (a lossless-shunt line is
            a short-line case and needs no correction).
    """
    if shunt_admittance_siemens == 0:
        raise ValueError(
            "Long-line correction requires non-zero shunt admittance. A "
            "line with no shunt capacitance should use the short-line "
            "model instead."
        )

    z_c = cmath.sqrt(series_impedance_ohm / shunt_admittance_siemens)
    gamma_l = cmath.sqrt(series_impedance_ohm * shunt_admittance_siemens)

    z_pi = z_c * cmath.sinh(gamma_l)
    y_pi_half = (1.0 / z_c) * cmath.tanh(gamma_l / 2.0)

    return z_pi, 2.0 * y_pi_half


def abcd_parameters(
    series_impedance_ohm: complex,
    shunt_admittance_siemens: complex,
    model: LineModel,
) -> tuple[complex, complex, complex, complex]:
    """Return the ABCD (transmission) parameters of a line.

    The ABCD representation relates sending-end to receiving-end
    quantities:

        V_s = A * V_r + B * I_r
        I_s = C * V_r + D * I_r

    Per model:
        Short:  A = D = 1,              B = Z,       C = 0
        Medium: A = D = 1 + ZY/2,       B = Z,       C = Y(1 + ZY/4)
        Long:   A = D = cosh(gamma*l),  B = Z_c*sinh(gamma*l),
                C = sinh(gamma*l)/Z_c

    For a passive, reciprocal line, AD - BC = 1 always holds, which is a
    useful correctness check (and is exercised in the unit tests).
    """
    z = series_impedance_ohm
    y = shunt_admittance_siemens

    if model is LineModel.SHORT:
        return complex(1.0), z, complex(0.0), complex(1.0)

    if model is LineModel.MEDIUM:
        a = 1.0 + (z * y) / 2.0
        b = z
        c = y * (1.0 + (z * y) / 4.0)
        return a, b, c, a

    # LONG
    if y == 0:
        raise ValueError(
            "Long-line ABCD parameters require non-zero shunt admittance."
        )
    z_c = cmath.sqrt(z / y)
    gamma_l = cmath.sqrt(z * y)
    a = cmath.cosh(gamma_l)
    b = z_c * cmath.sinh(gamma_l)
    c = cmath.sinh(gamma_l) / z_c
    return a, b, c, a
