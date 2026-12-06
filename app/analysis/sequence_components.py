"""
Symmetrical Components Module.

Provides the transformation between phase quantities (a, b, c) and
sequence quantities (positive, negative, zero) that Fortescue's theorem
makes possible, and which is the standard technique for analysing
unsymmetrical faults (Saadat, "Power System Analysis", 3rd ed., Ch. 10;
used by Junaidi et al. [10] for exactly this purpose on the IEEE 14-bus
system).

WHY SYMMETRICAL COMPONENTS EXIST
----------------------------------
A three-phase symmetrical fault keeps the network balanced, so it can
be analysed with a single-phase equivalent circuit (this is what the
three-phase fault calculation in `fault_analysis.py` does directly).

An UNSYMMETRICAL fault (single line-to-ground, line-to-line, double
line-to-ground) breaks that balance -- the three phases are no longer
identical. Fortescue's theorem shows that any unbalanced set of three
phasors can be expressed as the sum of three balanced sets:

    Positive sequence (1): three phasors, equal magnitude, 120 degrees
                            apart, same rotation as the normal system.
    Negative sequence (2): three phasors, equal magnitude, 120 degrees
                            apart, OPPOSITE rotation.
    Zero sequence (0):      three phasors, equal magnitude, IN PHASE
                            with each other.

Because the network's own impedances are balanced (transposed lines,
symmetric transformer windings), each sequence network is a a SEPARATE,
DECOUPLED single-phase circuit. So an unsymmetrical fault problem in
three coupled phases becomes three independent, single-phase problems
that are then combined by simple boundary conditions at the fault
point (implemented in `fault_analysis.py`).

THE TRANSFORMATION
-------------------
Let a = 1 /_ 120 degrees = exp(j*2*pi/3) (the complex rotation operator).
The phase-to-sequence transformation is:

    [V0]   1/3 [ 1   1   1  ] [Va]
    [V1] =     [ 1   a  a^2 ] [Vb]
    [V2]       [ 1  a^2  a  ] [Vc]

and the inverse (sequence-to-phase):

    [Va]   [ 1   1   1  ] [V0]
    [Vb] = [ 1  a^2  a  ] [V1]
    [Vc]   [ 1   a  a^2 ] [V2]

The same transformation applies identically to currents.

SEQUENCE IMPEDANCES OF NETWORK ELEMENTS
------------------------------------------
  Transmission lines / transformers: Z1 = Z2 (the network looks the
      same to positive and negative sequence current, since these
      elements have no rotating parts). Z0 is typically LARGER than Z1
      because zero-sequence current returns through the ground/neutral
      path, which has higher impedance.

  Synchronous generators: Z1 = subtransient reactance X_d'' (or X_d'
      for the simplified transient-only model used in this project).
      Z2 is close to but not equal to Z1. Z0 depends on grounding and
      is often the smallest of the three, or the winding may not be
      grounded at all (Z0 = infinite, no zero-sequence path).

This project uses the SIMPLIFYING ASSUMPTION Z1 = Z2 for all elements
(a standard approximation in introductory fault studies, per Saadat),
and requires explicit Z0 data for zero-sequence-dependent faults
(single line-to-ground, double line-to-ground). This assumption is
documented wherever it is used and never applied silently.
"""

from __future__ import annotations

import cmath
import math

import numpy as np

# The complex rotation operator: 1 /_ 120 degrees.
A_OPERATOR = cmath.exp(1j * 2 * math.pi / 3)

# Fortescue transformation matrix: sequence = (1/3) * T_INV @ phase
_T_INV = np.array(
    [
        [1, 1, 1],
        [1, A_OPERATOR, A_OPERATOR**2],
        [1, A_OPERATOR**2, A_OPERATOR],
    ],
    dtype=complex,
)

# Inverse transformation: phase = T @ sequence
_T = np.array(
    [
        [1, 1, 1],
        [1, A_OPERATOR**2, A_OPERATOR],
        [1, A_OPERATOR, A_OPERATOR**2],
    ],
    dtype=complex,
)


def phase_to_sequence(v_abc: np.ndarray) -> np.ndarray:
    """Transform phase quantities (a, b, c) to sequence quantities (0, 1, 2).

    Args:
        v_abc: A length-3 array [Va, Vb, Vc] (voltages or currents,
            complex, in any consistent unit -- typically per-unit).

    Returns:
        A length-3 array [V0, V1, V2].
    """
    v_abc = np.asarray(v_abc, dtype=complex)
    if v_abc.shape != (3,):
        raise ValueError(f"Expected 3 phase values, got shape {v_abc.shape}.")
    return (_T_INV @ v_abc) / 3.0


def sequence_to_phase(v_012: np.ndarray) -> np.ndarray:
    """Transform sequence quantities (0, 1, 2) to phase quantities (a, b, c).

    Args:
        v_012: A length-3 array [V0, V1, V2].

    Returns:
        A length-3 array [Va, Vb, Vc].
    """
    v_012 = np.asarray(v_012, dtype=complex)
    if v_012.shape != (3,):
        raise ValueError(f"Expected 3 sequence values, got shape {v_012.shape}.")
    return _T @ v_012


def verify_transformation_is_invertible(tolerance: float = 1e-10) -> bool:
    """Self-check: sequence_to_phase(phase_to_sequence(x)) == x.

    Exposed as a function (rather than only a test) so the GUI can run
    it as a startup sanity check if desired.
    """
    test_vector = np.array([1.0 + 0.5j, -0.3 + 0.8j, 0.2 - 1.1j])
    round_trip = sequence_to_phase(phase_to_sequence(test_vector))
    return bool(np.allclose(round_trip, test_vector, atol=tolerance))


def balanced_positive_sequence_set(v1: complex) -> np.ndarray:
    """Construct a balanced three-phase set from a single positive
    sequence phasor: [Va, Vb, Vc] = [V1, a^2*V1, a*V1].

    Useful for representing normal (pre-fault) system voltage, which is
    purely positive-sequence by definition -- there is no negative or
    zero sequence content in a healthy, balanced power system.
    """
    return sequence_to_phase(np.array([0.0, v1, 0.0], dtype=complex))
