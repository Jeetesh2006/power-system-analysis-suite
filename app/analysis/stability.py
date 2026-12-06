"""
Transient Stability Module.

Implements a simplified physics-based transient stability assessment
using the swing equation, as specified in Section 11 of the DA1
proposal. Supports single-machine (against an infinite bus) and
two-machine systems, with equal-area-criterion visualization data for
the two-machine case.

THE SWING EQUATION
--------------------
A synchronous generator's rotor obeys Newton's second law for
rotational motion. In the standard power-system form (Saadat,
"Power System Analysis", 3rd ed., Ch. 11):

    (2H / omega_s) * d^2(delta)/dt^2 = P_m - P_e(delta)

where:
    H        = inertia constant, seconds (energy stored at rated speed,
               per unit of the machine's own MVA rating)
    omega_s  = synchronous speed, electrical rad/s (2*pi*f)
    delta    = rotor angle, electrical radians, measured relative to a
               synchronously rotating reference frame
    P_m      = mechanical input power, per unit (assumed constant
               through the disturbance -- turbine governor response is
               far slower than the electromechanical transient)
    P_e(delta) = electrical output power, per unit, which depends on
               the rotor angle through the network

Rewritten as two first-order ODEs (the form SciPy's solvers expect),
using per-unit rotor speed deviation omega = d(delta)/dt / omega_s:

    d(delta)/dt = omega_s * omega
    d(omega)/dt = (omega_s / (2H)) * (P_m - P_e(delta)) / omega_s
                = (1 / (2H)) * (P_m - P_e(delta))

(the omega_s factors cancel in the second equation when omega is
defined as a per-unit deviation rather than an absolute speed, which is
the standard convention and the one used throughout this module).

ELECTRICAL POWER -- SINGLE MACHINE AGAINST AN INFINITE BUS
--------------------------------------------------------------
For a generator with internal EMF E' behind transient reactance X_d',
connected through a network reactance X to an infinite bus of voltage
V_inf, the classical machine model gives:

    P_e(delta) = (E' * V_inf / X_total) * sin(delta)

where X_total = X_d' + X_network (all reactances in series, per unit,
on a common base). This is the same sinusoidal power-angle relationship
that underlies the equal-area criterion.

DURING-FAULT AND POST-FAULT CONDITIONS
-------------------------------------------
A transient stability study examines three distinct network
configurations in sequence:

    1. PRE-FAULT : normal operation. delta starts at the equilibrium
                    angle delta_0 where P_e(delta_0) = P_m.
    2. FAULT-ON   : the network reactance changes (often to a much
                    higher value, since a fault near the generator
                    can drastically reduce P_e, sometimes to zero for
                    a bolted three-phase fault at the terminal).
    3. POST-FAULT : the faulted element is cleared (e.g. a line
                    tripped), leaving a different network reactance
                    than either the pre-fault or fault-on condition.

The clearing time (how long the fault-on condition persists before
the network switches to post-fault) is the critical parameter: too
long, and the rotor gains too much kinetic energy to recover, and the
machine loses synchronism (instability). This module numerically
integrates through all three phases in sequence.

CRITICAL CLEARING TIME (CCT)
---------------------------------
The maximum fault duration for which the system remains stable.
Estimated here by bisection: repeatedly try candidate clearing times,
integrate the swing equation, and check whether delta stays bounded
(stable) or grows without limit (unstable), narrowing the search
interval until it converges to the desired precision.

EQUAL-AREA CRITERION
-------------------------
For a two-machine (single-machine-infinite-bus equivalent) system, a
graphical/analytical stability check exists that does not require
numerical integration at all: plot P_e(delta) against delta, and the
system is stable if and only if the DECELERATING area (A2, from
clearing angle to the maximum swing angle) can be at least as large as
the ACCELERATING area (A1, from initial angle to clearing angle):

    A1 = integral from delta_0 to delta_c of (P_m - P_e_fault(delta)) d(delta)
    A2 = integral from delta_c to delta_max of (P_e_postfault(delta) - P_m) d(delta)

This module computes both areas numerically (via SciPy quadrature) so
they can be reported and plotted (Phase 10) directly alongside the
swing curve, letting the two independent methods (equal-area and
time-domain integration) cross-check each other.

ASSUMPTIONS (documented, never silent)
------------------------------------------
- Classical machine model: constant internal EMF magnitude E' behind
  constant transient reactance X_d' throughout the transient. This
  neglects saliency, saturation, and exciter/governor dynamics --
  standard simplifications for an introductory transient stability
  study (Saadat explicitly frames the classical model this way).
- Damping is neglected (no D*omega term in the swing equation), which
  is conservative: a real machine's damping would tend to help
  stability, so a system found unstable here is a genuine warning, not
  a false alarm from an overly pessimistic model.
- Mechanical power P_m is held constant (no governor action), matching
  the timescale of an electromechanical transient (seconds) versus a
  governor's much slower response (many seconds to minutes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.integrate import solve_ivp
from scipy.integrate import quad as _quad

SYNCHRONOUS_SPEED_ELEC_RAD_S = 2 * math.pi * 50.0  # omega_s at 50 Hz


class StabilityStatus(Enum):
    """Outcome of a transient stability run."""

    STABLE = "STABLE"
    UNSTABLE = "UNSTABLE"
    INDETERMINATE = "INDETERMINATE"


class StabilityError(Exception):
    """Raised when a stability study cannot be set up or run."""


@dataclass
class SwingEquationParams:
    """Parameters defining one machine's swing equation.

    Attributes:
        h_constant: Inertia constant H, seconds, on the machine's own
            MVA base.
        p_mechanical: Mechanical input power, per unit, held constant
            through the transient.
        e_internal: Internal EMF magnitude behind transient reactance,
            per unit. Held constant (classical machine model).
        x_prefault: Total series reactance (machine + network) from the
            machine to the infinite bus / other machine, pre-fault, pu.
        x_fault: Total series reactance during the fault, pu. Often
            much larger than x_prefault (a fault reduces the effective
            transfer reactance); may be set to a very large number to
            represent a bolted three-phase fault at the machine
            terminal (P_e collapses toward zero).
        x_postfault: Total series reactance after fault clearance, pu.
            Typically between x_prefault and x_fault (e.g. one of two
            parallel lines has tripped, raising the reactance above
            the pre-fault value but not as high as during the fault).
        frequency_hz: System frequency, defaults to 50 Hz.
    """

    h_constant: float
    p_mechanical: float
    e_internal: float
    x_prefault: float
    x_fault: float
    x_postfault: float
    frequency_hz: float = 50.0

    def __post_init__(self) -> None:
        if self.h_constant <= 0:
            raise StabilityError(f"H must be positive, got {self.h_constant}.")
        if self.e_internal <= 0:
            raise StabilityError(f"E' must be positive, got {self.e_internal}.")
        for name, x in (
            ("x_prefault", self.x_prefault),
            ("x_fault", self.x_fault),
            ("x_postfault", self.x_postfault),
        ):
            if x < 0:
                raise StabilityError(f"{name} cannot be negative, got {x}.")
        if self.frequency_hz <= 0:
            raise StabilityError(f"frequency_hz must be positive, got {self.frequency_hz}.")

    @property
    def omega_s(self) -> float:
        """Synchronous speed, electrical radians per second."""
        return 2 * math.pi * self.frequency_hz

    def p_max(self, x_total: float) -> float:
        """Peak power-angle curve amplitude for a given network reactance.

        P_max = E' * V_inf / X_total, with V_inf = 1.0 pu (the infinite
        bus / receiving-end voltage, taken as the per-unit reference).
        """
        if x_total <= 0:
            # A bolted fault at the machine terminal can drive the
            # effective transfer reactance to (numerically) zero,
            # meaning P_e is undefined/infinite in the classical model.
            # Physically this corresponds to P_e = 0 (no power can be
            # transferred through a short circuit at the terminal), so
            # that is what is returned rather than raising or dividing
            # by zero.
            return 0.0
        return self.e_internal * 1.0 / x_total

    def electrical_power(self, delta: float, x_total: float) -> float:
        """P_e(delta) = P_max(x_total) * sin(delta)."""
        return self.p_max(x_total) * math.sin(delta)

    def equilibrium_angle(self, x_total: float) -> float:
        """Solve P_e(delta_0) = P_m for the pre-fault equilibrium angle.

        delta_0 = arcsin(P_m / P_max). Raises if P_m exceeds P_max,
        which means the machine cannot even reach steady state at this
        network strength -- a data/setup error, not a stability result.
        """
        p_max = self.p_max(x_total)
        if p_max <= 0:
            raise StabilityError(
                "Cannot find an equilibrium angle: the pre-fault network "
                "reactance gives zero transfer capability."
            )
        ratio = self.p_mechanical / p_max
        if abs(ratio) > 1.0:
            raise StabilityError(
                f"No equilibrium exists: P_mechanical ({self.p_mechanical} pu) "
                f"exceeds the maximum transferable power P_max "
                f"({p_max:.4f} pu) at this network reactance. The machine "
                f"cannot supply this much power through this reactance even "
                f"before any disturbance."
            )
        return math.asin(ratio)


@dataclass
class SwingCurve:
    """Time-domain result of integrating the swing equation.

    Attributes:
        time: Time points, seconds.
        delta: Rotor angle at each time point, RADIANS.
        omega: Per-unit speed deviation at each time point (0 = exactly
            synchronous speed).
        clearing_time: The fault clearing time used, seconds.
        status: STABLE, UNSTABLE, or INDETERMINATE.
        max_angle_deg: Maximum rotor angle reached, degrees -- the
            headline number for a quick stability read.
    """

    time: np.ndarray
    delta: np.ndarray
    omega: np.ndarray
    clearing_time: float
    status: StabilityStatus

    @property
    def delta_degrees(self) -> np.ndarray:
        return np.degrees(self.delta)

    @property
    def max_angle_deg(self) -> float:
        return float(np.max(self.delta_degrees))

    def summary(self) -> str:
        return (
            f"Stability status : {self.status.value}\n"
            f"  Clearing time    : {self.clearing_time * 1000:.1f} ms\n"
            f"  Max rotor angle  : {self.max_angle_deg:.2f} deg\n"
            f"  Final angle      : {self.delta_degrees[-1]:.2f} deg\n"
            f"  Final speed dev. : {self.omega[-1]:.6f} pu"
        )


# A rotor angle beyond this is unambiguously a loss of synchronism --
# no real machine recovers from swinging past 180 degrees, since the
# electrical power then acts to accelerate rather than restrain it.
INSTABILITY_ANGLE_THRESHOLD_RAD = math.pi


def simulate_swing_equation(
    params: SwingEquationParams,
    clearing_time: float,
    simulation_time: float = 2.0,
    time_step: float = 0.01,
) -> SwingCurve:
    """Integrate the swing equation through fault-on and post-fault phases.

    Args:
        params: Machine and network parameters.
        clearing_time: How long the fault-on condition persists before
            the network switches to the post-fault reactance, seconds.
        simulation_time: Total simulated duration, seconds.
        time_step: Spacing of the returned time samples, seconds (the
            underlying solver uses adaptive internal steps regardless;
            this only controls the OUTPUT sampling density).

    Returns:
        A SwingCurve with the full time history and a stability verdict.

    Raises:
        StabilityError: if clearing_time exceeds simulation_time, or if
            no pre-fault equilibrium exists.
    """
    if clearing_time < 0:
        raise StabilityError(f"clearing_time cannot be negative, got {clearing_time}.")
    if clearing_time >= simulation_time:
        raise StabilityError(
            f"clearing_time ({clearing_time}s) must be less than "
            f"simulation_time ({simulation_time}s)."
        )
    if time_step <= 0:
        raise StabilityError(f"time_step must be positive, got {time_step}.")

    delta_0 = params.equilibrium_angle(params.x_prefault)
    m_inv = 1.0 / (2 * params.h_constant)  # coefficient of (Pm - Pe) in d(omega)/dt

    def rhs(t: float, y: np.ndarray, x_total: float) -> list[float]:
        delta, omega = y
        p_e = params.electrical_power(delta, x_total)
        d_delta = params.omega_s * omega
        d_omega = m_inv * (params.p_mechanical - p_e)
        return [d_delta, d_omega]

    # --- Phase 1: fault-on, from t=0 to t=clearing_time ---
    t_fault_eval = np.arange(0.0, clearing_time, time_step)
    if t_fault_eval.size == 0 or t_fault_eval[-1] < clearing_time:
        t_fault_eval = np.append(t_fault_eval, clearing_time)

    sol_fault = solve_ivp(
        rhs,
        t_span=(0.0, clearing_time),
        y0=[delta_0, 0.0],
        t_eval=t_fault_eval,
        args=(params.x_fault,),
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol_fault.success:
        raise StabilityError(f"Fault-on integration failed: {sol_fault.message}")

    # --- Phase 2: post-fault, from t=clearing_time to t=simulation_time ---
    delta_at_clearing = sol_fault.y[0, -1]
    omega_at_clearing = sol_fault.y[1, -1]

    t_post_eval = np.arange(clearing_time, simulation_time, time_step)
    if t_post_eval.size == 0 or t_post_eval[-1] < simulation_time:
        t_post_eval = np.append(t_post_eval, simulation_time)

    sol_post = solve_ivp(
        rhs,
        t_span=(clearing_time, simulation_time),
        y0=[delta_at_clearing, omega_at_clearing],
        t_eval=t_post_eval,
        args=(params.x_postfault,),
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol_post.success:
        raise StabilityError(f"Post-fault integration failed: {sol_post.message}")

    # Combine, dropping the duplicated boundary point.
    time = np.concatenate([sol_fault.t, sol_post.t[1:]])
    delta = np.concatenate([sol_fault.y[0], sol_post.y[0, 1:]])
    omega = np.concatenate([sol_fault.y[1], sol_post.y[1, 1:]])

    max_angle = float(np.max(np.abs(delta)))
    if max_angle >= INSTABILITY_ANGLE_THRESHOLD_RAD:
        status = StabilityStatus.UNSTABLE
    else:
        # A stable swing should also be decelerating (turning back) by
        # the end of the simulated window; if it is still accelerating
        # away at the final sample, the result is ambiguous rather than
        # confidently stable -- flagged rather than guessed.
        still_diverging = (
            len(delta) > 2
            and (delta[-1] - delta[-2]) * (delta[-2] - delta[-3]) > 0
            and abs(delta[-1] - delta[0]) > math.radians(5)
            and omega[-1] * (delta[-1] - delta_0) > 0
        )
        status = StabilityStatus.INDETERMINATE if still_diverging else StabilityStatus.STABLE

    return SwingCurve(
        time=time,
        delta=delta,
        omega=omega,
        clearing_time=clearing_time,
        status=status,
    )


def find_critical_clearing_time(
    params: SwingEquationParams,
    simulation_time: float = 2.0,
    search_upper_bound: float = 1.0,
    precision: float = 0.001,
) -> float:
    """Estimate the critical clearing time (CCT) by bisection.

    Repeatedly integrates the swing equation at candidate clearing
    times, narrowing the search interval between the largest known
    stable time and the smallest known unstable time until the interval
    width is below `precision`.

    Args:
        params: Machine and network parameters.
        simulation_time: Duration to simulate at each trial.
        search_upper_bound: Upper bound of the search interval, seconds.
            Must be confirmed unstable for bisection to make sense; if
            it is not, the search range is widened automatically.
        precision: Desired resolution of the returned CCT, seconds.

    Returns:
        The estimated critical clearing time, seconds.

    Raises:
        StabilityError: if even a near-zero clearing time is unstable
            (the system is unstable regardless of clearing speed), or
            if a stable upper bound cannot be established.
    """
    if precision <= 0:
        raise StabilityError(f"precision must be positive, got {precision}.")

    lower = 0.001  # a near-instantaneous clearing time
    lower_curve = simulate_swing_equation(params, lower, simulation_time)
    if lower_curve.status is not StabilityStatus.STABLE:
        raise StabilityError(
            "The system is unstable even for a near-instantaneous fault "
            "clearing time. No critical clearing time exists under these "
            "conditions -- check the fault severity (x_fault) and "
            "post-fault network strength (x_postfault)."
        )

    upper = search_upper_bound
    upper_curve = simulate_swing_equation(params, upper, simulation_time)
    expansion_attempts = 0
    while upper_curve.status is StabilityStatus.STABLE:
        expansion_attempts += 1
        if expansion_attempts > 10 or upper >= simulation_time * 0.95:
            raise StabilityError(
                f"Could not find an unstable clearing time within the "
                f"simulated window (up to {simulation_time}s). The system "
                f"may be stable for any clearing time in this range, or "
                f"simulation_time needs to be extended."
            )
        upper *= 1.5
        upper_curve = simulate_swing_equation(params, upper, simulation_time)

    while (upper - lower) > precision:
        mid = (lower + upper) / 2.0
        mid_curve = simulate_swing_equation(params, mid, simulation_time)
        if mid_curve.status is StabilityStatus.STABLE:
            lower = mid
        else:
            upper = mid

    return lower


@dataclass
class EqualAreaResult:
    """Result of an equal-area criterion evaluation.

    Attributes:
        delta_0: Pre-fault equilibrium angle, radians.
        delta_clearing: Rotor angle at fault clearing, radians.
        delta_max: Maximum rotor angle the equal-area criterion predicts
            (where the post-fault decelerating area balances A1), or the
            angle at which A2 cannot reach A1 (instability), radians.
        area_accelerating: A1, the accelerating area, per unit.
        area_decelerating_available: The maximum possible A2 (integrated
            out to the point where P_e = P_m again post-fault, i.e. the
            point of maximum possible deceleration area), per unit.
        stable: Whether A1 <= area_decelerating_available.
    """

    delta_0: float
    delta_clearing: float
    delta_max: float
    area_accelerating: float
    area_decelerating_available: float
    stable: bool

    @property
    def margin(self) -> float:
        """Stability margin: how much decelerating area is left over
        (positive = stable with margin, negative = unstable by that much)."""
        return self.area_decelerating_available - self.area_accelerating


def equal_area_criterion(
    params: SwingEquationParams, clearing_angle: float
) -> EqualAreaResult:
    """Evaluate the equal-area criterion for a given clearing angle.

    Computes the accelerating area A1 (from the pre-fault equilibrium
    to the clearing angle, under the fault-on power-angle curve) and
    compares it against the maximum available decelerating area A2
    (from the clearing angle to the point where the post-fault curve
    would again reach P_m on its far side), per Saadat Ch. 11.

    This is independent of clearing TIME -- it only depends on the
    clearing ANGLE, which is what makes it a purely algebraic/graphical
    method rather than requiring time-domain integration. Combined with
    `simulate_swing_equation`, the two methods can cross-check each
    other: the angle reached at the critical clearing TIME should match
    the critical clearing ANGLE this function finds by setting margin=0.

    Args:
        params: Machine and network parameters.
        clearing_angle: The rotor angle at which the fault is assumed
            to clear, radians (obtained either from a time-domain run,
            or swept independently to find the critical angle).

    Returns:
        An EqualAreaResult with both areas and the stability verdict.
    """
    delta_0 = params.equilibrium_angle(params.x_prefault)
    p_max_fault = params.p_max(params.x_fault)
    p_max_post = params.p_max(params.x_postfault)

    if p_max_post <= 0:
        raise StabilityError(
            "Post-fault network has zero transfer capability; equal-area "
            "analysis requires a post-fault path with P_max > 0."
        )

    # The post-fault curve's far equilibrium: P_max_post*sin(delta) = Pm,
    # on the far (decelerating) side, i.e. pi - arcsin(Pm/Pmax_post).
    ratio_post = params.p_mechanical / p_max_post
    if abs(ratio_post) > 1.0:
        raise StabilityError(
            "The post-fault network cannot sustain P_mechanical at all "
            "(P_m exceeds P_max on the post-fault curve) -- the system is "
            "unstable for ANY clearing time; equal-area analysis of a "
            "specific clearing angle is not meaningful here."
        )
    delta_max_possible = math.pi - math.asin(ratio_post)

    def accelerating_integrand(delta: float) -> float:
        return params.p_mechanical - p_max_fault * math.sin(delta)

    def decelerating_integrand(delta: float) -> float:
        return p_max_post * math.sin(delta) - params.p_mechanical

    area_accelerating, _ = _quad(accelerating_integrand, delta_0, clearing_angle)
    area_decelerating_available, _ = _quad(
        decelerating_integrand, clearing_angle, delta_max_possible
    )

    stable = area_accelerating <= area_decelerating_available

    # Find the actual delta_max (where A2 consumed so far equals A1),
    # by integrating forward from the clearing angle until the running
    # decelerating area matches area_accelerating.
    if stable:
        delta_max = _solve_for_delta_max(
            params, clearing_angle, area_accelerating, delta_max_possible
        )
    else:
        delta_max = delta_max_possible

    return EqualAreaResult(
        delta_0=delta_0,
        delta_clearing=clearing_angle,
        delta_max=delta_max,
        area_accelerating=area_accelerating,
        area_decelerating_available=area_decelerating_available,
        stable=stable,
    )


def _solve_for_delta_max(
    params: SwingEquationParams,
    clearing_angle: float,
    target_area: float,
    upper_bound: float,
) -> float:
    """Bisection search for the angle where the running decelerating
    area (from clearing_angle onward) equals target_area."""
    p_max_post = params.p_max(params.x_postfault)

    def running_area(delta_end: float) -> float:
        value, _ = _quad(
            lambda d: p_max_post * math.sin(d) - params.p_mechanical,
            clearing_angle,
            delta_end,
        )
        return value

    lo, hi = clearing_angle, upper_bound
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if running_area(mid) < target_area:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def power_angle_curve(
    p_max: float, n_points: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Sample points along a P_e = P_max*sin(delta) curve, for plotting.

    Returns:
        (delta_degrees, p_e) arrays spanning 0 to 180 degrees.
    """
    delta_deg = np.linspace(0, 180, n_points)
    p_e = p_max * np.sin(np.radians(delta_deg))
    return delta_deg, p_e


def find_critical_clearing_angle(
    params: SwingEquationParams, precision: float = 1e-5
) -> float:
    """Find the critical clearing ANGLE via the equal-area criterion.

    Bisects on clearing angle directly (rather than clearing time),
    searching for the angle where the equal-area margin crosses zero.
    This is independent of, and can be cross-checked against, the
    critical clearing TIME found by `find_critical_clearing_time`, which
    uses time-domain integration instead -- the two should agree once
    the corresponding clearing time's angle is compared.

    Returns:
        The critical clearing angle, radians.
    """
    delta_0 = params.equilibrium_angle(params.x_prefault)
    p_max_post = params.p_max(params.x_postfault)
    ratio_post = params.p_mechanical / p_max_post
    delta_max_possible = math.pi - math.asin(ratio_post)

    lo, hi = delta_0, delta_max_possible
    for _ in range(80):
        mid = (lo + hi) / 2.0
        result = equal_area_criterion(params, mid)
        if result.stable:
            lo = mid
        else:
            hi = mid
        if hi - lo < precision:
            break
    return (lo + hi) / 2.0
