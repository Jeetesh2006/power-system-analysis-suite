"""
Power System Analysis Suite -- entry point.

Phase 4 status: no GUI yet (Phase 9). This script demonstrates the
computational modules built so far: it loads an IEEE case, builds
Y-Bus and Z-Bus, solves the load flow with both algorithms, compares
them, and validates against published IEEE reference data.

Run:
    python main.py                  # IEEE 6-bus (default)
    python main.py ieee_14_bus      # includes published-data validation
    python main.py ieee_30_bus
"""

from __future__ import annotations

import sys

import numpy as np

from app.analysis.distribution import solve_radial_distribution
from app.analysis.fast_decoupled import solve_fast_decoupled
from app.analysis.fault_analysis import (
    calculate_line_to_line_fault,
    calculate_single_line_to_ground_fault,
    calculate_three_phase_fault,
)
from app.analysis.newton_raphson import solve_newton_raphson
from app.analysis.stability import (
    SwingEquationParams,
    equal_area_criterion,
    find_critical_clearing_angle,
    find_critical_clearing_time,
    simulate_swing_equation,
)
from app.analysis.validation import compare_solvers, validate_ieee_14_bus
from app.config import DATABASE_PATH, TEST_CASES_DIR
from app.core.ybus import build_ybus, check_ybus_symmetry, is_connected
from app.core.zbus import build_zbus_from_ybus, thevenin_impedance, verify_zbus
from app.database.case_repository import CaseRepository
from app.database.result_repository import ResultRepository
from app.models.network import PowerSystemNetwork

RULE = "=" * 70


def section(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def main() -> None:
    case_name = (sys.argv[1] if len(sys.argv) > 1 else "ieee_6_bus").replace(".json", "")
    case_path = TEST_CASES_DIR / f"{case_name}.json"

    if not case_path.exists():
        available = sorted(p.stem for p in TEST_CASES_DIR.glob("*.json"))
        print(f"Case '{case_name}' not found. Available: {', '.join(available)}")
        return

    network = PowerSystemNetwork.load_json(case_path)

    # --- Network summary ---
    section(f"NETWORK: {network.name}")
    print(f"  Base MVA     : {network.base_mva}")
    print(f"  Buses        : {network.bus_count}")
    print(f"  Generators   : {len(network.generators)}")
    print(f"  Loads        : {len(network.loads)}")
    print(f"  Branches     : {network.branch_count} "
          f"({len(network.lines)} lines, {len(network.transformers)} transformers)")
    problems = network.validate_topology()
    print(f"  Topology     : {'OK' if not problems else '; '.join(problems)}")
    print(f"  Connected    : {'yes' if is_connected(network) else 'NO (islanded)'}")

    # --- Y-Bus / Z-Bus ---
    section("Y-BUS / Z-BUS")
    ybus, index_map = build_ybus(network)
    non_zero = int(np.count_nonzero(ybus))
    print(f"  Y-Bus shape  : {ybus.shape[0]} x {ybus.shape[1]}")
    print(f"  Sparsity     : {100 * (1 - non_zero / ybus.size):.1f}% zeros")
    print(f"  Symmetric    : {'yes' if check_ybus_symmetry(ybus) else 'NO'}")

    zbus = build_zbus_from_ybus(ybus)
    verified, max_error = verify_zbus(ybus, zbus)
    print(f"  Z x Y = I    : {'VERIFIED' if verified else 'FAILED'} "
          f"(max error {max_error:.2e})")

    # --- Load flow, both solvers ---
    section("LOAD FLOW")
    nr = solve_newton_raphson(
        PowerSystemNetwork.load_json(case_path),
        tolerance=1e-10, max_iterations=50, enforce_reactive_limits=False,
    )
    fd = solve_fast_decoupled(
        PowerSystemNetwork.load_json(case_path),
        tolerance=1e-10, max_iterations=300, enforce_reactive_limits=False,
    )

    for result in (nr, fd):
        print(f"\n{result.summary()}")

    print("\n  Convergence history (max mismatch per iteration):")
    print(f"    Newton-Raphson : {', '.join(f'{m:.2e}' for m in nr.mismatch_history)}")
    print(f"    Fast Decoupled : {', '.join(f'{m:.2e}' for m in fd.mismatch_history[:6])}"
          f"{' ...' if len(fd.mismatch_history) > 6 else ''}")

    cross = compare_solvers(nr, fd, tolerance=1e-6)
    print(f"\n  Solver cross-check: {'PASS' if cross.passed else 'FAIL'} "
          f"({cross.pass_count}/{len(cross.rows)} checks, "
          f"max difference {cross.max_error:.2e})")

    # --- Bus voltage profile ---
    section("BUS VOLTAGE PROFILE (Newton-Raphson)")
    print(f"  {'Bus':>4}  {'|V| (pu)':>9}  {'Angle (deg)':>12}  "
          f"{'P gen':>9}  {'Q gen':>9}  {'P load':>9}  {'Q load':>9}")
    print("  " + "-" * 68)
    for i, bus_number in enumerate(nr.bus_numbers):
        print(f"  {bus_number:>4}  {nr.vm[i]:>9.4f}  {nr.va_degrees[i]:>12.3f}  "
              f"{nr.p_gen[i]:>9.4f}  {nr.q_gen[i]:>9.4f}  "
              f"{nr.p_load[i]:>9.4f}  {nr.q_load[i]:>9.4f}")

    # --- IEEE validation, where reference data exists ---
    if case_name == "ieee_14_bus":
        section("VALIDATION AGAINST PUBLISHED IEEE 14-BUS DATA")
        report = validate_ieee_14_bus(nr)
        print(report.to_text())

    # --- Fault analysis demo ---
    section("FAULT ANALYSIS")
    demo_bus = network.buses[len(network.buses) // 2].bus_number
    print(f"  Demonstrating on bus {demo_bus} (bolted fault, Zf = 0)\n")

    fresh = PowerSystemNetwork.load_json(case_path)
    tp = calculate_three_phase_fault(fresh, faulted_bus=demo_bus)
    print(" ", tp.summary().replace("\n", "\n  "))

    print()
    fresh = PowerSystemNetwork.load_json(case_path)
    ll = calculate_line_to_line_fault(fresh, faulted_bus=demo_bus)
    print(" ", ll.summary().replace("\n", "\n  "))

    print(
        f"\n  Note: Line-to-Line fault current / Three-phase fault current = "
        f"{ll.fault_current_magnitude / tp.fault_current_magnitude:.4f} "
        f"(theory: sqrt(3)/2 = {3 ** 0.5 / 2:.4f})"
    )
    print(
        "\n  Single line-to-ground and double line-to-ground faults require "
        "zero-sequence impedance\n  data (Z0) at the faulted bus, which is "
        "not part of the standard IEEE case files\n  (Z0 depends on system "
        "grounding). See tests/test_fault_analysis.py for worked examples\n"
        "  with illustrative Z0 values."
    )

    # --- Transient stability demo (independent of the loaded network) ---
    section("TRANSIENT STABILITY (single machine, classical model)")
    params = SwingEquationParams(
        h_constant=5.0, p_mechanical=0.8, e_internal=1.2,
        x_prefault=0.65, x_fault=50.0, x_postfault=0.8, frequency_hz=50.0,
    )
    delta_0 = params.equilibrium_angle(params.x_prefault)
    print(f"  H = {params.h_constant} s, Pm = {params.p_mechanical} pu, "
          f"E' = {params.e_internal} pu")
    print(f"  Pre-fault equilibrium angle: {np.degrees(delta_0):.2f} deg\n")

    for clearing_ms in (50, 500):
        curve = simulate_swing_equation(
            params, clearing_time=clearing_ms / 1000.0, simulation_time=2.0
        )
        print(f"  Clearing at {clearing_ms:>4} ms -> {curve.status.value:<9} "
              f"(max rotor angle {curve.max_angle_deg:.1f} deg)")

    cct = find_critical_clearing_time(
        params, simulation_time=2.0, search_upper_bound=1.0, precision=0.001
    )
    critical_angle = find_critical_clearing_angle(params, precision=1e-6)
    print(f"\n  Critical clearing time (time-domain bisection): {cct*1000:.1f} ms")
    print(f"  Critical clearing angle (equal-area criterion) : "
          f"{np.degrees(critical_angle):.1f} deg")

    eac = equal_area_criterion(params, critical_angle)
    print(f"\n  Equal-area check at that angle: A1 = {eac.area_accelerating:.4f}, "
          f"A2 available = {eac.area_decelerating_available:.4f} "
          f"(margin {eac.margin:.4f}, ~0 expected at the critical point)")
    print(
        "\n  Note: the two methods are independent (one integrates the swing\n"
        "  equation over time, the other is pure algebra/quadrature); a small\n"
        "  gap between them is expected and documented in test_stability.py."
    )

    # --- Radial distribution demo (independent sample feeder) ---
    section("RADIAL DISTRIBUTION ANALYSIS (backward-forward sweep)")
    feeder = PowerSystemNetwork.load_json(
        TEST_CASES_DIR / "sample_radial_feeder_12_bus.json"
    )
    dist_result = solve_radial_distribution(feeder, tolerance=1e-10)
    print(" ", dist_result.summary().replace("\n", "\n  "))
    print(f"\n  {'Bus':>4}  {'|V| (pu)':>9}  {'Drop %':>8}")
    print("  " + "-" * 26)
    for bus_number in sorted(dist_result.bus_voltages):
        vm = abs(dist_result.bus_voltages[bus_number])
        drop = dist_result.voltage_drop_percent_at(bus_number)
        print(f"  {bus_number:>4}  {vm:>9.5f}  {drop:>7.3f}%")

    # --- Persistence demo ---
    section("DATABASE PERSISTENCE (SQLite)")
    case_repo = CaseRepository(DATABASE_PATH)
    result_repo = ResultRepository(DATABASE_PATH)

    saved_id = case_repo.save_case(network)
    print(f"  Saved '{network.name}' as case #{saved_id} in {DATABASE_PATH}")

    reloaded = case_repo.load_case(saved_id)
    print(f"  Reloaded: {reloaded}")

    result_id = result_repo.save_result(
        case_id=saved_id,
        analysis_type="load_flow",
        result_data={
            "bus_numbers": nr.bus_numbers, "vm": nr.vm, "va": nr.va,
            "total_p_loss": nr.total_p_loss, "iterations": nr.iterations,
        },
        method=nr.method.value,
        converged=nr.converged,
    )
    print(f"  Saved load flow result as history entry #{result_id}")

    history = result_repo.list_results(saved_id)
    print(f"  Analysis history for this case ({len(history)} entr"
          f"{'y' if len(history)==1 else 'ies'}):")
    for entry in history:
        print(f"    #{entry['id']}: {entry['analysis_type']} "
              f"({entry['method']}) at {entry['created_at']}")

    print(f"\n  All cases currently in the database:")
    for case in case_repo.list_cases():
        print(f"    #{case['id']}: {case['name']} ({case['bus_count']} buses)")

    case_repo.close()
    result_repo.close()

    print(f"\n{RULE}")


if __name__ == "__main__":
    main()
