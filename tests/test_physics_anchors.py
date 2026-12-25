"""Independent continuum-mechanics verification of MechGym's physics solvers."""

from __future__ import annotations

import math

from mech_gym.physics import (
    MATERIALS,
    build_part_kit,
    evaluate_profile_fn,
    lame_uniform_disk_hoop_mpa,
    plate_hole_heywood_mpa,
    solve_aabb_strip_baseline,
    solve_axisymmetric_rotor_fem,
    solve_cantilever_beam_fem,
    solve_interlocking_nester,
    verify_nesting_layout,
)


def test_rotor_fem_matches_exact_lame_solution():
    mat = MATERIALS["Ti-6Al-4V"]
    r_i, r_o, rpm = 0.036, 0.142, 14800.0
    exact = lame_uniform_disk_hoop_mpa(r_i, r_o, rpm, mat.rho_kg_m3, mat.nu)
    # Must match Lame regardless of uniform thickness h0
    for h0 in (0.005, 0.012, 0.030):
        res = solve_axisymmetric_rotor_fem(r_i, r_o, rpm, mat, evaluate_profile_fn({"mode": "uniform", "h_m": h0}, r_i, r_o), n_elems=160)
        rel_err = abs(float(res["bore_hoop_mpa"]) - exact) / exact * 100.0
        assert rel_err < 0.15, f"h0={h0}: FEM={res['bore_hoop_mpa']:.3f} vs Lame={exact:.3f} ({rel_err:.3f}%)"


def test_cantilever_beam_fem_matches_euler_bernoulli_static_and_3_modes():
    res = solve_cantilever_beam_fem(
        length_m=0.435, width_m=0.024, height_m=0.014, E_pa=207.0e9, rho_kg_m3=7850.0, tip_load_n=185.0
    )
    rel_defl = abs(res["tip_deflection_mm"] - res["analytic_deflection_mm"]) / res["analytic_deflection_mm"] * 100.0
    assert rel_defl < 0.01
    for f_fem, f_ana in zip(res["modes_hz"], res["analytic_modes_hz"]):
        assert abs(f_fem - f_ana) / f_ana * 100.0 < 0.15


def test_plate_hole_kirsch_limit():
    # As d/W -> 0, Kt -> 3.0
    stress = plate_hole_heywood_mpa(width_mm=1000.0, hole_diameter_mm=1.0, nominal_far_stress_mpa=100.0)
    assert math.isclose(stress, 300.0, rel_tol=5e-3)


def test_nesting_zero_overlap_and_utilization_gain():
    parts = build_part_kit("standard")
    aabb = solve_aabb_strip_baseline(parts, 1000.0, 2.0)
    inter = solve_interlocking_nester(parts, 1000.0, 2.0)
    v_aabb = verify_nesting_layout(parts, aabb, 1000.0, 2.0)
    v_inter = verify_nesting_layout(parts, inter, 1000.0, 2.0)
    assert v_aabb["feasible"] and v_aabb["max_overlap_mm2"] < 1e-3
    assert v_inter["feasible"] and v_inter["max_overlap_mm2"] < 1e-3
    assert v_inter["utilization_pct"] > v_aabb["utilization_pct"] + 12.0
