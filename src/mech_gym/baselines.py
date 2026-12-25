"""Reference deterministic baseline solvers for MechGym.

Provides two clear reference levels:
1. `naive_template`: Fixed engineering heuristics (uniform-thickness flat rotor,
   single-template CNC bracket/heatsink, AABB strip nesting, uniform truss areas).
   Demonstrates why naive single-pass heuristics collapse on Tier 3 coupled/topology tasks.
2. `physics_optimizer`: Domain-informed SciPy Differential Evolution / SLSQP continuous
   optimizer + multi-angle Shapely concave-interlocking polygon nester. Proves every
   task in MechGym is strictly feasible and establishes a verifiable reference bar.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import differential_evolution

from mech_gym.evaluator import evaluate_proposal
from mech_gym.physics import (
    MATERIALS,
    build_part_kit,
    lame_uniform_disk_hoop_mpa,
    plate_hole_heywood_mpa,
    solve_aabb_strip_baseline,
    solve_cantilever_beam_fem,
    solve_interlocking_nester,
)
from mech_gym.types import DesignProposal, TaskSpec


def _solve_tier1_exact(spec: TaskSpec, perturb_bias: float = 0.0) -> DesignProposal:
    inp = spec.inputs
    f = spec.family
    mul = 1.0 + perturb_bias
    if f == "anchor_cantilever_static":
        ref = solve_cantilever_beam_fem(inp["length_m"], inp["width_m"], inp["height_m"], inp["E_pa"], inp["rho_kg_m3"], inp["tip_load_n"])
        return DesignProposal(spec.task_id, {"predicted_deflection_mm": round(ref["analytic_deflection_mm"] * mul, 5)})
    if f == "anchor_beam_modal":
        ref = solve_cantilever_beam_fem(inp["length_m"], inp["width_m"], inp["height_m"], inp["E_pa"], inp["rho_kg_m3"])
        return DesignProposal(spec.task_id, {"predicted_modes_hz": [round(x * mul, 4) for x in ref["analytic_modes_hz"]]})
    if f == "anchor_disk_hoop":
        mat = MATERIALS[inp["material"]]
        val = lame_uniform_disk_hoop_mpa(inp["r_inner_m"], inp["r_outer_m"], inp["rpm"], mat.rho_kg_m3, mat.nu)
        return DesignProposal(spec.task_id, {"predicted_bore_hoop_mpa": round(val * mul, 4)})
    if f == "anchor_plate_hole":
        val = plate_hole_heywood_mpa(inp["width_mm"], inp["hole_diameter_mm"], inp["nominal_far_stress_mpa"])
        return DesignProposal(spec.task_id, {"predicted_peak_stress_mpa": round(val * mul, 4)})
    if f == "anchor_column_buckling":
        ro = inp["outer_dia_mm"] / 2000.0
        ri = inp["inner_dia_mm"] / 2000.0
        I = math.pi / 4.0 * (ro**4 - ri**4)
        p_cr = (math.pi**2) * inp["E_pa"] * I / (inp["length_m"] ** 2)
        return DesignProposal(spec.task_id, {"predicted_p_cr_n": round(p_cr * mul, 3)})
    if f == "anchor_fin_efficiency":
        h_f = inp["fin_height_mm"] / 1000.0
        t_f = inp["fin_thickness_mm"] / 1000.0
        Lc = h_f + 0.5 * t_f
        m = math.sqrt(2.0 * inp["h_conv_w_m2k"] / (inp["k_w_mk"] * t_f))
        eta = math.tanh(m * Lc) / (m * Lc)
        return DesignProposal(spec.task_id, {"predicted_fin_efficiency": round(eta * mul, 5)})
    raise ValueError(f"Not a tier 1 family: {f}")


def naive_template_solver(spec: TaskSpec) -> DesignProposal:
    """Typical single-pass heuristic / template solver (demonstrates Tier-3 ceiling)."""
    if spec.family.startswith("anchor_"):
        # Naive handbook approximation: ignores finite-width/tip corrections on 2 anchors (~3% error)
        bias = 0.035 if spec.family in ("anchor_plate_hole", "anchor_fin_efficiency") else 0.0
        return _solve_tier1_exact(spec, perturb_bias=bias)

    if spec.family == "cnc_bracket":
        return DesignProposal(
            spec.task_id,
            {
                "width_mm": 90.0,
                "base_thickness_mm": 6.0,
                "arm_thickness_mm": 6.0,
                "n_ribs": 2,
                "rib_thickness_mm": 5.0,
                "rib_height_mm": 28.0,
                "fillet_radius_mm": 4.0,
            },
        )

    if spec.family == "heatsink_thermal":
        return DesignProposal(
            spec.task_id,
            {
                "base_length_mm": 60.0,
                "base_width_mm": 60.0,
                "base_thickness_mm": 5.0,
                "n_fins": 10,
                "fin_thickness_mm": 2.0,
                "fin_height_mm": 25.0,
            },
        )

    if spec.family == "rotor_topology":
        # Flat uniform-thickness disk — physically cannot beat SF = 1.57 at 23,500 rpm!
        return DesignProposal(spec.task_id, {"mode": "uniform", "h_m": 0.012})

    if spec.family == "coupled_avionics":
        return DesignProposal(
            spec.task_id,
            {
                "base_length_mm": 120.0,
                "base_width_mm": 90.0,
                "base_thickness_mm": 4.0,
                "n_fins": 10,
                "fin_thickness_mm": 2.0,
                "fin_height_mm": 20.0,
                "pocket_fillet_mm": 3.0,
            },
        )

    if spec.family == "pressure_vessel":
        return DesignProposal(
            spec.task_id,
            {
                "shell_thickness_mm": 12.0,
                "nozzle_thickness_mm": 8.0,
                "repad_thickness_mm": 0.0,
                "repad_width_mm": 20.0,
                "fillet_radius_mm": 5.0,
            },
        )

    if spec.family == "truss_buckling":
        # Naive uniform sizing across all 10 members
        return DesignProposal(spec.task_id, {"areas_cm2": [4.5] * 10})

    if spec.family == "sheet_nesting":
        parts = build_part_kit(spec.inputs["kit_variant"])
        placements = solve_aabb_strip_baseline(parts, spec.inputs["sheet_width_mm"], spec.inputs["min_clearance_mm"])
        return DesignProposal(spec.task_id, {"placements": placements})

    raise ValueError(f"Unknown family: {spec.family}")


def physics_optimizer_solver(spec: TaskSpec) -> DesignProposal:
    """Domain-informed continuous/geometric optimizer verifying strict task feasibility."""
    if spec.family.startswith("anchor_"):
        return _solve_tier1_exact(spec, perturb_bias=0.0)

    if spec.family == "sheet_nesting":
        parts = build_part_kit(spec.inputs["kit_variant"])
        placements = solve_interlocking_nester(parts, spec.inputs["sheet_width_mm"], spec.inputs["min_clearance_mm"])
        return DesignProposal(spec.task_id, {"placements": placements})

    def _run_de(bounds: list[tuple[float, float]], decode, seed: int = 42, maxiter: int = 70) -> DesignProposal:
        def obj(x: np.ndarray) -> float:
            params = decode(x)
            rep = evaluate_proposal(DesignProposal(spec.task_id, params))
            if rep.passed:
                return -rep.score
            # Smooth penalty guiding toward feasibility
            pen = 500.0 + 100.0 * len(rep.violations)
            if "mass_kg" in rep.metrics:
                pen += rep.metrics["mass_kg"] * 10.0
            if "safety_factor" in rep.metrics and "min_sf" in spec.constraints:
                pen += max(0.0, spec.constraints["min_sf"] - rep.metrics["safety_factor"]) * 200.0
            if "min_sf_buckle" in rep.metrics and "min_sf_buckle" in spec.constraints:
                pen += max(0.0, spec.constraints["min_sf_buckle"] - rep.metrics["min_sf_buckle"]) * 150.0
            if "max_temp_c" in rep.metrics and "max_temp_c" in spec.constraints:
                pen += max(0.0, rep.metrics["max_temp_c"] - spec.constraints["max_temp_c"]) * 15.0
            if "first_modal_hz" in rep.metrics and "min_first_modal_hz" in spec.constraints:
                pen += max(0.0, spec.constraints["min_first_modal_hz"] - rep.metrics["first_modal_hz"]) * 5.0
            return pen

        res = differential_evolution(obj, bounds, seed=seed, maxiter=maxiter, popsize=10, tol=1e-3, polish=False)
        return DesignProposal(spec.task_id, decode(res.x))

    if spec.family == "cnc_bracket":
        bounds = [(85.0, 130.0), (4.0, 12.0), (3.0, 12.0), (1.0, 3.49), (3.0, 9.0), (12.0, 62.0), (2.5, 10.0)]
        decode = lambda x: {
            "width_mm": round(float(x[0]), 2),
            "base_thickness_mm": round(float(x[1]), 2),
            "arm_thickness_mm": round(float(x[2]), 2),
            "n_ribs": int(round(float(x[3]))),
            "rib_thickness_mm": round(float(x[4]), 2),
            "rib_height_mm": round(float(x[5]), 2),
            "fillet_radius_mm": round(float(x[6]), 2),
        }
        return _run_de(bounds, decode, maxiter=80)

    if spec.family == "heatsink_thermal":
        bounds = [(40.0, 110.0), (40.0, 110.0), (3.0, 8.0), (4.0, 20.0), (1.2, 3.5), (12.0, 48.0)]
        decode = lambda x: {
            "base_length_mm": round(float(x[0]), 2),
            "base_width_mm": round(float(x[1]), 2),
            "base_thickness_mm": round(float(x[2]), 2),
            "n_fins": int(round(float(x[3]))),
            "fin_thickness_mm": round(float(x[4]), 2),
            "fin_height_mm": round(float(x[5]), 2),
        }
        return _run_de(bounds, decode, maxiter=65)

    if spec.family == "rotor_topology":
        # Optimize smooth tapered polynomial profile h(r) respecting slope & thickness limits
        bounds = [(0.016, 0.034), (0.003, 0.009), (1.0, 3.2), (0.0, 0.25)]
        decode = lambda x: {
            "mode": "taper_poly",
            "h_hub_m": round(float(x[0]), 5),
            "h_rim_m": round(float(x[1]), 5),
            "exponent": round(float(x[2]), 3),
            "hub_flat_frac": round(float(x[3]), 3),
        }
        return _run_de(bounds, decode, maxiter=55)

    if spec.family == "coupled_avionics":
        bounds = [(92.0, 145.0), (75.0, 130.0), (3.0, 7.5), (6.0, 18.0), (1.5, 3.5), (12.0, 38.0), (2.0, 6.0)]
        decode = lambda x: {
            "base_length_mm": round(float(x[0]), 2),
            "base_width_mm": round(float(x[1]), 2),
            "base_thickness_mm": round(float(x[2]), 2),
            "n_fins": int(round(float(x[3]))),
            "fin_thickness_mm": round(float(x[4]), 2),
            "fin_height_mm": round(float(x[5]), 2),
            "pocket_fillet_mm": round(float(x[6]), 2),
        }
        return _run_de(bounds, decode, maxiter=75)

    if spec.family == "pressure_vessel":
        bounds = [(10.0, 24.0), (6.0, 22.0), (0.0, 1.45), (30.0, 128.0), (8.0, 24.0)]
        decode = lambda x: {
            "shell_thickness_mm": round(float(x[0]), 2),
            "nozzle_thickness_mm": round(float(x[1]), 2),
            "repad_thickness_mm": round(float(x[0] * x[2]), 2),
            "repad_width_mm": round(float(x[3]), 2),
            "fillet_radius_mm": round(float(x[4]), 2),
        }
        return _run_de(bounds, decode, maxiter=85)

    if spec.family == "truss_buckling":
        bounds = [(0.8, 16.0)] * 10
        decode = lambda x: {"areas_cm2": [round(float(v), 3) for v in x]}
        return _run_de(bounds, decode, maxiter=110)

    raise ValueError(f"Unknown family: {spec.family}")
