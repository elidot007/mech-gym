"""Blind deterministic evaluator & Markdown/JSON leaderboard reporter."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

from mech_gym.physics import (
    MATERIALS,
    build_part_kit,
    evaluate_cnc_bracket,
    evaluate_coupled_avionics_chassis,
    evaluate_heatsink_thermal,
    evaluate_pressure_vessel_nozzle,
    evaluate_profile_fn,
    lame_uniform_disk_hoop_mpa,
    plate_hole_heywood_mpa,
    solve_cantilever_beam_fem,
    solve_planar_truss_buckling,
    solve_rotor_with_mesh_convergence,
    verify_nesting_layout,
)
from mech_gym.tasks import get_task, list_tasks
from mech_gym.types import DesignProposal, SuiteSummary, TaskSpec, TaskTier, VerificationReport


def _score_anchor(rel_err_pct: float, tol_pct: float) -> tuple[bool, float]:
    passed = rel_err_pct <= tol_pct
    score = max(0.0, 100.0 * (1.0 - rel_err_pct / max(1e-6, 5.0 * tol_pct))) if passed else max(0.0, 40.0 * (1.0 - min(1.0, rel_err_pct / 50.0)))
    return passed, round(score, 2)


def _score_mass_min(feasible: bool, mass_kg: float, max_mass_kg: float, ideal_frac: float = 0.55) -> float:
    if not feasible:
        return 0.0
    # 70 pts for strict feasibility + up to 30 pts for lightweight optimality
    ideal = max_mass_kg * ideal_frac
    ratio = (max_mass_kg - mass_kg) / max(1e-9, max_mass_kg - ideal)
    bonus = 30.0 * max(0.0, min(1.0, ratio))
    return round(70.0 + bonus, 2)


def evaluate_proposal(proposal: DesignProposal) -> VerificationReport:
    """Deterministically verify a single candidate proposal against its TaskSpec."""
    t0 = time.perf_counter()
    spec = get_task(proposal.task_id)
    p = proposal.parameters
    inp = spec.inputs
    con = spec.constraints
    violations: list[str] = []
    metrics: dict[str, float] = {}
    mesh_conv: float | None = None
    notes = ""

    try:
        # ----- TIER 1 ANCHORS -----
        if spec.family == "anchor_cantilever_static":
            ref = solve_cantilever_beam_fem(
                inp["length_m"], inp["width_m"], inp["height_m"], inp["E_pa"], inp["rho_kg_m3"], inp["tip_load_n"]
            )
            pred = float(p["predicted_deflection_mm"])
            truth = float(ref["tip_deflection_mm"])
            rel = abs(pred - truth) / max(1e-9, abs(truth)) * 100.0
            passed, score = _score_anchor(rel, float(con["max_rel_error_pct"]))
            if not passed:
                violations.append(f"rel_error {rel:.3f}% > {con['max_rel_error_pct']}%")
            metrics = {"predicted_mm": pred, "reference_mm": round(truth, 5), "rel_error_pct": round(rel, 4)}
            feasible = passed

        elif spec.family == "anchor_beam_modal":
            ref = solve_cantilever_beam_fem(inp["length_m"], inp["width_m"], inp["height_m"], inp["E_pa"], inp["rho_kg_m3"])
            preds = [float(x) for x in p["predicted_modes_hz"]]
            truths = ref["modes_hz"]
            if len(preds) != 3:
                raise ValueError("predicted_modes_hz must have length 3")
            errs = [abs(a - b) / max(1e-9, abs(b)) * 100.0 for a, b in zip(preds, truths)]
            max_err = max(errs)
            passed, score = _score_anchor(max_err, float(con["max_rel_error_pct"]))
            if not passed:
                violations.append(f"max mode rel_error {max_err:.3f}% > {con['max_rel_error_pct']}%")
            metrics = {"max_rel_error_pct": round(max_err, 4), "ref_f1_hz": round(truths[0], 3), "ref_f3_hz": round(truths[2], 3)}
            feasible = passed

        elif spec.family == "anchor_disk_hoop":
            mat = MATERIALS[inp["material"]]
            truth = lame_uniform_disk_hoop_mpa(inp["r_inner_m"], inp["r_outer_m"], inp["rpm"], mat.rho_kg_m3, mat.nu)
            pred = float(p["predicted_bore_hoop_mpa"])
            rel = abs(pred - truth) / max(1e-9, abs(truth)) * 100.0
            passed, score = _score_anchor(rel, float(con["max_rel_error_pct"]))
            if not passed:
                violations.append(f"rel_error {rel:.3f}% > {con['max_rel_error_pct']}%")
            metrics = {"predicted_mpa": pred, "reference_mpa": round(truth, 4), "rel_error_pct": round(rel, 4)}
            feasible = passed

        elif spec.family == "anchor_plate_hole":
            truth = plate_hole_heywood_mpa(inp["width_mm"], inp["hole_diameter_mm"], inp["nominal_far_stress_mpa"])
            pred = float(p["predicted_peak_stress_mpa"])
            rel = abs(pred - truth) / max(1e-9, abs(truth)) * 100.0
            passed, score = _score_anchor(rel, float(con["max_rel_error_pct"]))
            if not passed:
                violations.append(f"rel_error {rel:.3f}% > {con['max_rel_error_pct']}%")
            metrics = {"predicted_mpa": pred, "reference_mpa": round(truth, 4), "rel_error_pct": round(rel, 4)}
            feasible = passed

        elif spec.family == "anchor_column_buckling":
            ro = inp["outer_dia_mm"] / 2000.0
            ri = inp["inner_dia_mm"] / 2000.0
            I = math.pi / 4.0 * (ro**4 - ri**4)
            truth = (math.pi**2) * inp["E_pa"] * I / (inp["length_m"] ** 2)
            pred = float(p["predicted_p_cr_n"])
            rel = abs(pred - truth) / max(1e-9, abs(truth)) * 100.0
            passed, score = _score_anchor(rel, float(con["max_rel_error_pct"]))
            if not passed:
                violations.append(f"rel_error {rel:.3f}% > {con['max_rel_error_pct']}%")
            metrics = {"predicted_n": pred, "reference_n": round(truth, 3), "rel_error_pct": round(rel, 4)}
            feasible = passed

        elif spec.family == "anchor_fin_efficiency":
            h_f = inp["fin_height_mm"] / 1000.0
            t_f = inp["fin_thickness_mm"] / 1000.0
            Lc = h_f + 0.5 * t_f
            m = math.sqrt(2.0 * inp["h_conv_w_m2k"] / (inp["k_w_mk"] * t_f))
            truth = math.tanh(m * Lc) / (m * Lc)
            pred = float(p["predicted_fin_efficiency"])
            rel = abs(pred - truth) / max(1e-9, abs(truth)) * 100.0
            passed, score = _score_anchor(rel, float(con["max_rel_error_pct"]))
            if not passed:
                violations.append(f"rel_error {rel:.3f}% > {con['max_rel_error_pct']}%")
            metrics = {"predicted_eta": pred, "reference_eta": round(truth, 5), "rel_error_pct": round(rel, 4)}
            feasible = passed

        # ----- TIER 2 & 3 DESIGN TASKS -----
        elif spec.family == "cnc_bracket":
            params = dict(p)
            params["arm_length_mm"] = inp["arm_length_mm"]
            res = evaluate_cnc_bracket(params, inp)
            violations.extend(res["dfm_violations"])
            if res["safety_factor"] < con["min_sf"]:
                violations.append(f"safety_factor {res['safety_factor']:.3f} < {con['min_sf']}")
            if "max_deflection_mm" in con and res["tip_deflection_mm"] > con["max_deflection_mm"]:
                violations.append(f"tip_deflection {res['tip_deflection_mm']:.3f} mm > {con['max_deflection_mm']}")
            if "min_first_modal_hz" in con and res["first_modal_hz"] < con["min_first_modal_hz"]:
                violations.append(f"first_modal_hz {res['first_modal_hz']:.1f} < {con['min_first_modal_hz']}")
            if res["mass_kg"] > con["max_mass_kg"]:
                violations.append(f"mass_kg {res['mass_kg']:.3f} > {con['max_mass_kg']}")
            feasible = len(violations) == 0
            passed = feasible
            score = _score_mass_min(feasible, res["mass_kg"], float(con["max_mass_kg"]))
            metrics = {
                "mass_kg": round(res["mass_kg"], 4),
                "safety_factor": round(res["safety_factor"], 3),
                "max_vm_mpa": round(res["max_vm_mpa"], 2),
                "tip_deflection_mm": round(res["tip_deflection_mm"], 4),
                "first_modal_hz": round(res["first_modal_hz"], 1),
            }

        elif spec.family == "heatsink_thermal":
            res = evaluate_heatsink_thermal(p, inp)
            violations.extend(res["dfm_violations"])
            if res["max_temp_c"] > con["max_temp_c"]:
                violations.append(f"max_temp_c {res['max_temp_c']:.2f} > {con['max_temp_c']}")
            if res["mass_kg"] > con["max_mass_kg"]:
                violations.append(f"mass_kg {res['mass_kg']:.4f} > {con['max_mass_kg']}")
            feasible = len(violations) == 0
            passed = feasible
            score = _score_mass_min(feasible, res["mass_kg"], float(con["max_mass_kg"]))
            metrics = {
                "mass_kg": round(res["mass_kg"], 4),
                "max_temp_c": round(res["max_temp_c"], 2),
                "fin_efficiency": round(res["fin_efficiency"], 4),
                "inter_fin_gap_mm": round(res["inter_fin_gap_mm"], 2),
            }

        elif spec.family == "rotor_topology":
            mat = MATERIALS[inp["material"]]
            h_fn = evaluate_profile_fn(p, inp["r_inner_m"], inp["r_outer_m"])
            res = solve_rotor_with_mesh_convergence(inp["r_inner_m"], inp["r_outer_m"], inp["rpm"], mat, h_fn)
            mesh_conv = round(float(res["mesh_convergence_pct"]), 4)
            if res["min_thickness_m"] * 1000.0 < inp["min_thickness_mm"] - 1e-4:
                violations.append(f"min_thickness {res['min_thickness_m']*1000:.2f} mm < {inp['min_thickness_mm']} mm")
            if res["max_thickness_m"] * 1000.0 > inp["max_thickness_mm"] + 1e-4:
                violations.append(f"max_thickness {res['max_thickness_m']*1000:.2f} mm > {inp['max_thickness_mm']} mm")
            if res["max_taper_slope"] > inp["max_taper_slope"] + 1e-4:
                violations.append(f"max_taper_slope {res['max_taper_slope']:.3f} > {inp['max_taper_slope']}")
            if res["safety_factor"] < con["min_sf"]:
                violations.append(f"safety_factor {res['safety_factor']:.3f} < {con['min_sf']}")
            if res["mass_kg"] > con["max_mass_kg"]:
                violations.append(f"mass_kg {res['mass_kg']:.3f} > {con['max_mass_kg']}")
            if mesh_conv > con["max_mesh_convergence_pct"]:
                violations.append(f"mesh_convergence {mesh_conv:.3f}% > {con['max_mesh_convergence_pct']}%")
            feasible = len(violations) == 0
            passed = feasible
            score = _score_mass_min(feasible, float(res["mass_kg"]), float(con["max_mass_kg"]))
            metrics = {
                "mass_kg": round(float(res["mass_kg"]), 4),
                "safety_factor": round(float(res["safety_factor"]), 3),
                "max_vm_mpa": round(float(res["max_vm_mpa"]), 2),
                "bore_hoop_mpa": round(float(res["bore_hoop_mpa"]), 2),
                "max_taper_slope": round(float(res["max_taper_slope"]), 3),
            }

        elif spec.family == "coupled_avionics":
            res = evaluate_coupled_avionics_chassis(p, inp)
            violations.extend(res["dfm_violations"])
            if res["max_temp_c"] > con["max_temp_c"]:
                violations.append(f"max_temp_c {res['max_temp_c']:.2f} > {con['max_temp_c']}")
            if res["safety_factor"] < con["min_sf"]:
                violations.append(f"safety_factor {res['safety_factor']:.3f} < {con['min_sf']}")
            if res["first_modal_hz"] < con["min_first_modal_hz"]:
                violations.append(f"first_modal_hz {res['first_modal_hz']:.1f} < {con['min_first_modal_hz']}")
            if res["mass_kg"] > con["max_mass_kg"]:
                violations.append(f"mass_kg {res['mass_kg']:.4f} > {con['max_mass_kg']}")
            feasible = len(violations) == 0
            passed = feasible
            score = _score_mass_min(feasible, res["mass_kg"], float(con["max_mass_kg"]))
            metrics = {
                "mass_kg": round(res["mass_kg"], 4),
                "max_temp_c": round(res["max_temp_c"], 2),
                "safety_factor": round(res["safety_factor"], 3),
                "first_modal_hz": round(res["first_modal_hz"], 1),
            }

        elif spec.family == "pressure_vessel":
            res = evaluate_pressure_vessel_nozzle(p, inp)
            violations.extend(res["violations"])
            if res["safety_factor"] < con["min_sf"]:
                violations.append(f"safety_factor {res['safety_factor']:.3f} < {con['min_sf']}")
            if res["asme_area_ratio"] < con["min_asme_area_ratio"]:
                violations.append(f"asme_area_ratio {res['asme_area_ratio']:.3f} < {con['min_asme_area_ratio']}")
            if res["mass_kg"] > con["max_mass_kg"]:
                violations.append(f"mass_kg {res['mass_kg']:.2f} > {con['max_mass_kg']}")
            feasible = len(violations) == 0
            passed = feasible
            score = _score_mass_min(feasible, res["mass_kg"], float(con["max_mass_kg"]), ideal_frac=0.65)
            metrics = {
                "mass_kg": round(res["mass_kg"], 2),
                "safety_factor": round(res["safety_factor"], 3),
                "asme_area_ratio": round(res["asme_area_ratio"], 3),
                "peak_stress_mpa": round(res["peak_stress_mpa"], 2),
            }

        elif spec.family == "truss_buckling":
            areas_m2 = [float(a) * 1.0e-4 for a in p["areas_cm2"]]
            if len(areas_m2) != len(inp["members"]):
                raise ValueError(f"Expected {len(inp['members'])} member areas")
            loads = {int(k): v for k, v in inp["loads_n"].items()}
            res = solve_planar_truss_buckling(
                inp["nodes_m"],
                inp["members"],
                areas_m2,
                inp["fixed_dofs"],
                loads,
                inp["E_pa"],
                inp["rho_kg_m3"],
                inp["yield_pa"],
                inp["hollow_ratio"],
            )
            if res["mechanism"]:
                violations.append("singular/unstable truss mechanism")
            if res["min_sf_yield"] < con["min_sf_yield"]:
                violations.append(f"min_sf_yield {res['min_sf_yield']:.3f} < {con['min_sf_yield']}")
            if res["min_sf_buckle"] < con["min_sf_buckle"]:
                violations.append(f"min_sf_buckle {res['min_sf_buckle']:.3f} < {con['min_sf_buckle']}")
            if res["max_disp_mm"] > con["max_disp_mm"]:
                violations.append(f"max_disp_mm {res['max_disp_mm']:.2f} > {con['max_disp_mm']}")
            if res["mass_kg"] > con["max_mass_kg"]:
                violations.append(f"mass_kg {res['mass_kg']:.2f} > {con['max_mass_kg']}")
            feasible = len(violations) == 0
            passed = feasible
            score = _score_mass_min(feasible, res["mass_kg"], float(con["max_mass_kg"]), ideal_frac=0.60)
            metrics = {
                "mass_kg": round(res["mass_kg"], 3),
                "min_sf_yield": round(res["min_sf_yield"], 3),
                "min_sf_buckle": round(res["min_sf_buckle"], 3),
                "max_disp_mm": round(res["max_disp_mm"], 3),
            }

        elif spec.family == "sheet_nesting":
            parts = build_part_kit(inp["kit_variant"])
            res = verify_nesting_layout(parts, p["placements"], inp["sheet_width_mm"], inp["min_clearance_mm"])
            violations.extend(res["violations"])
            if res["utilization_pct"] < con["min_utilization_pct"]:
                violations.append(f"utilization {res['utilization_pct']:.2f}% < {con['min_utilization_pct']}%")
            feasible = res["feasible"]
            passed = len(violations) == 0
            if passed:
                bonus = 30.0 * min(1.0, (res["utilization_pct"] - con["min_utilization_pct"]) / 18.0)
                score = round(70.0 + bonus, 2)
            elif feasible:
                # Geometrically valid but below utilization bar
                score = round(50.0 * (res["utilization_pct"] / max(1e-6, con["min_utilization_pct"])), 2)
            else:
                score = 0.0
            metrics = {
                "utilization_pct": res["utilization_pct"],
                "used_length_mm": res["used_length_mm"],
                "max_overlap_mm2": res["max_overlap_mm2"],
                "min_clearance_mm": res["min_clearance_observed_mm"],
            }
        else:
            raise ValueError(f"Unsupported task family: {spec.family}")

    except Exception as exc:
        feasible = False
        passed = False
        score = 0.0
        violations.append(f"evaluation_error: {exc}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return VerificationReport(
        task_id=spec.task_id,
        tier=spec.tier.value,
        family=spec.family,
        solver_name=proposal.solver_name,
        passed=passed,
        feasible=feasible,
        score=score,
        metrics=metrics,
        violations=violations,
        mesh_convergence_pct=mesh_conv,
        elapsed_ms=elapsed_ms,
        notes=notes,
    )


def evaluate_solver_on_suite(
    solver_name: str,
    solver_fn: Callable[[TaskSpec], DesignProposal],
    tier: TaskTier | None = None,
) -> SuiteSummary:
    """Run a candidate solver over all tasks in the catalog (or a specific tier)."""
    tasks = list_tasks(tier=tier)
    reports: list[VerificationReport] = []
    for spec in tasks:
        prop = solver_fn(spec)
        prop.solver_name = solver_name
        reports.append(evaluate_proposal(prop))

    passed = sum(1 for r in reports if r.passed)
    total = len(reports)
    by_tier: dict[str, dict[str, float]] = {}
    for t in TaskTier:
        sub = [r for r in reports if r.tier == t.value]
        if not sub:
            continue
        p_cnt = sum(1 for r in sub if r.passed)
        by_tier[t.value] = {
            "passed": p_cnt,
            "total": len(sub),
            "pass_rate_pct": round(100.0 * p_cnt / len(sub), 2),
            "mean_score": round(sum(r.score for r in sub) / len(sub), 2),
        }

    return SuiteSummary(
        solver_name=solver_name,
        total_tasks=total,
        passed_tasks=passed,
        pass_rate_pct=round(100.0 * passed / max(1, total), 2),
        mean_score=round(sum(r.score for r in reports) / max(1, total), 2),
        by_tier=by_tier,
        reports=reports,
    )


def format_markdown_summary(summaries: list[SuiteSummary]) -> str:
    """Render clean Markdown comparison table across evaluated solvers."""
    lines = [
        "# MechGym Benchmark Evaluation Results",
        "",
        "| Solver | Overall Pass | Mean Score | Tier 1 (Anchors) | Tier 2 (DFM/Param) | Tier 3 (Frontier Coupled) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        t1 = s.by_tier.get(TaskTier.TIER1_ANCHOR.value, {"passed": 0, "total": 0})
        t2 = s.by_tier.get(TaskTier.TIER2_DFM_PARAMETRIC.value, {"passed": 0, "total": 0})
        t3 = s.by_tier.get(TaskTier.TIER3_FRONTIER_COUPLED.value, {"passed": 0, "total": 0})
        lines.append(
            f"| `{s.solver_name}` | **{s.passed_tasks}/{s.total_tasks} ({s.pass_rate_pct:.1f}%)** | {s.mean_score:.1f} "
            f"| {int(t1['passed'])}/{int(t1['total'])} | {int(t2['passed'])}/{int(t2['total'])} | {int(t3['passed'])}/{int(t3['total'])} |"
        )
    lines.append("")
    lines.append("## Per-Task Breakdown")
    lines.append("")
    header = "| Task ID | Tier | " + " | ".join(f"`{s.solver_name}`" for s in summaries) + " |"
    sep = "| :--- | :--- | " + " | ".join(":---:" for _ in summaries) + " |"
    lines.extend([header, sep])
    if summaries:
        for idx, rep0 in enumerate(summaries[0].reports):
            cells = []
            for s in summaries:
                r = s.reports[idx]
                icon = "PASS" if r.passed else "FAIL"
                cells.append(f"{icon} ({r.score:.1f})")
            lines.append(f"| `{rep0.task_id}` | `{rep0.tier.split('_')[0]}` | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
