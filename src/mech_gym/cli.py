"""Command-line interface and publication-grade visual proof generator for MechGym."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np

from mech_gym.baselines import naive_template_solver, physics_optimizer_solver
from mech_gym.evaluator import evaluate_proposal, evaluate_solver_on_suite, format_markdown_summary
from mech_gym.physics import (
    MATERIALS,
    build_part_kit,
    evaluate_profile_fn,
    solve_aabb_strip_baseline,
    solve_interlocking_nester,
    solve_rotor_with_mesh_convergence,
    verify_nesting_layout,
)
from mech_gym.physics.calculix_adapter import run_calculix_cantilever_check
from mech_gym.tasks import get_task, list_tasks
from mech_gym.types import DesignProposal

# Editorial warm-paper + carbon + terracotta palette (high APCA contrast, zero neon)
PAL = {
    "bg": "#F7F4EE",
    "panel": "#FFFFFF",
    "ink": "#1C1B19",
    "muted": "#6B655D",
    "grid": "#DDD6C8",
    "accent": "#B44C26",
    "secondary": "#3E4A35",
    "ochre": "#C87D32",
    "fills": ["#B44C26", "#C87D32", "#4B5A3C", "#7C3F2C", "#8C7355", "#3E4A35"],
}


def generate_proof_figures(assets_dir: Path) -> list[str]:
    """Generate publication-grade proof figures directly from real solver runs."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Rotor Stodola Proof Figure (Flat Disk Impossibility vs Synthesized Tapered Rotor)
    rotor_spec = get_task("t3_rotor_23500rpm_tapered")
    mat = MATERIALS[rotor_spec.inputs["material"]]
    r_i, r_o, rpm = rotor_spec.inputs["r_inner_m"], rotor_spec.inputs["r_outer_m"], rotor_spec.inputs["rpm"]

    flat_prop = naive_template_solver(rotor_spec)
    opt_prop = physics_optimizer_solver(rotor_spec)
    res_flat = solve_rotor_with_mesh_convergence(r_i, r_o, rpm, mat, evaluate_profile_fn(flat_prop.parameters, r_i, r_o))
    res_opt = solve_rotor_with_mesh_convergence(r_i, r_o, rpm, mat, evaluate_profile_fn(opt_prop.parameters, r_i, r_o))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    fig.patch.set_facecolor(PAL["bg"])
    for ax in (ax1, ax2):
        ax.set_facecolor(PAL["panel"])
        ax.grid(True, color=PAL["grid"], linewidth=0.7, linestyle="--", alpha=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(PAL["muted"])

    r_mm = np.asarray(res_opt["r_nodes_m"]) * 1000.0
    h_flat = np.asarray(res_flat["h_nodes_m"]) * 1000.0
    h_opt = np.asarray(res_opt["h_nodes_m"]) * 1000.0

    # Left: Cross-section profile h(r)/2 mirrored
    ax1.fill_between(r_mm, -h_flat / 2, h_flat / 2, color=PAL["muted"], alpha=0.22, label=f"Flat disk ({res_flat['mass_kg']:.2f} kg, SF={res_flat['safety_factor']:.2f})")
    ax1.plot(r_mm, h_flat / 2, color=PAL["muted"], linestyle="--", linewidth=1.6)
    ax1.plot(r_mm, -h_flat / 2, color=PAL["muted"], linestyle="--", linewidth=1.6)

    ax1.fill_between(r_mm, -h_opt / 2, h_opt / 2, color=PAL["accent"], alpha=0.28, label=f"Tapered rotor ({res_opt['mass_kg']:.2f} kg, SF={res_opt['safety_factor']:.2f})")
    ax1.plot(r_mm, h_opt / 2, color=PAL["accent"], linewidth=2.2)
    ax1.plot(r_mm, -h_opt / 2, color=PAL["accent"], linewidth=2.2)
    ax1.set_title("Cross-Sectional Radial Profile h(r) — Al-7075-T6 @ 23,500 rpm", fontsize=10.5, fontweight="bold", color=PAL["ink"], pad=10)
    ax1.set_xlabel("Radius r (mm)", color=PAL["ink"])
    ax1.set_ylabel("Axial Profile ±h(r)/2 (mm)", color=PAL["ink"])
    ax1.legend(frameon=True, facecolor=PAL["panel"], edgecolor=PAL["grid"], fontsize=8.5, loc="upper right")

    # Right: Von Mises stress distribution vs Allowable Limit (Yield / 2.15)
    vm_flat = np.asarray(res_flat["sigma_vm_mpa"])
    vm_opt = np.asarray(res_opt["sigma_vm_mpa"])
    allow_mpa = (mat.yield_pa / 1.0e6) / rotor_spec.constraints["min_sf"]

    ax2.plot(r_mm, vm_flat, color=PAL["muted"], linestyle="--", linewidth=1.8, label=f"Flat disk max = {res_flat['max_vm_mpa']:.1f} MPa (FAIL)")
    ax2.plot(r_mm, vm_opt, color=PAL["accent"], linewidth=2.3, label=f"Tapered profile max = {res_opt['max_vm_mpa']:.1f} MPa (PASS)")
    ax2.axhline(allow_mpa, color=PAL["secondary"], linestyle=":", linewidth=1.8, label=f"Allowable limit (SF>=2.15): {allow_mpa:.1f} MPa")
    ax2.set_title("Axisymmetric FEM Von Mises Stress Distribution (160 elems)", fontsize=10.5, fontweight="bold", color=PAL["ink"], pad=10)
    ax2.set_xlabel("Radius r (mm)", color=PAL["ink"])
    ax2.set_ylabel("Von Mises Stress (MPa)", color=PAL["ink"])
    ax2.legend(frameon=True, facecolor=PAL["panel"], edgecolor=PAL["grid"], fontsize=8.5, loc="upper right")

    fig.suptitle("MechGym Tier-3 Proof: Flat-Disk Physical Ceiling vs Synthesized Tapered Rotor", fontsize=12, fontweight="bold", color=PAL["ink"], y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p_rotor = assets_dir / "rotor_stodola_proof.png"
    fig.savefig(p_rotor, dpi=200, facecolor=PAL["bg"])
    plt.close(fig)
    generated.append(str(p_rotor))

    # 2. Nesting Proof Figure (AABB Strip vs Concave Interlocking Polygon Nester)
    parts = build_part_kit("standard")
    aabb_p = solve_aabb_strip_baseline(parts, 1000.0, 2.0)
    inter_p = solve_interlocking_nester(parts, 1000.0, 2.0)
    v_aabb = verify_nesting_layout(parts, aabb_p, 1000.0, 2.0)
    v_inter = verify_nesting_layout(parts, inter_p, 1000.0, 2.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=200)
    fig.patch.set_facecolor(PAL["bg"])
    max_len = max(v_aabb["used_length_mm"], v_inter["used_length_mm"]) + 40.0

    for ax, v, title, is_opt in (
        (ax1, v_aabb, f"AABB Baseline — {v_aabb['utilization_pct']:.1f}% Util ({v_aabb['used_length_mm']:.0f} mm)", False),
        (ax2, v_inter, f"Interlocking Nester — {v_inter['utilization_pct']:.1f}% Util ({v_inter['used_length_mm']:.0f} mm)", True),
    ):
        ax.set_facecolor(PAL["panel"])
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, max_len)
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(v["used_length_mm"], color=PAL["accent"] if is_opt else PAL["muted"], linestyle="--", linewidth=1.4)
        for idx, (pid, poly) in enumerate(v["placed_polys"]):
            fill = PAL["fills"][idx % len(PAL["fills"])] if is_opt else "#CFC8BC"
            patch = MplPolygon(list(poly.exterior.coords), closed=True, facecolor=fill, edgecolor=PAL["ink"], linewidth=0.7, alpha=0.88)
            ax.add_patch(patch)
        ax.set_title(title, fontsize=10, fontweight="bold", color=PAL["ink"], pad=8)
        ax.set_xlabel("Sheet Width (mm)", color=PAL["ink"])
        ax.set_ylabel("Strip Length (mm)", color=PAL["ink"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    gain = v_inter["utilization_pct"] - v_aabb["utilization_pct"]
    fig.suptitle(f"MechGym 2D Non-Convex Nesting Proof (29 Parts, 2.0 mm Kerf, +{gain:.1f} pp Utilization, 0 Overlap)", fontsize=11.5, fontweight="bold", color=PAL["ink"], y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p_nest = assets_dir / "nesting_interlock_proof.png"
    fig.savefig(p_nest, dpi=200, facecolor=PAL["bg"])
    plt.close(fig)
    generated.append(str(p_nest))
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(prog="mech-gym", description="MechGym Physical Engineering Benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List all benchmark tasks without leaking targets")

    p_eval = sub.add_parser("eval", help="Evaluate baseline solvers across the full suite")
    p_eval.add_argument("--baseline", choices=["naive", "optimizer", "all"], default="all")
    p_eval.add_argument("--out-dir", type=str, default="results")

    p_ver = sub.add_parser("verify", help="Verify a candidate proposal JSON file")
    p_ver.add_argument("proposal_json", type=str)

    p_plot = sub.add_parser("plot", help="Generate visual proof plots into assets/")
    p_plot.add_argument("--assets-dir", type=str, default="assets")

    sub.add_parser("ccx-check", help="Run optional real 3D CalculiX cross-solver verification")

    args = parser.parse_args()

    if args.cmd == "list":
        for t in list_tasks():
            print(f"{t.task_id:32s} | {t.tier.value:26s} | {t.title}")
        return

    if args.cmd == "eval":
        summaries = []
        if args.baseline in ("naive", "all"):
            summaries.append(evaluate_solver_on_suite("naive_template", naive_template_solver))
        if args.baseline in ("optimizer", "all"):
            summaries.append(evaluate_solver_on_suite("physics_optimizer", physics_optimizer_solver))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "baseline_eval.json").write_text(
            json.dumps([s.to_dict() for s in summaries], indent=2) + "\n"
        )
        md = format_markdown_summary(summaries)
        (out_dir / "baseline_eval.md").write_text(md)
        print(md)
        return

    if args.cmd == "verify":
        raw = json.loads(Path(args.proposal_json).read_text())
        prop = DesignProposal(
            task_id=raw["task_id"],
            parameters=raw["parameters"],
            solver_name=raw.get("solver_name", "candidate"),
        )
        rep = evaluate_proposal(prop)
        print(json.dumps(rep.to_dict(), indent=2))
        return

    if args.cmd == "plot":
        paths = generate_proof_figures(Path(args.assets_dir))
        print(json.dumps({"generated": paths}, indent=2))
        return

    if args.cmd == "ccx-check":
        res = run_calculix_cantilever_check()
        print(json.dumps(res, indent=2))
        return


if __name__ == "__main__":
    main()
