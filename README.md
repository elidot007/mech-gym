# MechGym — Verifiable Physical Engineering Benchmark

**MechGym** is an open, deterministic, anti-leakage benchmark suite for evaluating frontier AI models and autonomous engineering agents on **coupled continuum mechanics, multi-mesh FEA, manufacturability (DFM), and 2D non-convex sheet-metal nesting**.

Built by **[Elidot](https://elidot.com)** — the team behind **[Gongbi](https://gongbi.elidot.com)**, a browser-based mechanical engineering system combining `build123d` parametric CAD, `Gmsh` 3-level mesh convergence, and `CalculiX` / `Code_Aster` dual-solver verification.

> **Why MechGym exists**: Single-pass LLM workflows look strong on textbook prompts, yet fail silently on real physical hardware when constraints couple across physics domains (stress + modal + thermal + buckling + CNC/ASME DFM) or when a naive template hits a hard continuum-mechanics ceiling. MechGym provides an open, zero-leakage, solver-grounded grading harness so frontier-model labs and engineering teams can measure real multi-step physical reasoning—not memorized formulas.

---

## Visual Proofs (Generated Directly From Solver Runs)

### 1. Tier-3 Physics Ceiling: Flat-Disk Invariance vs. Synthesized Tapered Rotor
At 23,500 rpm on an Al-7075-T6 annular rotor (`r_i = 25 mm`, `r_o = 150 mm`), Lamé plane-stress equilibrium guarantees that peak bore hoop stress is **strictly independent of uniform thickness** (`320.4 MPa`, `SF = 1.57 < 2.15` for *every* flat disk). Passing `t3_rotor_23500rpm_tapered` requires synthesizing a variable-thickness radial profile `h(r)` (thick hub, tapered rim) verified across a 3-level axisymmetric radial FEM refinement (`mesh convergence = 0.08%`), dropping peak stress to `152.9 MPa` (`SF = 3.29`) while cutting mass from `2.32 kg` to `0.91 kg`.

![MechGym Tier-3 Rotor Profile Synthesis Proof](assets/rotor_stodola_proof.png)

### 2. Exact Non-Convex 2D Sheet-Metal Nesting With Kerf & Anisotropic Grain Locks
Standard bounding-box (AABB) packing yields `46.7%` utilization (`943 mm` strip length) on 29 non-convex industrial parts (L-brackets, U-channels, T-stiffeners, stepped flanges, gussets). Multi-angle concave cavity-interlocking with exact Shapely zero-overlap proof (`max_overlap = 0.000 mm²`, `min_clearance = 2.5 mm >= 2.0 mm`) lifts utilization by **+22.9 percentage points** to `69.6%` (`632 mm`).

![MechGym 2D Non-Convex Nesting Proof](assets/nesting_interlock_proof.png)

---

## Benchmark Suite (16 Deterministic Tasks Across 3 Tiers)

| Tier | Tasks | Focus | Why It Matters |
| :--- | :---: | :--- | :--- |
| **Tier 1 — Perturbed Verification Anchors** | 6 | Cantilever static, 3-mode beam eigenfrequencies, Lamé rotating disk, finite-width plate-with-hole SCF, Euler tube buckling, convective fin efficiency | Out-of-distribution SI perturbations block textbook memorization; exact `< 1.0%` tolerance |
| **Tier 2 — Parametric CAD + FEA + DFM** | 4 | 800 N CNC bracket, 120 Hz motor modal bracket, 20 W extruded heatsink, 29-part 2D laser nesting | Mirrors real Gongbi production workloads (zero DFM violations, zero overlap) |
| **Tier 3 — Frontier Coupled & Topology** | 6 | 23,500 rpm tapered rotor (`flat-disk impossible`), 3 kN high-SF steel bracket, 45 W / 10g / 250 Hz coupled avionics chassis, 4.0 MPa ASME pressure-vessel nozzle reinforcement, 10-bar buckling-dominated truss, grain-locked thermal-clearance nesting | Naive templates score **0/6 (0%)**; requires coupled multi-physics synthesis and non-trivial topology/sizing trade-offs |

---

## Measured Reference Baselines

Reproduced via `mech-gym eval --baseline all` (exact artifact in [`results/baseline_eval.json`](results/baseline_eval.json)):

| Solver | Overall Pass | Mean Score | Tier 1 (Anchors) | Tier 2 (DFM/Param) | Tier 3 (Frontier Coupled) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive_template` (single-pass heuristics + AABB) | **7/16 (43.8%)** | 51.2 | 4/6 | 3/4 | **0/6** |
| `physics_optimizer` (SciPy DE + interlocking nester) | **16/16 (100.0%)** | 92.2 | 6/6 | 4/4 | **6/6** |

Key Tier-3 reference metrics achieved by `physics_optimizer` (proving every task strictly feasible):
- `t3_rotor_23500rpm_tapered`: `mass = 0.915 kg`, `SF = 3.29` (vs flat-disk ceiling `1.57`), 3-mesh radial FEM convergence **`0.0795%`**
- `t3_bracket_3kn_high_sf`: `mass = 0.555 kg`, `SF = 3.57`, `tip_deflection = 0.350 mm`, `0` CNC DFM violations
- `t3_coupled_avionics_chassis`: `mass = 0.140 kg`, `T_max = 69.99 °C <= 70 °C`, `SF = 402`, `f1 = 4274 Hz`, `0` DFM violations
- `t3_pressure_vessel_nozzle`: `mass = 142.9 kg`, `SF = 2.20`, ASME area-replacement ratio `1.597 >= 1.0`
- `t3_truss_buckling_coupled`: `mass = 14.65 kg`, `SF_buckle = 2.58` (vs naive uniform sizing buckling failure `0.785`), `disp = 11.87 mm`
- `t3_nesting_anisotropic_thermal`: `utilization = 66.97%`, `0.0 mm²` overlap, `3.7 mm >= 3.5 mm` thermal web clearance under `0°/180°` grain locks

> **Live Production Context ([Gongbi](https://gongbi.elidot.com))**: On Gongbi's internal 10-part full-3D CAD+FEA agent benchmark (`build123d` + `Gmsh` + `CalculiX`), prior frontier agent runs achieved `7/10` autonomous completion under strict zero-hallucination verification gates—failing specifically on high-load steel brackets (`B2`), thin-wall CNC constraints (`B3`), and high-speed centrifugal rotor topology limits (`D3`), which directly motivated MechGym's Tier-3 suite.

---

## Quickstart (Reproducible in < 60 Seconds)

```bash
git clone https://github.com/elidot007/mech-gym.git
cd mech-gym
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Verify continuum-mechanics anchors, anti-leakage isolation, and task feasibility
pytest -v

# 2. List all 16 blind task specs (zero leaked answers)
mech-gym list

# 3. Run full benchmark evaluation and generate JSON + Markdown scorecards
mech-gym eval --baseline all

# 4. Regenerate visual proof plots into assets/
mech-gym plot

# 5. Optional: run live 3D CalculiX (C3D20) cross-solver verification
MECH_GYM_CCX=/path/to/ccx mech-gym ccx-check
```

### Optional 3D CalculiX Cross-Solver Adapter
When `CalculiX` (`ccx 2.23+`) is provided via `MECH_GYM_CCX` or `PATH`, `mech-gym ccx-check` runs a real 20-node quadratic brick (`C3D20`) 3D finite-element cross-check (`0.74636 mm` 3D elasticity vs `0.76190 mm` 1D Euler-Bernoulli, `2.04%` delta due to 3D Poisson root stiffening). Full 3D STEP/Gmsh/CalculiX/Code_Aster dual-solver verification pipelines are also available for joint research evaluations via **[Gongbi](https://gongbi.elidot.com)**.

---

## Anti-Leakage Design Principles

1. **Zero target leakage**: `TaskSpec.public_prompt_dict()` strips all internal grading constants and reference answers (enforced by `tests/test_evaluator_isolation.py`).
2. **Perturbed SI instances**: Every analytical anchor uses perturbed dimensions/loads rather than standard textbook values.
3. **Hard physical gates**: Any single DFM violation, geometric overlap `>= 1e-3 mm²`, mesh divergence `> 1%`, or buckling/safety-factor shortfall results in an automatic `FAIL` (`score = 0.0`)—no partial credit for unbuildable geometry.

---

## Research Collaboration & Frontier Model Evaluation

We actively maintain MechGym and Gongbi's full 3D `build123d` / `Gmsh` / `CalculiX` / `Code_Aster` verification harness to help frontier AI labs benchmark, red-team, and co-develop long-horizon physical-engineering agents.

- Live platform: [https://gongbi.elidot.com](https://gongbi.elidot.com) · [https://elidot.com](https://elidot.com)
- Contact for private 3D FEA evaluation suites & joint benchmarks: `eli@elidot.com`
- License: [MIT](LICENSE)
