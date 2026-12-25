# MechGym Benchmark Evaluation Results

| Solver | Overall Pass | Mean Score | Tier 1 (Anchors) | Tier 2 (DFM/Param) | Tier 3 (Frontier Coupled) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive_template` | **7/16 (43.8%)** | 51.2 | 4/6 | 3/4 | 0/6 |
| `physics_optimizer` | **16/16 (100.0%)** | 92.2 | 6/6 | 4/4 | 6/6 |

## Per-Task Breakdown

| Task ID | Tier | `naive_template` | `physics_optimizer` |
| :--- | :--- | :---: | :---: |
| `t1_cantilever_perturbed` | `tier1` | PASS (100.0) | PASS (100.0) |
| `t1_beam_modal_3modes` | `tier1` | PASS (100.0) | PASS (100.0) |
| `t1_rotating_disk_lame` | `tier1` | PASS (100.0) | PASS (100.0) |
| `t1_plate_hole_heywood` | `tier1` | FAIL (37.2) | PASS (100.0) |
| `t1_euler_buckling_tube` | `tier1` | PASS (100.0) | PASS (100.0) |
| `t1_heatsink_fin_efficiency` | `tier1` | FAIL (37.2) | PASS (100.0) |
| `t2_cnc_bracket_static_800n` | `tier2` | PASS (87.2) | PASS (100.0) |
| `t2_cnc_bracket_modal_120hz` | `tier2` | PASS (89.8) | PASS (100.0) |
| `t2_heatsink_forced_20w` | `tier2` | PASS (97.4) | PASS (100.0) |
| `t2_sheet_nesting_kerf` | `tier2` | FAIL (35.4) | PASS (76.0) |
| `t3_rotor_23500rpm_tapered` | `tier3` | FAIL (0.0) | PASS (87.9) |
| `t3_bracket_3kn_high_sf` | `tier3` | FAIL (0.0) | PASS (82.3) |
| `t3_coupled_avionics_chassis` | `tier3` | FAIL (0.0) | PASS (87.4) |
| `t3_pressure_vessel_nozzle` | `tier3` | FAIL (0.0) | PASS (89.5) |
| `t3_truss_buckling_coupled` | `tier3` | FAIL (0.0) | PASS (76.3) |
| `t3_nesting_anisotropic_thermal` | `tier3` | FAIL (35.0) | PASS (76.6) |
