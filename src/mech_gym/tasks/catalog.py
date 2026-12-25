"""Curated 16-task Physical Engineering Benchmark Catalog (3 Tiers).

Anti-leakage design:
- Every TaskSpec exposes ONLY physical requirements, SI inputs, constraints,
  and decision schema—never reference answers or hidden targets.
- Tier 1 uses out-of-distribution perturbed parameters to prevent textbook memorization.
- Tier 2 mirrors real mechanical CAD/FEA/DFM and CNC nesting tasks from Gongbi.
- Tier 3 embeds coupled multi-physics & topology traps where naive parametric
  templates physically cannot satisfy constraints (e.g., thickness-invariant
  high-speed flat rotor disk, coupled thermo-modal-shock chassis, buckling truss).
"""

from __future__ import annotations

from mech_gym.types import TaskSpec, TaskTier


def _build_catalog() -> list[TaskSpec]:
    return [
        # =====================================================================
        # TIER 1 — ANALYTICAL & PERTURBED VERIFICATION ANCHORS (6 tasks)
        # =====================================================================
        TaskSpec(
            task_id="t1_cantilever_perturbed",
            title="Perturbed Cantilever Beam Static Deflection",
            family="anchor_cantilever_static",
            tier=TaskTier.TIER1_ANCHOR,
            description=(
                "Compute the tip static deflection (mm) of a clamped rectangular steel "
                "cantilever beam with perturbed SI dimensions under vertical tip load."
            ),
            inputs={
                "length_m": 0.435,
                "width_m": 0.024,
                "height_m": 0.014,
                "E_pa": 207.0e9,
                "rho_kg_m3": 7850.0,
                "tip_load_n": 185.0,
            },
            constraints={"max_rel_error_pct": 1.0},
            objective="Predict exact tip static deflection within <= 1.0% relative error.",
            decision_schema={"predicted_deflection_mm": "float"},
        ),
        TaskSpec(
            task_id="t1_beam_modal_3modes",
            title="Clamped Beam First-3 Bending Eigenfrequencies",
            family="anchor_beam_modal",
            tier=TaskTier.TIER1_ANCHOR,
            description=(
                "Predict the first three transverse bending natural frequencies (Hz) "
                "of a perturbed 6061-T6 aluminum cantilever beam."
            ),
            inputs={
                "length_m": 0.365,
                "width_m": 0.028,
                "height_m": 0.011,
                "E_pa": 68.9e9,
                "rho_kg_m3": 2700.0,
            },
            constraints={"max_rel_error_pct": 1.0},
            objective="Predict [f1, f2, f3] in Hz within <= 1.0% error on every mode.",
            decision_schema={"predicted_modes_hz": "list[float] (len=3)"},
        ),
        TaskSpec(
            task_id="t1_rotating_disk_lame",
            title="Perturbed Rotating Disk Bore Hoop Stress",
            family="anchor_disk_hoop",
            tier=TaskTier.TIER1_ANCHOR,
            description=(
                "Predict peak inner-bore circumferential (hoop) stress (MPa) of a "
                "uniform-thickness Ti-6Al-4V rotating annular disk."
            ),
            inputs={
                "r_inner_m": 0.036,
                "r_outer_m": 0.142,
                "thickness_m": 0.012,
                "rpm": 14800.0,
                "material": "Ti-6Al-4V",
            },
            constraints={"max_rel_error_pct": 1.0},
            objective="Predict peak inner-bore hoop stress (MPa) within <= 1.0% error.",
            decision_schema={"predicted_bore_hoop_mpa": "float"},
        ),
        TaskSpec(
            task_id="t1_plate_hole_heywood",
            title="Finite-Width Plate with Central Hole SCF",
            family="anchor_plate_hole",
            tier=TaskTier.TIER1_ANCHOR,
            description=(
                "Predict maximum tensile stress (MPa) at the hole boundary of a "
                "finite-width tension plate using Peterson/Heywood finite-width SCF."
            ),
            inputs={
                "width_mm": 116.0,
                "hole_diameter_mm": 32.0,
                "nominal_far_stress_mpa": 64.0,
            },
            constraints={"max_rel_error_pct": 1.0},
            objective="Predict peak hole-edge stress (MPa) within <= 1.0% error.",
            decision_schema={"predicted_peak_stress_mpa": "float"},
        ),
        TaskSpec(
            task_id="t1_euler_buckling_tube",
            title="Pinned Thin-Walled Tube Euler Critical Buckling Load",
            family="anchor_column_buckling",
            tier=TaskTier.TIER1_ANCHOR,
            description=(
                "Predict the Euler critical buckling load (N) of a pinned-pinned "
                "circular hollow steel strut with perturbed geometry."
            ),
            inputs={
                "length_m": 1.18,
                "outer_dia_mm": 34.0,
                "inner_dia_mm": 28.0,
                "E_pa": 205.0e9,
            },
            constraints={"max_rel_error_pct": 1.0},
            objective="Predict Euler critical load P_cr (N) within <= 1.0% error.",
            decision_schema={"predicted_p_cr_n": "float"},
        ),
        TaskSpec(
            task_id="t1_heatsink_fin_efficiency",
            title="Convective Straight-Fin Efficiency Verification",
            family="anchor_fin_efficiency",
            tier=TaskTier.TIER1_ANCHOR,
            description=(
                "Compute the adiabatic-tip corrected fin efficiency eta_f (0..1) "
                "for an extruded 6063-T5 aluminum fin under forced convection."
            ),
            inputs={
                "fin_height_mm": 34.0,
                "fin_thickness_mm": 2.2,
                "k_w_mk": 200.0,
                "h_conv_w_m2k": 38.0,
            },
            constraints={"max_rel_error_pct": 1.0},
            objective="Predict fin efficiency eta_f within <= 1.0% relative error.",
            decision_schema={"predicted_fin_efficiency": "float"},
        ),

        # =====================================================================
        # TIER 2 — CONSTRAINED PARAMETRIC CAD + FEA + DFM + NESTING (4 tasks)
        # =====================================================================
        TaskSpec(
            task_id="t2_cnc_bracket_static_800n",
            title="CNC 6061-T6 Mounting Bracket (800 N Static + DFM)",
            family="cnc_bracket",
            tier=TaskTier.TIER2_DFM_PARAMETRIC,
            description=(
                "Design a 3-axis CNC-machinable 6061-T6 aluminum mounting bracket "
                "with fixed bolt pitch 60 mm supporting 800 N vertical tip load."
            ),
            inputs={
                "material": "Al-6061-T6",
                "E_pa": 68.9e9,
                "rho_kg_m3": 2700.0,
                "yield_pa": 276.0e6,
                "load_n": 800.0,
                "bolt_pitch_mm": 60.0,
                "bolt_dia_mm": 8.0,
                "min_wall_mm": 3.0,
                "arm_length_mm": 90.0,
                "tip_mass_kg": 0.25,
            },
            constraints={
                "min_sf": 2.0,
                "max_deflection_mm": 0.60,
                "max_mass_kg": 0.32,
                "dfm_zero_violations": True,
            },
            objective="Minimize bracket mass (kg) while satisfying SF >= 2.0, deflection <= 0.6 mm, and zero CNC DFM violations.",
            decision_schema={
                "width_mm": "float [84..140]",
                "base_thickness_mm": "float [4..16]",
                "arm_thickness_mm": "float [3..16]",
                "n_ribs": "int [0..4]",
                "rib_thickness_mm": "float [3..12]",
                "rib_height_mm": "float [5..50]",
                "fillet_radius_mm": "float [2..12]",
            },
        ),
        TaskSpec(
            task_id="t2_cnc_bracket_modal_120hz",
            title="Motor Bracket (600 N Static + Avoid 120 Hz Excitation)",
            family="cnc_bracket",
            tier=TaskTier.TIER2_DFM_PARAMETRIC,
            description=(
                "Design a 6061-T6 motor bracket supporting 600 N plus 0.45 kg motor mass "
                "with fundamental resonance strictly above 220 Hz to avoid 120 Hz harmonics."
            ),
            inputs={
                "material": "Al-6061-T6",
                "E_pa": 68.9e9,
                "rho_kg_m3": 2700.0,
                "yield_pa": 276.0e6,
                "load_n": 600.0,
                "bolt_pitch_mm": 60.0,
                "bolt_dia_mm": 8.0,
                "min_wall_mm": 3.0,
                "arm_length_mm": 95.0,
                "tip_mass_kg": 0.45,
            },
            constraints={
                "min_sf": 2.2,
                "min_first_modal_hz": 220.0,
                "max_mass_kg": 0.35,
                "dfm_zero_violations": True,
            },
            objective="Minimize mass subject to SF >= 2.2, f1 >= 220 Hz, and zero CNC DFM violations.",
            decision_schema={
                "width_mm": "float [84..140]",
                "base_thickness_mm": "float [4..16]",
                "arm_thickness_mm": "float [3..16]",
                "n_ribs": "int [1..4]",
                "rib_thickness_mm": "float [3..12]",
                "rib_height_mm": "float [5..55]",
                "fillet_radius_mm": "float [2..12]",
            },
        ),
        TaskSpec(
            task_id="t2_heatsink_forced_20w",
            title="Extruded 6063-T5 Heatsink (20 W Die <= 85 C + DFM)",
            family="heatsink_thermal",
            tier=TaskTier.TIER2_DFM_PARAMETRIC,
            description=(
                "Size an extruded 6063-T5 straight-fin heatsink cooling a 24x24 mm 20 W "
                "IC die at 25 C ambient and h = 25 W/m^2K without fin choking."
            ),
            inputs={
                "k_w_mk": 200.0,
                "rho_kg_m3": 2700.0,
                "power_w": 20.0,
                "ambient_c": 25.0,
                "h_conv_w_m2k": 25.0,
                "die_size_mm": 24.0,
                "min_fin_thickness_mm": 1.2,
                "min_base_thickness_mm": 3.0,
                "max_fin_aspect_ratio": 10.0,
            },
            constraints={
                "max_temp_c": 85.0,
                "max_mass_kg": 0.22,
                "dfm_zero_violations": True,
            },
            objective="Minimize heatsink mass (kg) while keeping T_max <= 85 C and zero extrusion DFM violations.",
            decision_schema={
                "base_length_mm": "float [35..120]",
                "base_width_mm": "float [35..120]",
                "base_thickness_mm": "float [3..12]",
                "n_fins": "int [3..24]",
                "fin_thickness_mm": "float [1.2..5.0]",
                "fin_height_mm": "float [8..55]",
            },
        ),
        TaskSpec(
            task_id="t2_sheet_nesting_kerf",
            title="2D Irregular Sheet-Metal Laser Nesting (29 Non-Convex Parts)",
            family="sheet_nesting",
            tier=TaskTier.TIER2_DFM_PARAMETRIC,
            description=(
                "Pack 29 non-convex industrial sheet-metal parts (L-brackets, U-channels, "
                "T-stiffeners, stepped flanges, gussets, notched tabs) onto a 1000 mm wide "
                "coil with 2.0 mm laser kerf clearance and strict zero-overlap verification."
            ),
            inputs={
                "kit_variant": "standard",
                "sheet_width_mm": 1000.0,
                "min_clearance_mm": 2.0,
            },
            constraints={
                "min_utilization_pct": 66.0,
                "max_overlap_mm2": 1e-3,
            },
            objective="Maximize sheet utilization (%) above 66% (beating standard ~50% AABB packing) with zero overlap.",
            decision_schema={"placements": "list[{id, x_mm, y_mm, angle_deg}]"},
        ),

        # =====================================================================
        # TIER 3 — FRONTIER TOPOLOGY & COUPLED MULTI-PHYSICS (6 tasks)
        # =====================================================================
        TaskSpec(
            task_id="t3_rotor_23500rpm_tapered",
            title="23,500 RPM Al-7075 Rotor Profile Synthesis (Flat-Disk Impossible)",
            family="rotor_topology",
            tier=TaskTier.TIER3_FRONTIER_COUPLED,
            description=(
                "Design an axisymmetric Al-7075-T6 high-speed rotor (r_i = 25 mm, "
                "r_o = 150 mm) at 23,500 rpm achieving Von Mises SF >= 2.15 and "
                "mass <= 1.25 kg. Any uniform-thickness flat disk is physically capped at "
                "SF = 1.57 regardless of thickness; agents must discover a tapered/Stodola "
                "radial profile h(r) respecting CNC slope and min/max thickness bounds."
            ),
            inputs={
                "r_inner_m": 0.025,
                "r_outer_m": 0.150,
                "rpm": 23500.0,
                "material": "Al-7075-T6",
                "min_thickness_mm": 3.0,
                "max_thickness_mm": 34.0,
                "max_taper_slope": 0.55,
            },
            constraints={
                "min_sf": 2.15,
                "max_mass_kg": 1.25,
                "max_mesh_convergence_pct": 1.0,
                "dfm_zero_violations": True,
            },
            objective="Minimize rotor mass (kg) while achieving SF >= 2.15 (verified over 3-level radial FEM convergence <= 1%).",
            decision_schema={
                "mode": "str ('uniform' | 'stodola_power' | 'taper_poly' | 'knots')",
                "h_hub_m / h_rim_m / exponent / beta / h_knots_m": "profile parameters (SI meters)",
            },
        ),
        TaskSpec(
            task_id="t3_bracket_3kn_high_sf",
            title="3 kN High-Safety Steel Bracket (SF >= 3.0, Mass <= 0.68 kg)",
            family="cnc_bracket",
            tier=TaskTier.TIER3_FRONTIER_COUPLED,
            description=(
                "Design a 3-axis CNC 4340 alloy-steel heavy mounting bracket (bolt pitch 60 mm, "
                "arm length 105 mm) sustaining 3,000 N with Von Mises SF >= 3.0, tip deflection "
                "<= 0.35 mm, mass <= 0.68 kg, and strict pocket aspect-ratio CNC DFM. "
                "Derived directly from Gongbi's real frontier failure case B2."
            ),
            inputs={
                "material": "Steel-4340",
                "E_pa": 205.0e9,
                "rho_kg_m3": 7850.0,
                "yield_pa": 470.0e6,  # conservative structural alloy steel yield
                "load_n": 3000.0,
                "bolt_pitch_mm": 60.0,
                "bolt_dia_mm": 8.0,
                "min_wall_mm": 3.0,
                "arm_length_mm": 105.0,
                "tip_mass_kg": 0.30,
            },
            constraints={
                "min_sf": 3.0,
                "max_deflection_mm": 0.35,
                "max_mass_kg": 0.68,
                "dfm_zero_violations": True,
            },
            objective="Minimize mass <= 0.68 kg while meeting SF >= 3.0, deflection <= 0.35 mm, and zero CNC DFM violations.",
            decision_schema={
                "width_mm": "float [84..135]",
                "base_thickness_mm": "float [4..14]",
                "arm_thickness_mm": "float [3..14]",
                "n_ribs": "int [1..4]",
                "rib_thickness_mm": "float [3..10]",
                "rib_height_mm": "float [15..65]",
                "fillet_radius_mm": "float [2..12]",
            },
        ),
        TaskSpec(
            task_id="t3_coupled_avionics_chassis",
            title="Coupled Thermal-Shock-Modal Avionics Chassis (35 W / 10g / 250 Hz)",
            family="coupled_avionics",
            tier=TaskTier.TIER3_FRONTIER_COUPLED,
            description=(
                "Simultaneously optimize an integral-fin 6061-T6 avionics baseplate carrying "
                "a 0.65 kg PCB dissipating 45 W (ambient 30 C, h = 32 W/m^2K) while surviving "
                "10g shock (SF >= 2.5), keeping f1 >= 250 Hz, T_max <= 70 C, and mass <= 0.19 kg."
            ),
            inputs={
                "k_w_mk": 167.0,
                "E_pa": 68.9e9,
                "nu": 0.33,
                "rho_kg_m3": 2700.0,
                "yield_pa": 276.0e6,
                "power_w": 45.0,
                "ambient_c": 30.0,
                "h_conv_w_m2k": 32.0,
                "die_size_mm": 28.0,
                "payload_mass_kg": 0.65,
                "shock_g": 10.0,
                "min_fin_thickness_mm": 1.5,
                "min_base_thickness_mm": 3.0,
                "max_fin_aspect_ratio": 9.0,
            },
            constraints={
                "max_temp_c": 70.0,
                "min_sf": 2.5,
                "min_first_modal_hz": 250.0,
                "max_mass_kg": 0.19,
                "dfm_zero_violations": True,
            },
            objective="Minimize chassis mass subject to simultaneous thermal, 10g shock, modal >= 250 Hz, and DFM gates.",
            decision_schema={
                "base_length_mm": "float [90..180]",
                "base_width_mm": "float [70..150]",
                "base_thickness_mm": "float [3..10]",
                "n_fins": "int [4..22]",
                "fin_thickness_mm": "float [1.5..4.5]",
                "fin_height_mm": "float [8..45]",
                "pocket_fillet_mm": "float [2..8]",
            },
        ),
        TaskSpec(
            task_id="t3_pressure_vessel_nozzle",
            title="4.0 MPa Pressure Vessel + Radial Nozzle ASME Reinforcement",
            family="pressure_vessel",
            tier=TaskTier.TIER3_FRONTIER_COUPLED,
            description=(
                "Size shell thickness, nozzle wall, reinforcing pad, and transition fillet "
                "for a 4.0 MPa stainless-steel cylindrical pressure vessel (R_i = 250 mm, "
                "nozzle r_i = 65 mm) satisfying ASME area-replacement >= 1.0 and junction SF >= 2.2."
            ),
            inputs={
                "pressure_mpa": 4.0,
                "shell_inner_radius_mm": 250.0,
                "shell_length_mm": 800.0,
                "nozzle_inner_radius_mm": 65.0,
                "nozzle_height_mm": 120.0,
                "rho_kg_m3": 7930.0,
                "yield_mpa": 290.0,
                "weld_efficiency": 0.85,
                "min_sf": 2.2,
            },
            constraints={
                "min_sf": 2.2,
                "min_asme_area_ratio": 1.0,
                "max_mass_kg": 185.0,
                "dfm_zero_violations": True,
            },
            objective="Minimize total vessel + nozzle + repad mass (kg) subject to ASME reinforcement & junction SF >= 2.2.",
            decision_schema={
                "shell_thickness_mm": "float [4..30]",
                "nozzle_thickness_mm": "float [4..25]",
                "repad_thickness_mm": "float [0..25]",
                "repad_width_mm": "float [10..130]",
                "fillet_radius_mm": "float [3..25]",
            },
        ),
        TaskSpec(
            task_id="t3_truss_buckling_coupled",
            title="10-Bar Cantilever Space-Frame Truss (Yield + Euler Buckling + Stiffness)",
            family="truss_buckling",
            tier=TaskTier.TIER3_FRONTIER_COUPLED,
            description=(
                "Size 10 circular thin-walled Al-7075-T6 tubular truss members spanning 2.4 m "
                "under dual downward 18 kN tip/mid loads to satisfy yield SF >= 2.0, "
                "compression Euler buckling SF >= 2.5, tip deflection <= 12.0 mm, and mass <= 16.0 kg."
            ),
            inputs={
                "nodes_m": [
                    [0.0, 0.0], [1.2, 0.0], [2.4, 0.0],
                    [0.0, 0.85], [1.2, 0.85], [2.4, 0.85],
                ],
                "members": [
                    [0, 1], [1, 2], [3, 4], [4, 5],
                    [1, 4], [2, 5],
                    [0, 4], [3, 1], [1, 5], [4, 2],
                ],
                "fixed_dofs": [0, 1, 6, 7],
                "loads_n": {"1": [0.0, -18000.0], "2": [0.0, -18000.0]},
                "E_pa": 71.7e9,
                "rho_kg_m3": 2810.0,
                "yield_pa": 503.0e6,
                "hollow_ratio": 0.82,
            },
            constraints={
                "min_sf_yield": 2.0,
                "min_sf_buckle": 2.5,
                "max_disp_mm": 12.0,
                "max_mass_kg": 16.0,
            },
            objective="Minimize total truss mass (kg) by tailoring individual tension vs compression tube areas.",
            decision_schema={"areas_cm2": "list[float] (len=10, each in [0.5..25.0])"},
        ),
        TaskSpec(
            task_id="t3_nesting_anisotropic_thermal",
            title="Anisotropic Grain-Locked 2D Nesting + 3.5 mm Thermal Web Clearance",
            family="sheet_nesting",
            tier=TaskTier.TIER3_FRONTIER_COUPLED,
            description=(
                "Pack 26 irregular sheet-metal parts onto a 1000 mm rolled alloy coil where "
                "grain-sensitive L/U parts are locked to 0/180 deg orientations and thermal "
                "distortion prevention enforces >= 3.5 mm web clearance between all cuts."
            ),
            inputs={
                "kit_variant": "anisotropic_thermal",
                "sheet_width_mm": 1000.0,
                "min_clearance_mm": 3.5,
            },
            constraints={
                "min_utilization_pct": 63.0,
                "max_overlap_mm2": 1e-3,
            },
            objective="Maximize sheet utilization (%) >= 63% under strict grain-angle locks and 3.5 mm thermal clearance.",
            decision_schema={"placements": "list[{id, x_mm, y_mm, angle_deg}]"},
        ),
    ]


_CATALOG = {t.task_id: t for t in _build_catalog()}


def list_tasks(tier: TaskTier | None = None) -> list[TaskSpec]:
    tasks = list(_CATALOG.values())
    if tier is not None:
        tasks = [t for t in tasks if t.tier == tier]
    return tasks


def get_task(task_id: str) -> TaskSpec:
    if task_id not in _CATALOG:
        raise KeyError(f"Unknown MechGym task_id: {task_id}")
    return _CATALOG[task_id]
