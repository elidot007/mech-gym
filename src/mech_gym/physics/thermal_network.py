"""Steady-State Thermal Heatsink & Coupled Thermo-Modal Chassis Solver.

Computes exact 1D/2D thermal resistance network with:
- Base conduction + Lee/Song/Au constriction spreading resistance from chip die to baseplate
- Analytical adiabatic-tip fin efficiency eta_f = tanh(m * L_c) / (m * L_c), m = sqrt(2*h / (k*t_fin))
- Convective channel-spacing penalty when inter-fin gap falls below boundary-layer threshold
- Extrusion / CNC DFM aspect-ratio and minimum wall thickness checks.
"""

from __future__ import annotations

import math
from typing import Any


def evaluate_heatsink_thermal(params: dict[str, float], spec: dict[str, Any]) -> dict[str, Any]:
    """Evaluate extruded/CNC straight-fin heatsink under steady-state thermal load."""
    L = float(params["base_length_mm"]) / 1000.0
    W = float(params["base_width_mm"]) / 1000.0
    t_base = float(params["base_thickness_mm"]) / 1000.0
    n_fins = int(round(float(params["n_fins"])))
    t_fin = float(params["fin_thickness_mm"]) / 1000.0
    h_fin = float(params["fin_height_mm"]) / 1000.0

    k_mat = float(spec["k_w_mk"])
    rho = float(spec["rho_kg_m3"])
    q_w = float(spec["power_w"])
    t_amb = float(spec["ambient_c"])
    h_conv = float(spec["h_conv_w_m2k"])
    die_w = float(spec["die_size_mm"]) / 1000.0

    dfm_violations: list[str] = []
    if n_fins < 2:
        dfm_violations.append("n_fins < 2")
    if t_fin * 1000.0 < float(spec.get("min_fin_thickness_mm", 1.2)):
        dfm_violations.append(f"fin_thickness {t_fin*1000:.2f} mm < min allowed")
    if t_base * 1000.0 < float(spec.get("min_base_thickness_mm", 3.0)):
        dfm_violations.append(f"base_thickness {t_base*1000:.2f} mm < min allowed")
    if L < die_w + 0.008 or W < die_w + 0.008:
        dfm_violations.append("base footprint smaller than die + 8 mm mounting margin")

    gap = (W - n_fins * t_fin) / max(1, n_fins - 1) if n_fins >= 2 else W
    if gap <= 0.0018:
        dfm_violations.append(f"inter-fin gap {gap*1000:.2f} mm <= 1.8 mm (unmanufacturable / choked airflow)")
    elif h_fin / gap > float(spec.get("max_fin_aspect_ratio", 10.0)):
        dfm_violations.append(f"fin gap aspect ratio {h_fin/gap:.2f} exceeds DFM limit")

    # Airflow choking penalty when channel spacing < 4 mm under low-velocity / natural convection
    h_eff = h_conv
    if gap < 0.0045:
        h_eff = h_conv * max(0.25, (gap / 0.0045) ** 0.75)

    # Analytical fin efficiency (corrected tip length L_c = h_fin + t_fin / 2)
    L_c = h_fin + 0.5 * t_fin
    m = math.sqrt(2.0 * h_eff / max(1e-9, k_mat * t_fin))
    mLc = m * L_c
    eta_fin = math.tanh(mLc) / max(1e-9, mLc)

    area_fin_single = 2.0 * L * L_c
    area_fins_total = n_fins * area_fin_single
    area_exposed_base = max(0.0, L * (W - n_fins * t_fin))
    area_eff = area_exposed_base + eta_fin * area_fins_total

    r_conv = 1.0 / max(1e-9, h_eff * area_eff)
    r_1d_base = t_base / max(1e-9, k_mat * L * W)

    # Lee-Song-Au circular-equivalent constriction spreading resistance
    a_eq = math.sqrt((die_w**2) / math.pi)
    b_eq = math.sqrt((L * W) / math.pi)
    eps = min(0.99, a_eq / max(1e-9, b_eq))
    tau = t_base / max(1e-9, b_eq)
    bi = h_eff * b_eq / max(1e-9, k_mat)
    lam = math.pi + 1.0 / max(1e-6, math.sqrt(math.pi) * eps)
    phi = (math.tanh(lam * tau) + lam / max(1e-9, bi)) / (1.0 + (lam / max(1e-9, bi)) * math.tanh(lam * tau))
    psi_max = ((1.0 - eps) ** 1.5) * phi / math.sqrt(math.pi)
    r_spread = psi_max / max(1e-9, k_mat * math.sqrt(die_w**2))

    r_total = r_conv + r_1d_base + r_spread
    t_max_c = t_amb + q_w * r_total
    mass_kg = rho * (L * W * t_base + n_fins * L * h_fin * t_fin)

    return {
        "max_temp_c": t_max_c,
        "r_total_k_w": r_total,
        "fin_efficiency": eta_fin,
        "inter_fin_gap_mm": gap * 1000.0,
        "mass_kg": mass_kg,
        "dfm_violations": dfm_violations,
    }


def evaluate_coupled_avionics_chassis(params: dict[str, float], spec: dict[str, Any]) -> dict[str, Any]:
    """Coupled Thermal + Quasi-Static 10g Shock + First Modal Frequency + CNC DFM enclosure plate."""
    # Combine thermal heatsink evaluation on chassis base + finned underside with structural plate mechanics
    therm = evaluate_heatsink_thermal(params, spec)
    L = float(params["base_length_mm"]) / 1000.0
    W = float(params["base_width_mm"]) / 1000.0
    t_base = float(params["base_thickness_mm"]) / 1000.0
    n_fins = int(round(float(params["n_fins"])))
    t_fin = float(params["fin_thickness_mm"]) / 1000.0
    h_fin = float(params["fin_height_mm"]) / 1000.0

    E_pa = float(spec["E_pa"])
    nu = float(spec["nu"])
    yield_pa = float(spec["yield_pa"])
    pcb_mass_kg = float(spec["payload_mass_kg"])
    shock_g = float(spec["shock_g"])

    # Effective composite plate bending inertia per unit width (base + integral cooling ribs along L)
    a_plate = W * t_base
    a_ribs = n_fins * t_fin * h_fin
    y_bar = (a_plate * (t_base / 2.0) + a_ribs * (t_base + h_fin / 2.0)) / max(1e-12, a_plate + a_ribs)
    I_eff = (
        W * (t_base**3) / 12.0 + a_plate * (y_bar - t_base / 2.0) ** 2
        + n_fins * t_fin * (h_fin**3) / 12.0 + a_ribs * (t_base + h_fin / 2.0 - y_bar) ** 2
    )
    D_eff = E_pa * I_eff / (W * (1.0 - nu**2))

    # Simply supported / semi-clamped rectangular chassis spanning L under uniform 10g inertia load
    total_mass = therm["mass_kg"] + pcb_mass_kg
    load_total_n = total_mass * shock_g * 9.80665
    M_max = load_total_n * L / 8.0  # conservative simply-supported mid-span moment
    c_max = max(y_bar, (t_base + h_fin) - y_bar)
    # Corner mounting-pocket stress concentration factor
    r_pocket = float(params.get("pocket_fillet_mm", 2.0))
    dfm_violations = list(therm["dfm_violations"])
    if r_pocket < 2.0:
        dfm_violations.append("pocket_fillet_mm < 2.0 mm (CNC minimum)")
    kt = 1.0 + 0.5 / math.sqrt(max(0.1, r_pocket / max(1.0, t_base * 1000.0)))
    sigma_vm_mpa = kt * M_max * c_max / max(1e-12, I_eff) / 1.0e6
    sf = (yield_pa / 1.0e6) / max(1e-9, sigma_vm_mpa)

    # First natural frequency of stiffened rectangular plate spanning (L, W)
    m_area = total_mass / max(1e-9, L * W)
    f1_hz = (math.pi / 2.0) * math.sqrt(D_eff / max(1e-9, m_area)) * (1.0 / (L**2) + 0.35 / (W**2))

    return {
        "max_temp_c": therm["max_temp_c"],
        "mass_kg": therm["mass_kg"],
        "max_vm_mpa": sigma_vm_mpa,
        "safety_factor": sf,
        "first_modal_hz": f1_hz,
        "inter_fin_gap_mm": therm["inter_fin_gap_mm"],
        "dfm_violations": dfm_violations,
    }
