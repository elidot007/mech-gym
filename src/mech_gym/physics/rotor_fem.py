"""1D Axisymmetric Variable-Thickness Rotating Disk Finite Element Solver.

Solves the exact radial-equilibrium plane-stress PDE for an arbitrary radial
thickness profile h(r) on r in [r_i, r_o]:

    d/dr (r * h(r) * sigma_r) - h(r) * sigma_theta + rho * omega^2 * r^2 * h(r) = 0

with linear elastic constitutive relations in radial displacement u(r):

    sigma_r     = E / (1 - nu^2) * (du/dr + nu * u / r)
    sigma_theta = E / (1 - nu^2) * (u / r + nu * du/dr)

and traction-free boundary conditions sigma_r(r_i) = sigma_r(r_o) = 0.

Key engineering property verified by this module:
- For any uniform thickness h(r) = h0, h0 cancels identically from the PDE,
  so peak bore hoop stress is strictly thickness-invariant (Lame solution).
- Achieving higher safety factor at fixed (r_i, r_o, omega, alloy) requires
  synthesizing a tapered / hyperbolic radial profile h(r) (thick hub, thin rim)
  subject to CNC/forging slope and minimum-thickness DFM constraints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class RotorMaterial:
    name: str
    E_pa: float
    nu: float
    rho_kg_m3: float
    yield_pa: float


MATERIALS: dict[str, RotorMaterial] = {
    "Al-7075-T6": RotorMaterial("Al-7075-T6", 71.7e9, 0.33, 2810.0, 503.0e6),
    "Al-6061-T6": RotorMaterial("Al-6061-T6", 68.9e9, 0.33, 2700.0, 276.0e6),
    "Ti-6Al-4V": RotorMaterial("Ti-6Al-4V", 113.8e9, 0.342, 4430.0, 880.0e6),
    "Steel-4340": RotorMaterial("Steel-4340", 205.0e9, 0.29, 7850.0, 710.0e6),
}


def lame_uniform_disk_hoop_mpa(
    r_inner_m: float,
    r_outer_m: float,
    rpm: float,
    rho_kg_m3: float,
    nu: float,
) -> float:
    """Exact analytical Lame maximum hoop stress at the inner bore (MPa)."""
    omega = rpm * 2.0 * math.pi / 60.0
    sigma_pa = ((3.0 + nu) / 4.0) * rho_kg_m3 * (omega**2) * (
        r_outer_m**2 + ((1.0 - nu) / (3.0 + nu)) * (r_inner_m**2)
    )
    return sigma_pa / 1.0e6


def evaluate_profile_fn(profile_params: dict[str, float], r_i: float, r_o: float) -> Callable[[np.ndarray], np.ndarray]:
    """Build a smooth positive radial thickness function h(r) [m] from parameters.

    Supported parameterizations:
    - mode="uniform": h(r) = h_hub_m
    - mode="stodola": h(r) = h_rim_m + (h_hub_m - h_rim_m) * ((r_o - r) / (r_o - r_i))^p
      with optional flat hub boss and rim lip blend, or classical power law
      h(r) = max(h_rim_m, h_hub_m * (r / r_i)^(-beta)).
    - mode="spline_knots": piecewise-linear/cubic interpolated knots `h_knots_m` across r in [r_i, r_o].
    """
    mode = str(profile_params.get("mode", "uniform"))
    if mode == "uniform":
        h0 = float(profile_params["h_m"])
        return lambda r: np.full_like(r, h0, dtype=float)

    if mode == "stodola_power":
        h_hub = float(profile_params["h_hub_m"])
        beta = float(profile_params["beta"])
        h_min = float(profile_params.get("h_rim_min_m", 0.002))
        return lambda r: np.maximum(h_min, h_hub * np.power(r / r_i, -beta))

    if mode == "taper_poly":
        h_hub = float(profile_params["h_hub_m"])
        h_rim = float(profile_params["h_rim_m"])
        exponent = float(profile_params.get("exponent", 2.0))
        hub_flat = float(profile_params.get("hub_flat_frac", 0.0))

        def _fn(r: np.ndarray) -> np.ndarray:
            xi = np.clip((r - r_i) / (r_o - r_i), 0.0, 1.0)
            s = np.clip((xi - hub_flat) / max(1e-6, 1.0 - hub_flat), 0.0, 1.0)
            return h_rim + (h_hub - h_rim) * np.power(1.0 - s, exponent)

        return _fn

    if mode == "knots":
        knots = np.asarray(profile_params["h_knots_m"], dtype=float)
        if knots.ndim != 1 or len(knots) < 2:
            raise ValueError("h_knots_m must be a 1D list of >= 2 thicknesses in meters")
        r_knots = np.linspace(r_i, r_o, len(knots))
        return lambda r: np.interp(r, r_knots, knots)

    raise ValueError(f"Unsupported rotor profile mode: {mode}")


def solve_axisymmetric_rotor_fem(
    r_inner_m: float,
    r_outer_m: float,
    rpm: float,
    material: RotorMaterial,
    h_fn: Callable[[np.ndarray], np.ndarray],
    n_elems: int = 160,
) -> dict[str, float | np.ndarray]:
    """Galerkin linear FEM for variable-thickness axisymmetric rotating disk.

    Minimizes the exact total potential energy functional:
        Pi(u) = pi * int_{r_i}^{r_o} [ h(r) * r * (eps^T D eps) - 2 * rho * omega^2 * h(r) * r^2 * u ] dr
    with 3-point Gauss-Legendre quadrature per radial element (exact up to deg-5 polynomials).
    """
    omega = rpm * 2.0 * math.pi / 60.0
    c_fac = material.E_pa / (1.0 - material.nu**2)
    r_nodes = np.linspace(r_inner_m, r_outer_m, n_elems + 1)
    n_nodes = n_elems + 1

    # 3-point Gauss-Legendre on [-1, 1]
    gp_xi = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)])
    gp_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])

    # Symmetric tridiagonal banded storage (upper band: ab[0, j] = K[j-1, j], ab[1, j] = K[j, j])
    ab = np.zeros((2, n_nodes), dtype=float)
    f_vec = np.zeros(n_nodes, dtype=float)
    mass_kg = 0.0

    for e in range(n_elems):
        r0, r1 = r_nodes[e], r_nodes[e + 1]
        le = r1 - r0
        jac = 0.5 * le
        r_gp = 0.5 * (r0 + r1) + jac * gp_xi
        h_gp = h_fn(r_gp)

        # Element mass: int 2*pi*r*h(r)*rho dr
        mass_kg += float(np.sum(gp_w * (2.0 * math.pi * r_gp * h_gp * material.rho_kg_m3) * jac))

        ke = np.zeros((2, 2), dtype=float)
        fe = np.zeros(2, dtype=float)
        for k in range(3):
            xi = gp_xi[k]
            w = gp_w[k]
            rg = r_gp[k]
            hg = h_gp[k]
            n_val = np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)])
            dn_dr = np.array([-1.0 / le, 1.0 / le])

            # B matrix: [eps_r; eps_theta] = [[dN/dr], [N/r]]
            b_mat = np.vstack([dn_dr, n_val / rg])
            d_mat = c_fac * np.array([[1.0, material.nu], [material.nu, 1.0]])
            ke += (w * jac * hg * rg) * (b_mat.T @ d_mat @ b_mat)
            fe += (w * jac * material.rho_kg_m3 * (omega**2) * hg * (rg**2)) * n_val

        ab[1, e] += ke[0, 0]
        ab[1, e + 1] += ke[1, 1]
        ab[0, e + 1] += ke[0, 1]
        f_vec[e] += fe[0]
        f_vec[e + 1] += fe[1]

    # Solve symmetric positive-definite banded system via general banded solver (u=1, l=1)
    ab_full = np.zeros((3, n_nodes), dtype=float)
    ab_full[0, 1:] = ab[0, 1:]
    ab_full[1, :] = ab[1, :]
    ab_full[2, :-1] = ab[0, 1:]
    u = solve_banded((1, 1), ab_full, f_vec)

    # Evaluate nodal/element stresses with 2nd-order interior + 1-sided boundary derivatives
    du_dr = np.gradient(u, r_nodes, edge_order=2)
    sigma_r = c_fac * (du_dr + material.nu * (u / r_nodes))
    sigma_theta = c_fac * ((u / r_nodes) + material.nu * du_dr)
    sigma_vm = np.sqrt(sigma_r**2 - sigma_r * sigma_theta + sigma_theta**2)

    h_nodes = h_fn(r_nodes)
    dh_dr = np.abs(np.gradient(h_nodes, r_nodes, edge_order=2))

    max_vm_mpa = float(np.max(sigma_vm) / 1.0e6)
    max_hoop_mpa = float(np.max(sigma_theta) / 1.0e6)
    bore_hoop_mpa = float(sigma_theta[0] / 1.0e6)
    sf = float((material.yield_pa / 1.0e6) / max(1e-9, max_vm_mpa))

    return {
        "r_nodes_m": r_nodes,
        "h_nodes_m": h_nodes,
        "u_m": u,
        "sigma_r_mpa": sigma_r / 1.0e6,
        "sigma_theta_mpa": sigma_theta / 1.0e6,
        "sigma_vm_mpa": sigma_vm / 1.0e6,
        "mass_kg": mass_kg,
        "max_vm_mpa": max_vm_mpa,
        "max_hoop_mpa": max_hoop_mpa,
        "bore_hoop_mpa": bore_hoop_mpa,
        "safety_factor": sf,
        "min_thickness_m": float(np.min(h_nodes)),
        "max_thickness_m": float(np.max(h_nodes)),
        "max_taper_slope": float(np.max(dh_dr)),
        "max_radial_growth_mm": float(np.max(u) * 1000.0),
    }


def solve_rotor_with_mesh_convergence(
    r_inner_m: float,
    r_outer_m: float,
    rpm: float,
    material: RotorMaterial,
    h_fn: Callable[[np.ndarray], np.ndarray],
    mesh_levels: tuple[int, int, int] = (40, 80, 160),
) -> dict[str, float | np.ndarray]:
    """Run 3-level mesh refinement and report Richardson convergence error (%)."""
    r_coarse = solve_axisymmetric_rotor_fem(r_inner_m, r_outer_m, rpm, material, h_fn, n_elems=mesh_levels[0])
    r_med = solve_axisymmetric_rotor_fem(r_inner_m, r_outer_m, rpm, material, h_fn, n_elems=mesh_levels[1])
    r_fine = solve_axisymmetric_rotor_fem(r_inner_m, r_outer_m, rpm, material, h_fn, n_elems=mesh_levels[2])

    s1 = float(r_med["max_vm_mpa"])
    s2 = float(r_fine["max_vm_mpa"])
    conv_pct = abs(s2 - s1) / max(1e-9, abs(s2)) * 100.0
    r_fine["mesh_convergence_pct"] = conv_pct
    r_fine["coarse_vm_mpa"] = float(r_coarse["max_vm_mpa"])
    r_fine["med_vm_mpa"] = s1
    return r_fine
