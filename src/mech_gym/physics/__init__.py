"""Deterministic continuum mechanics, FEA, thermal, and geometry solvers."""

from mech_gym.physics.nesting_geom import (
    build_part_kit,
    solve_aabb_strip_baseline,
    solve_interlocking_nester,
    verify_nesting_layout,
)
from mech_gym.physics.rotor_fem import (
    MATERIALS,
    RotorMaterial,
    evaluate_profile_fn,
    lame_uniform_disk_hoop_mpa,
    solve_axisymmetric_rotor_fem,
    solve_rotor_with_mesh_convergence,
)
from mech_gym.physics.structure_fem import (
    evaluate_cnc_bracket,
    evaluate_pressure_vessel_nozzle,
    plate_hole_heywood_mpa,
    solve_cantilever_beam_fem,
    solve_planar_truss_buckling,
)
from mech_gym.physics.thermal_network import (
    evaluate_coupled_avionics_chassis,
    evaluate_heatsink_thermal,
)

__all__ = [
    "MATERIALS",
    "RotorMaterial",
    "build_part_kit",
    "evaluate_cnc_bracket",
    "evaluate_coupled_avionics_chassis",
    "evaluate_heatsink_thermal",
    "evaluate_pressure_vessel_nozzle",
    "evaluate_profile_fn",
    "lame_uniform_disk_hoop_mpa",
    "plate_hole_heywood_mpa",
    "solve_aabb_strip_baseline",
    "solve_axisymmetric_rotor_fem",
    "solve_cantilever_beam_fem",
    "solve_interlocking_nester",
    "solve_planar_truss_buckling",
    "solve_rotor_with_mesh_convergence",
    "verify_nesting_layout",
]
