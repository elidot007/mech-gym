"""Verify Tier-3 frontier physical impossibility for naive templates vs optimizer feasibility."""

from __future__ import annotations

from mech_gym.baselines import naive_template_solver, physics_optimizer_solver
from mech_gym.evaluator import evaluate_proposal
from mech_gym.tasks import get_task, list_tasks
from mech_gym.types import DesignProposal, TaskTier


def test_flat_rotor_is_physically_impossible_at_any_uniform_thickness():
    spec = get_task("t3_rotor_23500rpm_tapered")
    for h_m in (0.004, 0.010, 0.020, 0.032):
        rep = evaluate_proposal(DesignProposal(spec.task_id, {"mode": "uniform", "h_m": h_m}, "flat_sweep"))
        assert not rep.passed
        assert rep.metrics["safety_factor"] < 1.65


def test_naive_template_fails_majority_of_tier3_frontier_tasks():
    tier3 = list_tasks(TaskTier.TIER3_FRONTIER_COUPLED)
    passed = sum(1 for t in tier3 if evaluate_proposal(naive_template_solver(t)).passed)
    assert passed <= 1, f"Expected naive template to fail Tier-3 frontier tasks, got {passed}/{len(tier3)}"


def test_physics_optimizer_proves_every_task_feasible():
    for spec in list_tasks():
        prop = physics_optimizer_solver(spec)
        rep = evaluate_proposal(prop)
        assert rep.passed, f"Optimizer failed {spec.task_id}: {rep.violations} | metrics={rep.metrics}"
