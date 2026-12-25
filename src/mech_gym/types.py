"""Core schema types for MechGym tasks, proposals, and deterministic grading."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TaskTier(str, Enum):
    TIER1_ANCHOR = "tier1_verification_anchor"
    TIER2_DFM_PARAMETRIC = "tier2_parametric_dfm"
    TIER3_FRONTIER_COUPLED = "tier3_frontier_coupled"


@dataclass(frozen=True)
class TaskSpec:
    """Public task specification exposed to candidate agents (zero leaked targets)."""

    task_id: str
    title: str
    family: str
    tier: TaskTier
    description: str
    inputs: dict[str, Any]
    constraints: dict[str, Any]
    objective: str
    decision_schema: dict[str, str]

    def public_prompt_dict(self) -> dict[str, Any]:
        """Serialize strictly non-leaking fields for blind agent evaluation."""
        return {
            "task_id": self.task_id,
            "title": self.title,
            "family": self.family,
            "tier": self.tier.value,
            "description": self.description,
            "inputs": self.inputs,
            "constraints": self.constraints,
            "objective": self.objective,
            "decision_schema": self.decision_schema,
        }


@dataclass
class DesignProposal:
    """Structured engineering design or solver output submitted for verification."""

    task_id: str
    parameters: dict[str, Any]
    solver_name: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationReport:
    """Deterministic physics & manufacturability grading outcome."""

    task_id: str
    tier: str
    family: str
    solver_name: str
    passed: bool
    feasible: bool
    score: float  # 0.0 to 100.0
    metrics: dict[str, float]
    violations: list[str]
    mesh_convergence_pct: float | None = None
    elapsed_ms: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteSummary:
    """Aggregate benchmark report across a set of tasks."""

    solver_name: str
    total_tasks: int
    passed_tasks: int
    pass_rate_pct: float
    mean_score: float
    by_tier: dict[str, dict[str, float]]
    reports: list[VerificationReport]

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_name": self.solver_name,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "pass_rate_pct": round(self.pass_rate_pct, 2),
            "mean_score": round(self.mean_score, 2),
            "by_tier": self.by_tier,
            "reports": [r.to_dict() for r in self.reports],
        }
