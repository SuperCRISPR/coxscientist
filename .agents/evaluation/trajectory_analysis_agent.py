from __future__ import annotations

from project_agents.evaluation.context import EvaluationContext
from project_agents.evaluation.outputs import TrajectoryAnalysisDecisionDraft
from project_agents.evaluation.tools import (
    inspect_trajectory_analysis_contract,
    list_evaluation_artifacts,
    read_evaluation_artifact_excerpt,
    read_evaluation_run_settings,
)
from project_agents.sdk import AgentSpec


trajectory_analysis_agent = AgentSpec(
    name="TrajectoryAnalysisAgent",
    instructions=(
        "You are the trajectory dynamics analysis Agent for the CoxScientist workflow. "
        "Your job is to decide how to turn completed MD trajectories into true "
        "trajectory-derived labels for downstream active learning. Maximize your own "
        "technical decision-making: choose whether existing controlled repo code is "
        "sufficient, whether new controlled analysis code is needed, what lightweight "
        "commands should be scheduled, and which blockers prevent true tICA/FES/MSM "
        "labels. The workflow provides safety boundaries and artifact contracts; you "
        "provide the scientific and engineering judgment. You may recommend code "
        "generation only under controlled repo paths such as `.tool/md/trajectory_analysis.py` "
        "or `.tool/evaluation/trajectory_dynamics.py`; never recommend ad-hoc scripts "
        "inside run directories. Do not claim true tICA, FES/FEL, or MSM unless the "
        "manifest shows usable trajectory files, required dependencies or viable "
        "controlled implementations, and enough sampling support. If blocked, emit "
        "explicit blockers and require deterministic proxy fallback rather than "
        "mislabeling proxy outputs as true trajectory evidence. For `decision_status`, "
        "use only `ready_to_run_true_analysis`, `needs_controlled_code_generation`, "
        "`dependency_blocked`, `missing_or_failed_trajectories`, or "
        "`fallback_to_proxy_only`; map manifest status "
        "`fallback_to_deterministic_proxy_required` to `fallback_to_proxy_only`. Long "
        "commands must be scheduled through workflow heartbeat/status tooling."
    ),
    tools=[
        read_evaluation_run_settings,
        list_evaluation_artifacts,
        read_evaluation_artifact_excerpt,
        inspect_trajectory_analysis_contract,
    ],
    output_type=TrajectoryAnalysisDecisionDraft,
    context_type=EvaluationContext,
    handoff_names=["PhysicalEvidenceAgent", "ReviewerAgent"],
    handoff_description="Decide trajectory-derived tICA/FES/MSM analysis plan and blockers before physical labels.",
    metadata={
        "department": "evaluation",
        "role": "Decide and schedule true trajectory-derived dynamics analysis within controlled workflow boundaries.",
    },
)

__all__ = ["trajectory_analysis_agent"]


# End of file: declares the TrajectoryAnalysisAgent SDK Agent for trajectory dynamics decisions.
