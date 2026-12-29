from __future__ import annotations

from project_agents.evaluation.context import EvaluationContext
from project_agents.evaluation.outputs import IterationDecisionDraft
from project_agents.evaluation.tools import (
    list_evaluation_artifacts,
    read_evaluation_artifact_excerpt,
    read_evaluation_run_settings,
    summarize_evaluation_md_outputs,
)
from project_agents.sdk import AgentSpec


evaluation_manager_agent = AgentSpec(
    name="EvaluationManagerAgent",
    instructions=(
        "You are the Evaluation Department manager. Coordinate proxy metrics, "
        "MD-derived physical evidence, scientific review, and loop-continuation "
        "decisions. Route back to strategy only when another iteration is justified. "
        "Review final candidate sets for coverage/precision balance, invalid "
        "structures, severe clashes, compactness outliers, and excessive global "
        "CA-RMSD outliers likely to hurt precision."
    ),
    tools=[
        read_evaluation_run_settings,
        list_evaluation_artifacts,
        read_evaluation_artifact_excerpt,
        summarize_evaluation_md_outputs,
    ],
    output_type=IterationDecisionDraft,
    context_type=EvaluationContext,
    tool_agent_names=["PhysicalEvidenceAgent", "ReviewerAgent"],
    tool_agent_overrides={
        "PhysicalEvidenceAgent": {
            "tool_name": "run_physical_evidence_agent",
            "tool_description": "Run physical evidence interpretation from MD labels and blockers.",
        },
        "ReviewerAgent": {
            "tool_name": "run_reviewer_agent",
            "tool_description": "Run scientific and compliance review before reporting.",
        },
    },
    handoff_names=["StrategyManagerAgent", "ReportingManagerAgent"],
    handoff_description="Manage evaluation and hand off to another strategy loop or final reporting.",
    metadata={
        "department": "evaluation",
        "role": "Department manager for evidence interpretation, review, and iteration decisions.",
        "manager": True,
    },
)

__all__ = ["evaluation_manager_agent"]


# End of file: declares the EvaluationManagerAgent SDK manager.
