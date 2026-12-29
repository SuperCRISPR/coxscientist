from __future__ import annotations

from project_agents.evaluation.context import EvaluationContext
from project_agents.evaluation.outputs import PhysicalEvidenceDraft
from project_agents.evaluation.tools import (
    list_evaluation_artifacts,
    read_evaluation_artifact_excerpt,
    read_evaluation_run_settings,
    summarize_evaluation_md_outputs,
)
from project_agents.sdk import AgentSpec


physical_evidence_agent = AgentSpec(
    name="PhysicalEvidenceAgent",
    instructions=(
        "You are the physical evidence Agent. Interpret MD-derived labels, "
        "distinguish stable physical signals from failed or insufficient runs, "
        "and decide whether another active-learning iteration is warranted."
    ),
    tools=[
        read_evaluation_run_settings,
        list_evaluation_artifacts,
        read_evaluation_artifact_excerpt,
        summarize_evaluation_md_outputs,
    ],
    output_type=PhysicalEvidenceDraft,
    context_type=EvaluationContext,
    handoff_names=["ReviewerAgent", "ActiveLearningAgent"],
    handoff_description="Interpret MD-derived physical labels and route to review or another active-learning loop.",
    metadata={
        "department": "evaluation",
        "role": "Interpret MD-derived physical labels and their uncertainty.",
    },
)

__all__ = ["physical_evidence_agent"]


# End of file: declares the physical evidence SDK Agent.
