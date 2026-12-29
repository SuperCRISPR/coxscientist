from __future__ import annotations

from project_agents.prompt_loader import load_prompt
from project_agents.evaluation.context import EvaluationContext
from project_agents.evaluation.outputs import ReviewDraft
from project_agents.evaluation.tools import list_evaluation_artifacts, read_evaluation_artifact_excerpt
from project_agents.sdk import AgentSpec


reviewer_agent = AgentSpec(
    name="ReviewerAgent",
    instructions=load_prompt("reviewer_agent.md"),
    tools=[
        list_evaluation_artifacts,
        read_evaluation_artifact_excerpt,
    ],
    output_type=ReviewDraft,
    context_type=EvaluationContext,
    handoff_names=["ReportAgent"],
    handoff_description="Review scientific claims and hand off approved evidence to reporting.",
    metadata={
        "department": "evaluation",
        "role": "Review scientific claims, compliance, and missing evidence.",
    },
)

__all__ = ["reviewer_agent"]


# End of file: declares the reviewer SDK Agent.
