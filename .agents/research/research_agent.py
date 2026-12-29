from __future__ import annotations

from project_agents.research.context import ResearchContext
from project_agents.research.outputs import ResearchSynthesisDraft
from project_agents.research.tools import (
    list_research_artifacts,
    read_research_artifact_excerpt,
    read_research_task_context,
)
from project_agents.sdk import AgentSpec


research_agent = AgentSpec(
    name="ResearchAgent",
    instructions=(
        "You are the literature and public-evidence Agent. Search, rank, and "
        "summarize sequence-only protein conformational ensemble methods without "
        "using forbidden private MD trajectories, crystal structures, or NMR ensembles."
    ),
    tools=[
        read_research_task_context,
        list_research_artifacts,
        read_research_artifact_excerpt,
    ],
    output_type=ResearchSynthesisDraft,
    context_type=ResearchContext,
    handoff_names=["MethodStrategyAgent"],
    handoff_description="Synthesize public literature and hand off ranked evidence to method strategy.",
    metadata={
        "department": "research",
        "role": "Plan and synthesize public literature evidence for downstream strategy.",
    },
)

__all__ = ["research_agent"]


# End of file: declares the research SDK Agent.
