from __future__ import annotations

from project_agents.research.context import ResearchContext
from project_agents.research.outputs import ResearchSynthesisDraft
from project_agents.research.tools import (
    list_research_artifacts,
    read_research_artifact_excerpt,
    read_research_task_context,
)
from project_agents.sdk import AgentSpec


research_manager_agent = AgentSpec(
    name="ResearchManagerAgent",
    instructions=(
        "You are the Research Department manager. Coordinate public-evidence "
        "search and synthesis, reject forbidden private data sources, and prepare "
        "a compact evidence handoff for strategy."
    ),
    tools=[
        read_research_task_context,
        list_research_artifacts,
        read_research_artifact_excerpt,
    ],
    output_type=ResearchSynthesisDraft,
    context_type=ResearchContext,
    tool_agent_names=["ResearchAgent"],
    tool_agent_overrides={
        "ResearchAgent": {
            "tool_name": "run_research_agent",
            "tool_description": "Run the research worker to synthesize public literature evidence.",
        }
    },
    handoff_names=["StrategyManagerAgent"],
    handoff_description="Manage public literature synthesis and hand off evidence to strategy.",
    metadata={
        "department": "research",
        "role": "Department manager for literature evidence and public-source quality control.",
        "manager": True,
    },
)

__all__ = ["research_manager_agent"]


# End of file: declares the ResearchManagerAgent SDK manager.
