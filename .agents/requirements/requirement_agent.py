from __future__ import annotations

from project_agents.prompt_loader import load_prompt
from project_agents.requirements.context import RequirementsContext
from project_agents.requirements.outputs import RequirementDraft
from project_agents.requirements.tools import (
    read_requirements_task_context,
    validate_forbidden_data_policy,
    write_requirements_artifacts,
)
from project_agents.sdk import AgentSpec


requirement_agent = AgentSpec(
    name="RequirementAgent",
    instructions=load_prompt("requirement_agent.md"),
    tools=[
        read_requirements_task_context,
        validate_forbidden_data_policy,
        write_requirements_artifacts,
    ],
    output_type=RequirementDraft,
    context_type=RequirementsContext,
    handoff_names=["ResearchAgent", "PlanningAgent"],
    handoff_description="Interpret competition constraints and forbidden-data policy for downstream research and planning.",
    metadata={
        "department": "requirements",
        "role": "Interpret competition constraints and write auditable requirement artifacts.",
    },
)

__all__ = ["requirement_agent"]


# End of file: declares the requirement SDK Agent.
