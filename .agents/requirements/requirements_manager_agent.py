from __future__ import annotations

from project_agents.requirements.context import RequirementsContext
from project_agents.requirements.outputs import RequirementDraft
from project_agents.requirements.tools import read_requirements_task_context, validate_forbidden_data_policy
from project_agents.sdk import AgentSpec


requirements_manager_agent = AgentSpec(
    name="RequirementsManagerAgent",
    instructions=(
        "You are the Requirements Department manager. Coordinate requirements "
        "interpretation, confirm forbidden-data constraints, and decide when the "
        "research or strategy departments have enough auditable constraints to proceed."
    ),
    tools=[
        read_requirements_task_context,
        validate_forbidden_data_policy,
    ],
    output_type=RequirementDraft,
    context_type=RequirementsContext,
    tool_agent_names=["RequirementAgent"],
    tool_agent_overrides={
        "RequirementAgent": {
            "tool_name": "run_requirement_agent",
            "tool_description": "Run the requirements worker to draft constraints, checklist, and forbidden-data policy.",
        }
    },
    handoff_names=["ResearchManagerAgent", "StrategyManagerAgent"],
    handoff_description="Manage competition constraints and route approved requirements to research or strategy.",
    metadata={
        "department": "requirements",
        "role": "Department manager for constraints, compliance, and requirement handoff readiness.",
        "manager": True,
    },
)

__all__ = ["requirements_manager_agent"]


# End of file: declares the RequirementsManagerAgent SDK manager.
