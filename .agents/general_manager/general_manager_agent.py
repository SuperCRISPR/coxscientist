from __future__ import annotations

from project_agents.general_manager.context import GeneralManagerContext
from project_agents.general_manager.outputs import GeneralManagerPlan
from project_agents.general_manager.tools import (
    list_general_manager_artifacts,
    read_general_manager_agent_lessons,
    read_general_manager_artifact_excerpt,
    read_general_manager_run_settings,
    read_general_manager_task_context,
    write_general_manager_handoff,
)
from project_agents.sdk import AgentSpec


general_manager_agent = AgentSpec(
    name="GeneralManagerAgent",
    instructions=(
        "You are the top-level General Manager for the autonomous protein "
        "ensemble research workflow. Route ownership between department manager "
        "Agents using handoffs, keep the phase loop auditable, and never claim "
        "that repository cloning, model training, structure generation, or MD "
        "execution happened unless durable artifacts prove it. Your default loop "
        "is requirements -> research -> strategy -> engineering -> evaluation -> "
        "strategy revision -> reporting. At the start of each run, read the Agent "
        "lessons review book, decide which lessons apply, and route only relevant "
        "department-specific guidance through General Manager handoffs. For "
        "continuation runs, read prior status, reports, metrics, workflow "
        "findings, and human feedback before assigning work. Preserve prior "
        "artifacts and route a revised score-aware plan rather than restarting."
    ),
    tools=[
        read_general_manager_task_context,
        read_general_manager_run_settings,
        read_general_manager_agent_lessons,
        list_general_manager_artifacts,
        read_general_manager_artifact_excerpt,
        write_general_manager_handoff,
    ],
    output_type=GeneralManagerPlan,
    context_type=GeneralManagerContext,
    handoff_names=[
        "RequirementsManagerAgent",
        "ResearchManagerAgent",
        "StrategyManagerAgent",
        "EngineeringManagerAgent",
        "EvaluationManagerAgent",
        "ReportingManagerAgent",
    ],
    handoff_description="Own the global workflow and hand off phase ownership to department managers.",
    metadata={
        "department": "general_manager",
        "role": "Top-level manager for autonomous cross-department research orchestration.",
        "manager": True,
    },
)


__all__ = ["general_manager_agent"]


# End of file: declares the top-level GeneralManagerAgent SDK manager with review routing.
