from __future__ import annotations

from project_agents.prompt_loader import load_prompt
from project_agents.sdk import AgentSpec
from project_agents.strategy.context import StrategyContext
from project_agents.strategy.outputs import PlanDraft
from project_agents.strategy.tools import (
    list_strategy_artifacts,
    read_strategy_artifact_excerpt,
    read_strategy_run_settings,
    read_strategy_task_context,
)


planning_agent = AgentSpec(
    name="PlanningAgent",
    instructions=load_prompt("planner_agent.md"),
    tools=[
        read_strategy_task_context,
        read_strategy_run_settings,
        list_strategy_artifacts,
        read_strategy_artifact_excerpt,
    ],
    output_type=PlanDraft,
    context_type=StrategyContext,
    handoff_names=["ActiveLearningAgent", "ReviewerAgent"],
    handoff_description="Turn requirements and evidence into an executable plan for active learning and review.",
    metadata={
        "department": "strategy",
        "role": "Turn requirements and evidence into an executable research plan.",
    },
)

__all__ = ["planning_agent"]


# End of file: declares the planning SDK Agent.
