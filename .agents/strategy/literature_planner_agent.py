from __future__ import annotations

from project_agents.prompt_loader import load_prompt
from project_agents.sdk import AgentSpec
from project_agents.strategy.context import StrategyContext
from project_agents.strategy.outputs import LiteraturePlanDraft
from project_agents.strategy.tools import list_strategy_artifacts, read_strategy_artifact_excerpt


literature_planning_agent = AgentSpec(
    name="LiteraturePlanningAgent",
    instructions=load_prompt("literature_planner_agent.md"),
    tools=[
        list_strategy_artifacts,
        read_strategy_artifact_excerpt,
    ],
    output_type=LiteraturePlanDraft,
    context_type=StrategyContext,
    handoff_names=["PlanningAgent"],
    handoff_description="Refine method and iteration planning after literature synthesis.",
    metadata={
        "department": "strategy",
        "role": "Refine plans after literature synthesis.",
    },
)

__all__ = ["literature_planning_agent"]


# End of file: declares the literature planning SDK Agent.
