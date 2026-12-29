from __future__ import annotations

from project_agents.sdk import AgentSpec
from project_agents.strategy.context import StrategyContext
from project_agents.strategy.outputs import MethodStrategyDraft
from project_agents.strategy.tools import (
    list_strategy_artifacts,
    read_strategy_artifact_excerpt,
    read_strategy_run_settings,
)


method_strategy_agent = AgentSpec(
    name="MethodStrategyAgent",
    instructions=(
        "You are the method strategy Agent. Select sequence-only modeling and "
        "validation strategies from the public evidence base, and explain tradeoffs "
        "for feasibility, compliance, and expected scientific gain."
    ),
    tools=[
        list_strategy_artifacts,
        read_strategy_artifact_excerpt,
        read_strategy_run_settings,
    ],
    output_type=MethodStrategyDraft,
    context_type=StrategyContext,
    handoff_names=["PlanningAgent"],
    handoff_description="Choose compliant modeling methods and hand off to planning.",
    metadata={
        "department": "strategy",
        "role": "Choose modeling methods and validation strategy.",
    },
)

__all__ = ["method_strategy_agent"]


# End of file: declares the method strategy SDK Agent.
