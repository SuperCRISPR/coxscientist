from __future__ import annotations

from project_agents.sdk import AgentSpec
from project_agents.strategy.context import StrategyContext
from project_agents.strategy.outputs import ActiveLearningDecisionDraft
from project_agents.strategy.tools import (
    build_strategy_active_learning_batch,
    list_strategy_artifacts,
    read_strategy_artifact_excerpt,
    read_strategy_run_settings,
)


active_learning_agent = AgentSpec(
    name="ActiveLearningAgent",
    instructions=(
        "You are the active-learning Agent for the AI + MD loop. Decide which "
        "candidate structures should receive scarce GROMACS simulation budget, "
        "using uncertainty, moderate fold-preserving diversity, physical risk, "
        "and previous MD-derived labels. Do not select extreme global CA-RMSD "
        "outliers merely because they increase raw diversity."
    ),
    tools=[
        read_strategy_run_settings,
        list_strategy_artifacts,
        read_strategy_artifact_excerpt,
        build_strategy_active_learning_batch,
    ],
    output_type=ActiveLearningDecisionDraft,
    context_type=StrategyContext,
    handoff_names=["MDProtocolDecisionAgent"],
    handoff_description="Select MD query structures and hand off to MD protocol decision.",
    metadata={
        "department": "strategy",
        "role": "Select MD queries and explain active-learning tradeoffs.",
    },
)

__all__ = ["active_learning_agent"]


# End of file: declares the active-learning SDK Agent.
