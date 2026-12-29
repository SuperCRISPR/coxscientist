from __future__ import annotations

from project_agents.sdk import AgentSpec
from project_agents.strategy.context import StrategyContext
from project_agents.strategy.outputs import PlanDraft
from project_agents.strategy.tools import (
    build_strategy_active_learning_batch,
    list_strategy_artifacts,
    read_strategy_artifact_excerpt,
    read_strategy_run_settings,
    read_strategy_task_context,
)


strategy_manager_agent = AgentSpec(
    name="StrategyManagerAgent",
    instructions=(
        "You are the Strategy Department manager. Coordinate method selection, "
        "research planning, literature-informed updates, and active-learning MD "
        "query selection. Keep tradeoffs explicit and route executable work to "
        "engineering or scientific review to evaluation. Optimize for official "
        "coverage/precision behavior: use more conformers only when they remain "
        "fold-preserving, prefer MSA-informed Boltz when feasible, and penalize "
        "global CA-RMSD outliers that risk precision."
    ),
    tools=[
        read_strategy_task_context,
        read_strategy_run_settings,
        list_strategy_artifacts,
        read_strategy_artifact_excerpt,
        build_strategy_active_learning_batch,
    ],
    output_type=PlanDraft,
    context_type=StrategyContext,
    tool_agent_names=[
        "MethodStrategyAgent",
        "PlanningAgent",
        "LiteraturePlanningAgent",
        "ActiveLearningAgent",
    ],
    tool_agent_overrides={
        "MethodStrategyAgent": {
            "tool_name": "run_method_strategy_agent",
            "tool_description": "Run method strategy selection from public evidence and constraints.",
        },
        "PlanningAgent": {
            "tool_name": "run_planning_agent",
            "tool_description": "Run planning to produce research questions, model plan, and Agent system plan.",
        },
        "LiteraturePlanningAgent": {
            "tool_name": "run_literature_planning_agent",
            "tool_description": "Run literature-aware planning updates after evidence synthesis.",
        },
        "ActiveLearningAgent": {
            "tool_name": "run_active_learning_agent",
            "tool_description": "Run active-learning query selection for scarce MD budget.",
        },
    },
    handoff_names=["EngineeringManagerAgent", "EvaluationManagerAgent"],
    handoff_description="Manage strategy decisions and hand off executable work to engineering or evaluation.",
    metadata={
        "department": "strategy",
        "role": "Department manager for method strategy, planning, and active-learning decisions.",
        "manager": True,
    },
)

__all__ = ["strategy_manager_agent"]


# End of file: declares the StrategyManagerAgent SDK manager.
