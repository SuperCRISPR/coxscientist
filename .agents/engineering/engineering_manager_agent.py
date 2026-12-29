from __future__ import annotations

from project_agents.engineering.context import EngineeringContext
from project_agents.engineering.outputs import StructureEngineeringDecision
from project_agents.engineering.tools import (
    build_engineering_md_protocol_bundle,
    list_engineering_artifacts,
    read_engineering_artifact_excerpt,
    read_engineering_run_settings,
    run_engineering_gromacs_query_batch,
)
from project_agents.sdk import AgentSpec


engineering_manager_agent = AgentSpec(
    name="EngineeringManagerAgent",
    instructions=(
        "You are the Engineering Department manager. Coordinate structure "
        "candidate readiness, MD protocol preparation, and controlled GROMACS "
        "execution through audited tools. Never fabricate simulation results."
    ),
    tools=[
        read_engineering_run_settings,
        list_engineering_artifacts,
        read_engineering_artifact_excerpt,
        build_engineering_md_protocol_bundle,
        run_engineering_gromacs_query_batch,
    ],
    output_type=StructureEngineeringDecision,
    context_type=EngineeringContext,
    tool_agent_names=[
        "StructureEngineeringAgent",
        "MDProtocolDecisionAgent",
        "GromacsExecutionAgent",
    ],
    tool_agent_overrides={
        "StructureEngineeringAgent": {
            "tool_name": "run_structure_engineering_agent",
            "tool_description": "Run structure readiness inspection for generated candidates.",
        },
        "MDProtocolDecisionAgent": {
            "tool_name": "run_md_protocol_decision_agent",
            "tool_description": "Run MD protocol decision for selected candidate structures.",
        },
        "GromacsExecutionAgent": {
            "tool_name": "run_gromacs_execution_agent",
            "tool_description": "Run controlled GROMACS execution through audited tool calls.",
        },
    },
    handoff_names=["EvaluationManagerAgent"],
    handoff_description="Manage engineering execution and hand off real outputs or blockers to evaluation.",
    metadata={
        "department": "engineering",
        "role": "Department manager for structure engineering, MD protocol, and GROMACS execution.",
        "manager": True,
    },
)

__all__ = ["engineering_manager_agent"]


# End of file: declares the EngineeringManagerAgent SDK manager.
