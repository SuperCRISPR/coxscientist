from __future__ import annotations

from project_agents.engineering.context import EngineeringContext
from project_agents.engineering.outputs import StructureEngineeringDecision
from project_agents.engineering.tools import (
    list_engineering_artifacts,
    read_engineering_artifact_excerpt,
    read_engineering_run_settings,
)
from project_agents.sdk import AgentSpec


structure_engineering_agent = AgentSpec(
    name="StructureEngineeringAgent",
    instructions=(
        "You are the structure engineering Agent. Inspect generation artifacts, "
        "decide whether candidate structures are ready for evaluation, and request "
        "deterministic structure tools when more candidates are needed. Support "
        "up to 10 conformers per problem when requested, but require provenance, "
        "valid mmCIF output, and no silent fallback from production backends."
    ),
    tools=[
        read_engineering_run_settings,
        list_engineering_artifacts,
        read_engineering_artifact_excerpt,
    ],
    output_type=StructureEngineeringDecision,
    context_type=EngineeringContext,
    handoff_names=["ActiveLearningAgent"],
    handoff_description="Assess structure candidates and hand off ready candidate sets to active learning.",
    metadata={
        "department": "engineering",
        "role": "Coordinate structure-generation tools without embedding execution code.",
    },
)

__all__ = ["structure_engineering_agent"]


# End of file: declares the structure engineering SDK Agent.
