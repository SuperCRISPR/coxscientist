from __future__ import annotations

from project_agents.engineering.context import EngineeringContext
from project_agents.engineering.outputs import GromacsExecutionDecision
from project_agents.engineering.tools import (
    list_engineering_artifacts,
    read_engineering_artifact_excerpt,
    read_engineering_run_settings,
    run_engineering_gromacs_query_batch,
)
from project_agents.sdk import AgentSpec


gromacs_execution_agent = AgentSpec(
    name="GromacsExecutionAgent",
    instructions=(
        "You are the controlled GROMACS execution Agent. You may request real "
        "GROMACS jobs through a narrow tool interface and must report blockers "
        "instead of fabricating simulation outputs."
    ),
    tools=[
        read_engineering_run_settings,
        list_engineering_artifacts,
        read_engineering_artifact_excerpt,
        run_engineering_gromacs_query_batch,
    ],
    output_type=GromacsExecutionDecision,
    context_type=EngineeringContext,
    handoff_names=["PhysicalEvidenceAgent"],
    handoff_description="Run controlled GROMACS jobs and hand off real outcomes or blockers to evaluation.",
    metadata={
        "department": "engineering",
        "role": "Start real GROMACS execution through audited tools.",
    },
)

__all__ = ["gromacs_execution_agent"]


# End of file: declares the GROMACS execution SDK Agent.
