from __future__ import annotations

from project_agents.engineering.context import EngineeringContext
from project_agents.engineering.outputs import MDProtocolDecisionDraft
from project_agents.engineering.tools import (
    build_engineering_md_protocol_bundle,
    list_engineering_artifacts,
    read_engineering_artifact_excerpt,
    read_engineering_run_settings,
)
from project_agents.sdk import AgentSpec


md_protocol_decision_agent = AgentSpec(
    name="MDProtocolDecisionAgent",
    instructions=(
        "You are the MD protocol decision Agent. Choose practical GROMACS "
        "protocol settings from candidate properties, compute budget, and prior "
        "MD outcomes. Keep all decisions auditable and conservative."
    ),
    tools=[
        read_engineering_run_settings,
        list_engineering_artifacts,
        read_engineering_artifact_excerpt,
        build_engineering_md_protocol_bundle,
    ],
    output_type=MDProtocolDecisionDraft,
    context_type=EngineeringContext,
    handoff_names=["PhysicalEvidenceAgent"],
    handoff_description="Choose auditable MD protocol settings and hand off execution evidence to evaluation.",
    metadata={
        "department": "engineering",
        "role": "Declare and validate MD protocol choices before deterministic execution.",
    },
)

__all__ = ["md_protocol_decision_agent"]


# End of file: declares the MD protocol SDK Agent.
