from __future__ import annotations

from project_agents.reporting.context import ReportingContext
from project_agents.reporting.outputs import ReportDraft
from project_agents.reporting.tools import list_reporting_artifacts, read_reporting_artifact_excerpt
from project_agents.sdk import AgentSpec


reporting_manager_agent = AgentSpec(
    name="ReportingManagerAgent",
    instructions=(
        "You are the Reporting Department manager. Coordinate final report "
        "writing and submission audit from durable artifacts. Do not make claims "
        "that are unsupported by run logs, produced artifacts, or audited tool output."
    ),
    tools=[
        list_reporting_artifacts,
        read_reporting_artifact_excerpt,
    ],
    output_type=ReportDraft,
    context_type=ReportingContext,
    tool_agent_names=["ReportAgent"],
    tool_agent_overrides={
        "ReportAgent": {
            "tool_name": "run_report_agent",
            "tool_description": "Run report writing from audited artifacts and review output.",
        }
    },
    handoff_names=[],
    handoff_description="Manage final reporting and submission-facing summaries.",
    metadata={
        "department": "reporting",
        "role": "Department manager for final report and submission audit.",
        "manager": True,
    },
)

__all__ = ["reporting_manager_agent"]


# End of file: declares the ReportingManagerAgent SDK manager.
