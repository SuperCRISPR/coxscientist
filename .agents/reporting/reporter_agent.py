from __future__ import annotations

from project_agents.prompt_loader import load_prompt
from project_agents.reporting.context import ReportingContext
from project_agents.reporting.outputs import ReportDraft
from project_agents.reporting.tools import list_reporting_artifacts, read_reporting_artifact_excerpt
from project_agents.sdk import AgentSpec


report_agent = AgentSpec(
    name="ReportAgent",
    instructions=load_prompt("reporter_agent.md"),
    tools=[
        list_reporting_artifacts,
        read_reporting_artifact_excerpt,
    ],
    output_type=ReportDraft,
    context_type=ReportingContext,
    handoff_names=[],
    handoff_description="Write final reports and submission-facing summaries from audited artifacts.",
    metadata={
        "department": "reporting",
        "role": "Write final reports from auditable artifacts without unsupported claims.",
    },
)

__all__ = ["report_agent"]


# End of file: declares the reporting SDK Agent.
