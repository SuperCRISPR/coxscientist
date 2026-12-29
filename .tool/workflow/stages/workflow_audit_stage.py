from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.continuation import continuation_relative_path
from project_tool.runtime.core.db import count_rows
from project_tool.runtime.core.run_context import RunContext


class WorkflowAuditStage(WorkflowStage):
    name = "WorkflowAuditAgent"
    stage_name = "WorkflowAuditStage"
    next_agent = "DirectorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        messages = _load_messages(ctx)
        report = _render_report(ctx, messages)
        artifact = write_artifact(
            ctx,
            "report.workflow_audit",
            continuation_relative_path(ctx, "artifacts/reports/workflow_audit_report.md"),
            report,
            self.name,
        )
        return StageResult(
            status="succeeded",
            summary=f"Generated workflow audit report for {len(messages)} agent messages.",
            created_artifacts=[artifact.path],
            messages=["Workflow audit report is ready."],
            next_actions=["Use workflow audit report for competition trace review."],
        )


def _load_messages(ctx: RunContext) -> list[dict]:
    if not ctx.messages_path.exists():
        return []
    messages = []
    for line in ctx.messages_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            messages.append(json.loads(line))
    return messages


def _render_report(ctx: RunContext, messages: list[dict]) -> str:
    artifact_count = count_rows(ctx.db_path, "artifacts") if ctx.db_path.exists() else 0
    decision_count = count_rows(ctx.db_path, "decisions") if ctx.db_path.exists() else 0
    lines = [
        "# Workflow Audit Report",
        "",
        f"- Run ID: `{ctx.run_id}`",
        f"- Agent message count: {len(messages)}",
        f"- Artifact count before audit report: {artifact_count}",
        f"- Decision count: {decision_count}",
        "",
        "## Agent Timeline",
        "",
    ]
    for msg in messages:
        metadata = msg.get("metadata", {})
        llm = metadata.get("llm", {})
        trace_path = llm.get("trace_path")
        lines.extend(
            [
                f"### {msg.get('from_agent')} -> {msg.get('to_agent')}",
                "",
                f"- Status: `{msg.get('status')}`",
                f"- Created at: `{msg.get('created_at')}`",
                f"- Summary: {msg.get('summary')}",
                f"- Model: `{llm.get('model')}`" if llm else "- Model: n/a",
                f"- LLM mode: `{llm.get('llm_mode')}`" if llm else "- LLM mode: n/a",
                f"- Used fallback: `{llm.get('used_fallback')}`" if llm else "- Used fallback: n/a",
                f"- Trace path: `{trace_path}`" if trace_path else "- Trace path: n/a",
                "- Output artifacts:",
                *[f"  - `{path}`" for path in msg.get("paths", [])],
                "",
            ]
        )
    lines.extend(
        [
            "## Notes",
            "",
            "- Prompt/input/raw-output traces are stored under `artifacts/llm_traces/` when an Agent uses LLMRuntime.",
            "- Non-LLM Agents are audited through `agent.log`, artifacts, and message entries.",
            "- Literature search raw responses and provider errors are stored under `artifacts/literature/search_results/` and `search_errors.json`.",
            "- Method and iteration decisions are recorded in SQLite `decisions` and mirrored as markdown artifacts.",
            "- Secrets such as API keys are not written to trace files.",
            "",
        ]
    )
    return "\n".join(lines)
