from __future__ import annotations

import json

from project_tool.reference_repos.inspection import inspect_reference_repositories, render_reference_repo_report
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.workflow.base import StageResult, WorkflowStage


class ReferenceRepoStage(WorkflowStage):
    """Clone and inspect public reference-code repositories.

    Inputs:
        Run settings with reference repository configuration.
    Outputs:
        JSON summary and Markdown report of repository provenance and entrypoints.
    """

    name = "ReferenceRepoAgent"
    stage_name = "ReferenceRepoStage"
    next_agent = "MethodSelectorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Run reference repository inspection."""

        settings = ctx.load_run_settings()
        summary = inspect_reference_repositories(ctx.repo_root, settings)
        summary_artifact = write_artifact(
            ctx,
            "reference_repo.summary",
            "artifacts/reference_repos/reference_repo_summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2),
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "reference_repo.report",
            "artifacts/reference_repos/reference_repo_report.md",
            render_reference_repo_report(summary),
            self.name,
        )
        blockers = summary.get("blockers", [])
        status = "needs_attention" if blockers else "succeeded"
        return StageResult(
            status=status,
            summary=f"Inspected {summary.get('requested_count', 0)} reference repositories; blockers={len(blockers)}.",
            created_artifacts=[summary_artifact.path, report_artifact.path],
            messages=["Reference repository inspection is ready for strategy and training stages."],
            next_actions=["Run MethodSelectorAgent and PlannerAgent."],
            metadata={"blockers": blockers, "repository_count": summary.get("requested_count", 0)},
        )


# End of file: workflow stage for public reference-code acquisition and inspection.
