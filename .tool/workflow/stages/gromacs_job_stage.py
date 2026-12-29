from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact, write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.md.gromacs_runner import GromacsUnavailableError, run_md_query_batch


class GromacsJobStage(WorkflowStage):
    name = "GromacsJobAgent"
    stage_name = "GromacsJobStage"
    next_agent = "MDAnalysisAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Execute real GROMACS jobs for the active-learning MD batch.

        Inputs:
            ctx: Run context containing `md_protocol_bundle.json`.
            input_artifacts: Optional upstream artifact hints.

        Outputs:
            StageResult with MD run summary, or a blocker artifact when GROMACS
            is unavailable.
        """
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        bundle_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"missing MD protocol bundle: {bundle_path}")
        protocol_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        try:
            run_summary = run_md_query_batch(ctx.run_dir, iteration, protocol_bundle, settings)
        except GromacsUnavailableError as exc:
            blocker = _blocker_summary(iteration, str(exc), settings)
            blocker_artifact = write_artifact(
                ctx,
                "md.blocker",
                f"artifacts/md/iter_{iteration:03d}/gromacs_blocker.md",
                blocker,
                self.name,
            )
            append_agent_log(ctx.agent_log_path, self.name, "md_backend_missing", str(exc))
            return StageResult(
                status="blocked",
                summary=str(exc),
                created_artifacts=[blocker_artifact.path],
                messages=["Real GROMACS execution is required for this pipeline and was unavailable."],
                next_actions=["Install GROMACS or set --gmx-command to a valid executable, then rerun this pipeline."],
                metadata={"iteration": iteration, "error": str(exc)},
            )
        summary_artifact = register_artifact(
            ctx,
            "md.run_summary",
            f"artifacts/md/iter_{iteration:03d}/md_run_summary.json",
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "md.run_report",
            f"artifacts/md/iter_{iteration:03d}/md_run_report.md",
            _render_report(run_summary),
            self.name,
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "md_run",
            f"iteration={iteration} succeeded={run_summary.get('succeeded_jobs')} failed={run_summary.get('failed_jobs')} reused={run_summary.get('resume_reused_jobs', 0)} protocol_rejected={run_summary.get('protocol_rejected_job_count', 0)}",
        )
        status = "succeeded" if run_summary.get("failed_jobs", 0) == 0 and run_summary.get("succeeded_jobs", 0) > 0 else "needs_attention"
        return StageResult(
            status=status,
            summary=f"Executed real GROMACS jobs; succeeded={run_summary.get('succeeded_jobs')} failed={run_summary.get('failed_jobs')} reused={run_summary.get('resume_reused_jobs', 0)} protocol_rejected={run_summary.get('protocol_rejected_job_count', 0)}.",
            created_artifacts=[summary_artifact.path, report_artifact.path],
            messages=["GROMACS run summary is ready for MDAnalysisAgent."],
            next_actions=["Run MDAnalysisAgent."],
            metadata={
                "iteration": iteration,
                "succeeded_jobs": run_summary.get("succeeded_jobs"),
                "failed_jobs": run_summary.get("failed_jobs"),
                "resume_reused_jobs": run_summary.get("resume_reused_jobs", 0),
                "protocol_rejected_job_count": run_summary.get("protocol_rejected_job_count", 0),
            },
        )


def _blocker_summary(iteration: int, error: str, settings: dict) -> str:
    return f"""# GROMACS Execution Blocker Iteration {iteration}

Real MD execution was requested, but the GROMACS backend is unavailable.

```text
{error}
```

Expected command: `{settings.get('gmx_command') or 'gmx'}`

This active-learning pipeline intentionally does not fabricate dry-run MD labels. Install GROMACS or provide a valid command through `--gmx-command`.
"""


def _render_report(summary: dict) -> str:
    lines = [
        "# GROMACS Run Report",
        "",
        f"- GROMACS command: `{summary.get('gmx_command')}`",
        f"- Candidate count: {summary.get('candidate_count')}",
        f"- Replicate job count: {summary.get('job_count')}",
        f"- Succeeded jobs: {summary.get('succeeded_jobs')}",
        f"- Failed jobs: {summary.get('failed_jobs')}",
        f"- Reused completed jobs during resume: {summary.get('resume_reused_jobs', 0)}",
        "",
        "## Jobs",
        "",
    ]
    for job in summary.get("jobs", []):
        lines.append(
            f"- `{job.get('md_job_id', job.get('candidate_id'))}` "
            f"(candidate `{job.get('candidate_id')}` replicate={job.get('replicate_id')}): "
            f"{job.get('status')}; dir=`{job.get('job_dir')}`"
        )
        if job.get("error"):
            lines.append(f"  Error: `{job['error']}`")
    if summary.get("protocol_rejected_jobs"):
        lines.extend(["", "## Protocol Rejections", ""])
        for item in summary.get("protocol_rejected_jobs", []):
            lines.append(f"- `{item.get('candidate_id')}` rejected before execution: {item.get('reason')}")
    return "\n".join(lines) + "\n"


# End of file: Engineering Agent for real GROMACS job execution.
