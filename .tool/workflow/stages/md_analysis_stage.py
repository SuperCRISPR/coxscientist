from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.md.analysis import analyze_md_jobs


class MDAnalysisStage(WorkflowStage):
    name = "MDAnalysisAgent"
    stage_name = "MDAnalysisStage"
    next_agent = "PhysicalLabelAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Analyze GROMACS outputs into compact MD metrics.

        Inputs:
            ctx: Run context containing MD run summary and protocol bundle.
            input_artifacts: Optional upstream artifact hints.

        Outputs:
            StageResult with analysis summary and physical label files.
        """
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        run_summary_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_run_summary.json"
        protocol_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json"
        if not run_summary_path.exists():
            raise FileNotFoundError(f"missing MD run summary: {run_summary_path}")
        if not protocol_path.exists():
            raise FileNotFoundError(f"missing MD protocol bundle: {protocol_path}")
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        protocol_bundle = json.loads(protocol_path.read_text(encoding="utf-8"))
        analysis_summary = analyze_md_jobs(ctx.run_dir, iteration, run_summary, protocol_bundle, settings)
        summary_artifact = register_artifact(
            ctx,
            "md.analysis_summary",
            f"artifacts/md/iter_{iteration:03d}/md_analysis_summary.json",
            self.name,
        )
        label_artifact = register_artifact(
            ctx,
            "physical_labels",
            analysis_summary["labels_path"],
            self.name,
        )
        quality_artifact = register_artifact(
            ctx,
            "physical_label_quality",
            analysis_summary["label_quality_report"],
            self.name,
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "md_analysis",
            f"iteration={iteration} labels={analysis_summary.get('label_count')} jobs={analysis_summary.get('job_count')}",
        )
        status = "succeeded" if analysis_summary.get("label_count", 0) > 0 else "needs_attention"
        return StageResult(
            status=status,
            summary=f"Analyzed MD jobs and emitted {analysis_summary.get('label_count', 0)} physical labels.",
            created_artifacts=[summary_artifact.path, label_artifact.path, quality_artifact.path],
            messages=["MD-derived physical labels are ready."],
            next_actions=["Run PhysicalLabelAgent."],
            metadata={"iteration": iteration, "label_count": analysis_summary.get("label_count"), "job_count": analysis_summary.get("job_count")},
        )


# End of file: Evaluation Agent for MD trajectory analysis summaries.
