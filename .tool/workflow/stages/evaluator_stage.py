from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.run_context import RunContext
from project_tool.evaluation.metrics import evaluate_manifest, load_structure_manifest


class EvaluatorStage(WorkflowStage):
    name = "EvaluatorAgent"
    stage_name = "EvaluatorStage"
    next_agent = "ReviewerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        manifest = load_structure_manifest(ctx.run_dir)
        metrics = evaluate_manifest(ctx.run_dir, manifest)
        report = _render_report(metrics)
        metrics_artifact = write_artifact(
            ctx,
            "evaluation.metrics",
            f"artifacts/experiments/iter_{iteration:03d}/metrics.json",
            json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2),
            self.name,
        )
        compatibility_metrics = write_artifact(
            ctx,
            "evaluation.metrics",
            "artifacts/evaluation/metrics.json",
            json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2),
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "evaluation.report",
            f"artifacts/experiments/iter_{iteration:03d}/evaluation_report.md",
            report,
            self.name,
        )
        compatibility_report = write_artifact(
            ctx,
            "evaluation.report",
            "artifacts/evaluation/evaluation_report.md",
            report,
            self.name,
        )
        status = "succeeded" if metrics.invalid_file_count == 0 else "needs_attention"
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "proxy_evaluation",
            f"iteration={iteration} conformers={metrics.conformer_count} invalid={metrics.invalid_file_count} proxy_score={metrics.proxy_score}; no hidden GT score computed.",
        )
        return StageResult(
            status=status,
            summary=f"Evaluated {metrics.conformer_count} structures; invalid_file_count={metrics.invalid_file_count}; proxy_score={metrics.proxy_score}.",
            created_artifacts=[metrics_artifact.path, compatibility_metrics.path, report_artifact.path, compatibility_report.path],
            messages=["Proxy evaluation completed."],
            next_actions=["Run ReviewerAgent or package dry-run submission."],
            metadata={
                "iteration": iteration,
                "invalid_file_count": metrics.invalid_file_count,
                "conformer_count": metrics.conformer_count,
                "proxy_score": metrics.proxy_score,
            },
        )


def _render_report(metrics) -> str:
    lines = [
        "# Proxy Evaluation Report",
        "",
        "This report validates dry-run baseline structures without hidden GT conformations. It is not an official competition score.",
        "",
        "## Summary",
        "",
        f"- Problem count: {metrics.problem_count}",
        f"- Conformer count: {metrics.conformer_count}",
        f"- Invalid file count: {metrics.invalid_file_count}",
        f"- Diversity score: {metrics.diversity_score}",
        f"- Redundancy rate: {metrics.redundancy_rate}",
        f"- CA clash count: {metrics.ca_clash_count}",
        f"- Coordinate range max: {metrics.coordinate_range_max}",
        f"- Proxy score: {metrics.proxy_score}",
        "",
        "## Pairwise CA-RMSD",
        "",
    ]
    for problem_id, values in sorted(metrics.pairwise_ca_rmsd.items()):
        if values:
            avg = sum(values) / len(values)
            lines.append(f"- Problem `{problem_id}`: {len(values)} pairs, mean RMSD {avg:.4f}")
        else:
            lines.append(f"- Problem `{problem_id}`: not applicable")
    lines.extend(["", "## Validation", ""])
    for item in metrics.validations:
        status = "valid" if item.valid else "invalid"
        lines.append(f"- `{item.cif_path}`: {status}, CA={item.ca_count}, chains={item.chain_count}, errors={item.errors}")
    return "\n".join(lines) + "\n"
