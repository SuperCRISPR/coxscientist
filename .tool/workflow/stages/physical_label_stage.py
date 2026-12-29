from __future__ import annotations

import json

from project_tool.evaluation.trajectory_label_merge import build_physical_label_trajectory_merge
from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact, write_artifact
from project_tool.runtime.core.run_context import RunContext


class PhysicalLabelStage(WorkflowStage):
    name = "PhysicalLabelAgent"
    stage_name = "PhysicalLabelStage"
    next_agent = "ConformationEvidenceAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Summarize MD-derived labels for downstream iteration decisions.

        Inputs:
            ctx: Run context containing `physical_labels.jsonl`.
            input_artifacts: Optional upstream artifact hints.

        Outputs:
            StageResult with a consolidated label summary.
        """
        iteration = int(ctx.load_run_settings().get("current_iteration", 1))
        labels_path = ctx.run_dir / "artifacts" / "physical_labels" / f"iter_{iteration:03d}" / "physical_labels.jsonl"
        if not labels_path.exists():
            raise FileNotFoundError(f"missing physical labels: {labels_path}")
        labels = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        settings = ctx.load_run_settings()
        merge_payload = build_physical_label_trajectory_merge(ctx.run_dir, iteration, settings, physical_labels=labels)
        merged_labels = merge_payload.get("records", labels)
        summary = _summarize_labels(iteration, merged_labels)
        summary["trajectory_merge"] = _compact_merge_summary(merge_payload)
        summary_artifact = write_artifact(
            ctx,
            "physical_labels.summary",
            f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2),
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "physical_labels.report",
            f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.md",
            _render_report(summary),
            self.name,
        )
        merged_label_artifact = register_artifact(
            ctx,
            "physical_labels.merged",
            merge_payload["paths"]["merged_physical_labels"],
            self.name,
        )
        merge_summary_artifact = register_artifact(
            ctx,
            "physical_labels.trajectory_merge",
            merge_payload["paths"]["merge_summary"],
            self.name,
        )
        merge_report_artifact = register_artifact(
            ctx,
            "physical_labels.trajectory_merge_report",
            merge_payload["paths"]["merge_report"],
            self.name,
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "physical_label_summary",
            (
                f"iteration={iteration} labels={summary['label_count']} stable={summary['stable_count']} "
                f"true_trajectory={summary['trajectory_merge']['true_trajectory_merged_label_count']} "
                f"mean_confidence={summary['mean_confidence']}"
            ),
        )
        return StageResult(
            status="succeeded" if merged_labels else "needs_attention",
            summary=f"Summarized {len(merged_labels)} MD-derived physical labels with trajectory merge status {merge_payload.get('merge_status')}.",
            created_artifacts=[
                summary_artifact.path,
                report_artifact.path,
                merged_label_artifact.path,
                merge_summary_artifact.path,
                merge_report_artifact.path,
            ],
            messages=["Physical label summary and trajectory-merged labels are ready for conformation evidence."],
            next_actions=["Run ConformationEvidenceAgent to build cluster/FEL evidence."],
            metadata={"iteration": iteration, **summary},
        )


def _summarize_labels(iteration: int, labels: list[dict]) -> dict:
    """Summarize physical labels after optional trajectory merge.

    Inputs:
        iteration: Active iteration number.
        labels: Physical-label records, preferably trajectory-merged records.
    Outputs:
        Compact physical-label summary.
    """

    confidences = [float(label.get("quality", {}).get("confidence", 0.0)) for label in labels]
    stable = [label for label in labels if label.get("labels", {}).get("stable_after_relaxation")]
    by_candidate: dict[str, list[dict]] = {}
    for label in labels:
        by_candidate.setdefault(str(label.get("candidate_id")), []).append(label)
    candidate_stable = [
        candidate_id
        for candidate_id, candidate_labels in by_candidate.items()
        if sum(1 for label in candidate_labels if label.get("labels", {}).get("stable_after_relaxation")) / max(1, len(candidate_labels)) >= 0.5
    ]
    energy_parsed = [label for label in labels if label.get("labels", {}).get("potential_energy_status") == "parsed"]
    preflight_rejected = [label for label in labels if label.get("labels", {}).get("md_preflight_rejected")]
    true_trajectory = [label for label in labels if label.get("label_source") == "true_trajectory_analysis"]
    mean_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return {
        "schema_version": "physical-label-summary-v1",
        "iteration": iteration,
        "label_count": len(labels),
        "candidate_count": len(by_candidate),
        "stable_count": len(stable),
        "stable_candidate_count": len(candidate_stable),
        "energy_parsed_count": len(energy_parsed),
        "preflight_rejected_count": len(preflight_rejected),
        "mean_confidence": round(mean_confidence, 4),
        "stable_fraction": round(len(stable) / max(1, len(labels)), 4),
        "stable_candidate_fraction": round(len(candidate_stable) / max(1, len(by_candidate)), 4),
        "label_source_counts": _count_by(labels, "label_source"),
        "true_trajectory_label_count": len(true_trajectory),
        "candidate_ids": [label.get("candidate_id") for label in labels],
        "unique_candidate_ids": sorted(by_candidate),
    }


def _render_report(summary: dict) -> str:
    """Render a Markdown report for physical-label summary.

    Inputs:
        summary: Physical-label summary payload.
    Outputs:
        Markdown report text.
    """

    merge = summary.get("trajectory_merge", {})
    return f"""# Physical Label Summary Iteration {summary['iteration']}

- Label count: {summary['label_count']}
- Candidate count: {summary.get('candidate_count', 0)}
- Stable after relaxation: {summary['stable_count']}
- Stable candidates: {summary.get('stable_candidate_count', 0)}
- Energy parsed count: {summary['energy_parsed_count']}
- MD preflight rejected: {summary.get('preflight_rejected_count', 0)}
- Stable fraction: {summary['stable_fraction']}
- Stable candidate fraction: {summary.get('stable_candidate_fraction', 0.0)}
- Mean confidence: {summary['mean_confidence']}
- Label sources: `{json.dumps(summary.get('label_source_counts', {}), sort_keys=True)}`
- Trajectory merge status: `{merge.get('merge_status')}`
- True trajectory merged labels: {merge.get('true_trajectory_merged_label_count', 0)}
- Merged labels path: `{merge.get('merged_physical_labels')}`

These labels are used as simulation-derived physical evidence for the next Agent iteration. They are not hidden competition ground truth.
"""


def _compact_merge_summary(merge_payload: dict) -> dict:
    """Return compact trajectory-merge metadata for the physical summary.

    Inputs:
        merge_payload: Full merge payload returned by the merge helper.
    Outputs:
        Compact summary dictionary.
    """

    return {
        "merge_status": merge_payload.get("merge_status"),
        "trajectory_state_label_count": merge_payload.get("trajectory_state_label_count"),
        "merged_label_count": merge_payload.get("merged_label_count"),
        "true_trajectory_merged_label_count": merge_payload.get("true_trajectory_merged_label_count"),
        "label_source_counts": merge_payload.get("label_source_counts", {}),
        "merged_physical_labels": merge_payload.get("paths", {}).get("merged_physical_labels"),
        "trajectory_state_labels": merge_payload.get("paths", {}).get("trajectory_state_labels"),
    }


def _count_by(records: list[dict], field: str) -> dict:
    """Count records by a top-level field.

    Inputs:
        records: Label records.
        field: Field name to count.
    Outputs:
        Mapping from field values to counts.
    """

    counts: dict[str, int] = {}
    for record in records:
        key = str(record.get(field) or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts


# End of file: Evaluation Agent for consolidating MD-derived physical labels.
