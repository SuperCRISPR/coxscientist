from __future__ import annotations

import json

from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.training.dataset import build_training_dataset, render_dataset_report
from project_tool.workflow.base import StageResult, WorkflowStage


class DatasetBuilderStage(WorkflowStage):
    """Build train/validation manifests for Boltz adaptation."""

    name = "DatasetBuilderAgent"
    stage_name = "DatasetBuilderStage"
    next_agent = "BoltzFineTuneAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Build dataset artifacts for the current iteration."""

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        dataset = build_training_dataset(ctx.run_dir, iteration, settings)
        dataset_artifact = write_artifact(
            ctx,
            "training.dataset_manifest",
            f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json",
            json.dumps(dataset, ensure_ascii=False, indent=2),
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "training.dataset_report",
            f"artifacts/training/iter_{iteration:03d}/dataset_report.md",
            render_dataset_report(dataset),
            self.name,
        )
        status = "needs_attention" if dataset.get("record_count", 0) == 0 else "succeeded"
        return StageResult(
            status=status,
            summary=f"Built Boltz adaptation dataset for iteration {iteration} with {dataset.get('record_count', 0)} records.",
            created_artifacts=[dataset_artifact.path, report_artifact.path],
            messages=["Boltz adaptation dataset is ready."],
            next_actions=["Run BoltzFineTuneAgent."],
            metadata={
                "iteration": iteration,
                "record_count": dataset.get("record_count", 0),
                "train_count": dataset.get("train_count", 0),
                "validation_count": dataset.get("validation_count", 0),
            },
        )


# End of file: workflow stage for train/validation dataset construction.
