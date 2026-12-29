from __future__ import annotations

import json
from pathlib import Path

from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.training.boltz_adapter import build_adapter_training_summary
from project_tool.training.boltz_adapter import inspect_boltz_checkpoint_usage
from project_tool.training.boltz_adapter import prepare_or_run_boltz_adaptation, render_adaptation_report
from project_tool.training.boltz_adapter import validate_adapter_checkpoint
from project_tool.training.learning_closure import classify_dataset_learning_evidence, closure_truthfulness
from project_tool.workflow.base import StageResult, WorkflowStage


class BoltzFineTuneStage(WorkflowStage):
    """Prepare or run guarded Boltz-2 adaptation with explicit artifact contract."""

    name = "BoltzFineTuneAgent"
    stage_name = "BoltzFineTuneStage"
    next_agent = "VPhiPotentialAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Run the Boltz adaptation boundary for the current iteration."""

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        resume_enabled = bool(settings.get("resume_from_interrupted_iteration")) and int(settings.get("resume_iteration", 0) or 0) == iteration
        if resume_enabled:
            reused = _reuse_existing_manifest(ctx, iteration, self.name)
            if reused:
                return reused
        dataset_path = ctx.run_dir / f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json"
        if not dataset_path.exists():
            raise FileNotFoundError(f"missing training dataset manifest: {dataset_path}")
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        manifest = prepare_or_run_boltz_adaptation(ctx.run_dir, iteration, settings, dataset)
        summary = build_adapter_training_summary(manifest, dataset, settings)
        manifest_artifact = write_artifact(
            ctx,
            "training.boltz_adaptation_manifest",
            f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "training.boltz_adaptation_report",
            f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_report.md",
            render_adaptation_report(manifest),
            self.name,
        )
        summary_artifact = write_artifact(
            ctx,
            "training.adapter_training_summary",
            f"artifacts/training/iter_{iteration:03d}/adapter_training_summary.json",
            json.dumps(summary, ensure_ascii=False, indent=2),
            self.name,
        )
        status = manifest.get("status", "prepared")
        stage_status = "succeeded" if status in {"succeeded", "skipped", "prepared"} else "needs_attention"
        checkpoint_contract = summary.get("next_generation_contract", {})
        checkpoint_validation = summary.get("validation", {}).get("checkpoint_validation", {})
        closure_eligible = _adapter_closure_eligible(summary, status)
        if closure_eligible:
            ctx.update_run_settings(
                boltz_adapter_checkpoint_path=checkpoint_contract.get("set_boltz_adapter_checkpoint_path"),
                boltz_adapter_checkpoint_sha256=checkpoint_contract.get("set_boltz_adapter_checkpoint_sha256"),
                boltz_adapter_checkpoint_validation=checkpoint_validation,
                boltz_local_adapter_policy_path=checkpoint_contract.get("set_boltz_local_adapter_policy_path"),
                boltz_local_adapter_policy_sha256=checkpoint_contract.get("set_boltz_local_adapter_policy_sha256"),
                boltz_checkpoint_path=checkpoint_contract.get("set_boltz_checkpoint_path"),
                boltz_checkpoint_sha256=checkpoint_contract.get("set_boltz_checkpoint_sha256"),
                boltz_predict_checkpoint_arg_allowed=checkpoint_contract.get("boltz_predict_checkpoint_arg_allowed"),
                boltz_adapter_direct_predict_compatible=checkpoint_contract.get("direct_boltz_predict_checkpoint_compatible"),
                boltz_adapter_native_checkpoint=checkpoint_contract.get("native_boltz_checkpoint"),
                last_boltz_adaptation_status=status,
            )
        else:
            ctx.update_run_settings(
                last_boltz_adaptation_status=status,
                boltz_adapter_checkpoint_validation=checkpoint_validation,
            )
        learning_artifact = _write_learning_update(ctx, iteration, manifest, dataset, summary, status, settings)
        return StageResult(
            status=stage_status,
            summary=f"Boltz adaptation stage finished with status={status}.",
            created_artifacts=[path for path in [manifest_artifact.path, report_artifact.path, summary_artifact.path, learning_artifact] if path],
            messages=["Boltz adaptation manifest is ready for V_phi and convergence analysis."],
            next_actions=["Run VPhiPotentialAgent, ConvergenceAnalysisAgent, and StrategyRevisionAgent."],
            metadata={
                "iteration": iteration,
                "adaptation_status": status,
                "blockers": summary.get("blockers", manifest.get("blockers", [])),
                "adapter_training_summary": summary,
                "adapter_closure_eligible": closure_eligible,
            },
        )


def _reuse_existing_manifest(ctx: RunContext, iteration: int, agent_name: str) -> StageResult | None:
    """Reuse completed Boltz adaptation artifacts during interrupted resume.

    Args:
        ctx: Active run context.
        iteration: Interrupted iteration number.
        agent_name: Stage name used for artifact registration.

    Returns:
        StageResult when reusable artifacts exist, otherwise None.
    """

    manifest_path = ctx.run_dir / f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not _manifest_is_reusable(manifest):
        return None
    manifest_artifact = register_artifact(
        ctx,
        "training.boltz_adaptation_manifest",
        f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json",
        agent_name,
    )
    report_path = ctx.run_dir / f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_report.md"
    if report_path.exists():
        report_artifact = register_artifact(
            ctx,
            "training.boltz_adaptation_report",
            f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_report.md",
            agent_name,
        )
    else:
        report_artifact = write_artifact(
            ctx,
            "training.boltz_adaptation_report",
            f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_report.md",
            render_adaptation_report(manifest),
            agent_name,
        )
    summary_path = ctx.run_dir / f"artifacts/training/iter_{iteration:03d}/adapter_training_summary.json"
    if summary_path.exists():
        summary_artifact = register_artifact(
            ctx,
            "training.adapter_training_summary",
            f"artifacts/training/iter_{iteration:03d}/adapter_training_summary.json",
            agent_name,
        )
    else:
        summary_artifact = None
    status = manifest.get("status", "prepared")
    validation = validate_adapter_checkpoint(
        manifest.get("checkpoint_path"),
        expected_sha256=manifest.get("checkpoint_sha256"),
        run_dir=ctx.run_dir,
    )
    if status == "succeeded" and validation.get("valid"):
        checkpoint_path = validation.get("run_relative_path") or validation.get("resolved_path")
        usage = inspect_boltz_checkpoint_usage(
            checkpoint_path,
            expected_sha256=validation.get("sha256"),
            run_dir=ctx.run_dir,
        )
        ctx.update_run_settings(
            boltz_adapter_checkpoint_path=checkpoint_path,
            boltz_adapter_checkpoint_sha256=validation.get("sha256"),
            boltz_adapter_checkpoint_validation=validation,
            boltz_local_adapter_policy_path=checkpoint_path if usage.get("workflow_local_adapter_checkpoint") else None,
            boltz_local_adapter_policy_sha256=validation.get("sha256") if usage.get("workflow_local_adapter_checkpoint") else None,
            boltz_checkpoint_path=checkpoint_path if usage.get("boltz_predict_checkpoint_arg_allowed") else None,
            boltz_checkpoint_sha256=validation.get("sha256") if usage.get("boltz_predict_checkpoint_arg_allowed") else None,
            boltz_predict_checkpoint_arg_allowed=usage.get("boltz_predict_checkpoint_arg_allowed"),
            boltz_adapter_direct_predict_compatible=usage.get("direct_boltz_predict_checkpoint_compatible"),
            boltz_adapter_native_checkpoint=usage.get("native_boltz_checkpoint"),
            last_boltz_adaptation_status=status,
        )
    else:
        ctx.update_run_settings(last_boltz_adaptation_status=status, boltz_adapter_checkpoint_validation=validation)
    return StageResult(
        status="succeeded",
        summary=f"Reused existing Boltz adaptation manifest during resume; status={status}.",
        created_artifacts=[path for path in [manifest_artifact.path, report_artifact.path, summary_artifact.path if summary_artifact else None] if path],
        messages=["Boltz adaptation was already completed or skipped for this interrupted iteration."],
        next_actions=["Run VPhiPotentialAgent, ConvergenceAnalysisAgent, and StrategyRevisionAgent."],
        metadata={"iteration": iteration, "adaptation_status": status, "resume_reused_existing_manifest": True},
    )


def _manifest_is_reusable(manifest: dict) -> bool:
    """Return whether a prior adaptation manifest can be reused safely.

    Args:
        manifest: Existing adaptation manifest.

    Returns:
        True when no expensive training rerun is required.
    """

    status = manifest.get("status")
    if status in {"skipped", "prepared"}:
        return True
    if status != "succeeded":
        return False
    checkpoint = manifest.get("checkpoint_path")
    run_dir = Path(str(manifest["run_dir"])) if manifest.get("run_dir") else None
    return bool(validate_adapter_checkpoint(checkpoint, manifest.get("checkpoint_sha256"), run_dir=run_dir).get("valid"))


def _write_learning_update(ctx: RunContext, iteration: int, manifest: dict, dataset: dict, summary: dict, status: str, settings: dict) -> str:
    """Write learning-update provenance for adapter training.

    Args:
        ctx: Active run context.
        iteration: Current iteration.
        manifest: Boltz adaptation manifest.
        dataset: Dataset manifest.
        summary: Adapter training summary manifest.
        status: Adaptation status.
        settings: Run settings used by this stage.

    Returns:
        Relative artifact path.
    """

    checkpoint_contract = summary.get("next_generation_contract", {})
    checkpoint_validation = summary.get("validation", {}).get("checkpoint_validation", {})
    failure_diagnostics = summary.get("failure_diagnostics", {})
    adapter_checkpoint_path = checkpoint_contract.get("set_boltz_adapter_checkpoint_path")
    adapter_checkpoint_sha256 = checkpoint_contract.get("set_boltz_adapter_checkpoint_sha256")
    adapter_closure_eligible = _adapter_closure_eligible(summary, status)
    mode = "md_traj_review" if bool(settings.get("md_traj_review_mode")) else "active_learning"
    physical_summary = dataset.get("physical_summary", {}) if isinstance(dataset.get("physical_summary"), dict) else {}
    learning_signal = summary.get("inputs", {}).get("physical_learning_signal", {})
    learning_evidence = classify_dataset_learning_evidence(dataset, learning_signal)
    closure = "closed_by_adapter" if adapter_closure_eligible and learning_evidence.get("has_md_physical_signal") else "learning_not_closed"
    truthfulness = closure_truthfulness(closure, learning_evidence)
    payload = {
        "schema_version": "learning-update-manifest-v1",
        "iteration": iteration,
        "mode": mode,
        "learning_closure_status": closure,
        "learning_evidence_class": learning_evidence.get("learning_evidence_class"),
        "learning_evidence": learning_evidence,
        "learning_closure_truthfulness": truthfulness,
        "dataset_mode": dataset.get("dataset_mode"),
        "record_count": dataset.get("record_count"),
        "source_iterations": dataset.get("source_iterations", []),
        "label_sources": dataset.get("label_sources", []),
        "dataset_label_sources": dataset.get("label_sources", []),
        "dataset_real_physical_learning_signal": bool(learning_signal.get("has_real_learning_signal")),
        "dataset_real_record_count": learning_signal.get("real_record_count"),
        "dataset_label_source_counts": learning_signal.get("source_counts", {}),
        "physical_label_count": learning_signal.get("physical_label_count", physical_summary.get("label_count", 0)),
        "true_trajectory_label_count": learning_signal.get("true_trajectory_label_count", physical_summary.get("true_trajectory_label_count", 0)),
        "md_physical_label_count": int(learning_signal.get("source_counts", {}).get("md_physical_label", 0) or 0),
        "adapter_status": status,
        "adapter_checkpoint_path": adapter_checkpoint_path,
        "adapter_checkpoint_sha256": adapter_checkpoint_sha256,
        "boltz_local_adapter_policy_path": checkpoint_contract.get("set_boltz_local_adapter_policy_path"),
        "boltz_local_adapter_policy_sha256": checkpoint_contract.get("set_boltz_local_adapter_policy_sha256"),
        "boltz_checkpoint_path": checkpoint_contract.get("set_boltz_checkpoint_path"),
        "boltz_checkpoint_sha256": checkpoint_contract.get("set_boltz_checkpoint_sha256"),
        "boltz_predict_checkpoint_arg_allowed": checkpoint_contract.get("boltz_predict_checkpoint_arg_allowed"),
        "adapter_direct_boltz_predict_checkpoint_compatible": checkpoint_contract.get("direct_boltz_predict_checkpoint_compatible"),
        "adapter_native_boltz_checkpoint": checkpoint_contract.get("native_boltz_checkpoint"),
        "workflow_local_adapter_checkpoint": checkpoint_contract.get("workflow_local_adapter_checkpoint"),
        "adapter_checkpoint_validation": checkpoint_validation,
        "adapter_artifact_contract": checkpoint_contract.get("adapter_artifact_contract", {}),
        "adapter_training_summary_path": f"artifacts/training/iter_{iteration:03d}/adapter_training_summary.json",
        "adapter_training_closure_eligible": adapter_closure_eligible,
        "adapter_training_validation": summary.get("validation", {}),
        "adapter_failure_diagnostics": failure_diagnostics,
        "anti_overclaim": summary.get("anti_overclaim", {}),
        "blockers": summary.get("blockers", manifest.get("blockers", [])),
    }
    artifact = write_artifact(
        ctx,
        "learning.update_manifest",
        f"artifacts/learning/iter_{iteration:03d}/learning_update_manifest.json",
        json.dumps(payload, ensure_ascii=False, indent=2),
        "BoltzFineTuneAgent",
    )
    ctx.update_run_settings(
        learning_update_manifest=artifact.path,
        learning_closure_status=closure,
    )
    return artifact.path


def _adapter_closure_eligible(summary: dict, status: str) -> bool:
    """Return whether adapter training may close the learning loop.

    Args:
        summary: Adapter training summary artifact payload.
        status: Raw adapter stage status.

    Returns:
        True only for successful, validated, non-blocked adapter training.
    """

    failure_diagnostics = summary.get("failure_diagnostics", {})
    validation = summary.get("validation", {})
    checkpoint_validation = validation.get("checkpoint_validation", {})
    return bool(
        status == "succeeded"
        and summary.get("closure_eligible")
        and checkpoint_validation.get("valid")
        and not failure_diagnostics.get("closure_blocked")
    )


# End of file: workflow stage for guarded Boltz-2 adaptation.
