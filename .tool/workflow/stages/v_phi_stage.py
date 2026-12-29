from __future__ import annotations

import json
from pathlib import Path

from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.training.learning_closure import classify_learning_evidence
from project_tool.training.learning_closure import closure_truthfulness
from project_tool.training.learning_closure import proxy_or_unavailable_learning
from project_tool.training.rerank_policy import policy_provenance
from project_tool.training.local_training_contracts import validate_local_v_phi_model
from project_tool.training.v_phi import build_v_phi_artifacts, render_v_phi_report
from project_tool.workflow.base import StageResult, WorkflowStage


class VPhiPotentialStage(WorkflowStage):
    """Build V_phi workflow-policy data and status artifacts.

    Args:
        None. The stage reads the active run context.

    Returns:
        StageResult with V_phi manifest/report artifacts.
    """

    name = "VPhiPotentialAgent"
    stage_name = "VPhiPotentialStage"
    next_agent = "ConvergenceAnalysisAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Create V_phi workflow-policy artifacts for the active iteration.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            StageResult summarizing V_phi status.
        """

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        resume_enabled = bool(settings.get("resume_from_interrupted_iteration")) and int(settings.get("resume_iteration", 0) or 0) == iteration
        if resume_enabled:
            reused = _reuse_existing_v_phi_manifest(ctx, iteration, self.name)
            if reused:
                return reused
        manifest = build_v_phi_artifacts(ctx.run_dir, iteration, settings)
        manifest_artifact = register_artifact(ctx, "v_phi.manifest", manifest["manifest_path"], self.name)
        report_artifact = register_artifact(ctx, "v_phi.report", manifest["report_path"], self.name)
        if manifest.get("status") == "trained_and_available":
            ctx.update_run_settings(
                v_phi_model_path=manifest.get("model_path"),
                v_phi_model_sha256=manifest.get("model_sha256"),
                boltz_use_potentials=bool(settings.get("boltz_use_potentials", False)),
                last_v_phi_status=manifest.get("status"),
            )
        else:
            ctx.update_run_settings(last_v_phi_status=manifest.get("status"))
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "v_phi_status",
            f"iteration={iteration} status={manifest.get('status')} examples={manifest.get('training_example_count')}",
        )
        learning_artifact_path = _merge_v_phi_learning_update(ctx, iteration, manifest)
        status = manifest.get("status", "not_enabled")
        if status in {"trained_and_available", "not_enabled"}:
            stage_status = "succeeded"
        elif str(status).startswith("enabled_untrained"):
            stage_status = "needs_attention"
        else:
            stage_status = "needs_attention"
        return StageResult(
            status=stage_status,
        summary=f"V_phi workflow policy status is {manifest.get('status')} for iteration {iteration}.",
            created_artifacts=[path for path in [manifest_artifact.path, report_artifact.path, learning_artifact_path] if path],
            messages=["V_phi policy artifacts are ready for strategy revision."],
            next_actions=["Run ConvergenceAnalysisAgent and StrategyRevisionAgent."],
            metadata={"iteration": iteration, "v_phi": manifest},
        )


def _reuse_existing_v_phi_manifest(ctx: RunContext, iteration: int, agent_name: str) -> StageResult | None:
    """Reuse completed V_phi artifacts during interrupted-run resume.

    Args:
        ctx: Active run context.
        iteration: Interrupted iteration number.
        agent_name: Stage name used for artifact registration.

    Returns:
        StageResult when reusable V_phi artifacts exist, otherwise None.
    """

    manifest_path = ctx.run_dir / f"artifacts/v_phi/iter_{iteration:03d}/v_phi_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not _v_phi_manifest_is_reusable(manifest):
        return None
    manifest_artifact = register_artifact(ctx, "v_phi.manifest", f"artifacts/v_phi/iter_{iteration:03d}/v_phi_manifest.json", agent_name)
    report_path = ctx.run_dir / f"artifacts/v_phi/iter_{iteration:03d}/v_phi_report.md"
    if report_path.exists():
        report_artifact = register_artifact(ctx, "v_phi.report", f"artifacts/v_phi/iter_{iteration:03d}/v_phi_report.md", agent_name)
    else:
        report_artifact = write_artifact(
            ctx,
            "v_phi.report",
            f"artifacts/v_phi/iter_{iteration:03d}/v_phi_report.md",
            render_v_phi_report(manifest),
            agent_name,
        )
    if manifest.get("status") == "trained_and_available":
        ctx.update_run_settings(
            v_phi_model_path=manifest.get("model_path"),
            v_phi_model_sha256=manifest.get("model_sha256"),
            last_v_phi_status=manifest.get("status"),
        )
    else:
        ctx.update_run_settings(last_v_phi_status=manifest.get("status"))
    append_agent_log(
        ctx.agent_log_path,
        agent_name,
        "v_phi_resume_reuse",
        f"iteration={iteration} status={manifest.get('status')} examples={manifest.get('training_example_count')}",
    )
    return StageResult(
        status="succeeded",
        summary=f"Reused existing V_phi manifest during resume; status={manifest.get('status')}.",
        created_artifacts=[manifest_artifact.path, report_artifact.path],
        messages=["V_phi artifacts were already available for this interrupted iteration."],
        next_actions=["Run ConvergenceAnalysisAgent and StrategyRevisionAgent."],
        metadata={"iteration": iteration, "v_phi": manifest, "resume_reused_existing_manifest": True},
    )


def _v_phi_manifest_is_reusable(manifest: dict) -> bool:
    """Return whether a V_phi manifest can be reused without retraining.

    Args:
        manifest: Existing V_phi manifest payload.

    Returns:
        True when the manifest either has no trainable work or has a valid model.
    """

    status = manifest.get("status")
    if status in {"not_enabled", "enabled_untrained_training_data_ready", "enabled_untrained_no_labels"}:
        return True
    if status != "trained_and_available":
        return False
    model_path = manifest.get("model_path")
    validation = validate_local_v_phi_model(model_path, expected_sha256=manifest.get("model_sha256"))
    return bool(validation.get("valid"))


def _merge_v_phi_learning_update(ctx: RunContext, iteration: int, manifest: dict) -> str:
    """Merge V_phi and rerank-policy provenance into the learning update manifest.

    Args:
        ctx: Active run context.
        iteration: Current iteration.
        manifest: V_phi manifest.

    Returns:
        Relative artifact path for the learning update manifest.
    """

    relative_path = f"artifacts/learning/iter_{iteration:03d}/learning_update_manifest.json"
    path = ctx.run_dir / relative_path
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        settings = ctx.load_run_settings()
        payload = {
            "schema_version": "learning-update-manifest-v1",
            "iteration": iteration,
            "mode": "md_traj_review" if bool(settings.get("md_traj_review_mode")) else "active_learning",
            "learning_closure_status": "learning_not_closed",
            "blockers": [],
        }
    learning_evidence = _v_phi_learning_evidence(manifest)
    real_signal = learning_evidence.get("has_md_physical_signal")
    payload["learning_evidence_class"] = learning_evidence.get("learning_evidence_class")
    payload["learning_evidence"] = learning_evidence
    payload["v_phi_real_physical_learning_signal"] = real_signal
    if manifest.get("status") == "trained_and_available" and manifest.get("model_path") and real_signal:
        payload["v_phi_model_path"] = manifest.get("model_path")
        payload["v_phi_model_sha256"] = manifest.get("model_sha256")
        if payload.get("learning_closure_status") == "learning_not_closed":
            payload["learning_closure_status"] = "closed_by_v_phi"
    elif manifest.get("status") == "trained_and_available" and manifest.get("model_path"):
        _append_unique_blocker(payload, "V_phi model was trained without MD/trajectory/historical physical labels")
    payload["v_phi_status"] = manifest.get("status")
    payload["v_phi_training_example_count"] = manifest.get("training_example_count")
    payload["v_phi_backend_contract"] = (manifest.get("generation_hook") or {}).get("backend_contract")
    _merge_rerank_policy_payload(ctx, payload, manifest)
    _refresh_learning_closure(payload)
    payload["learning_closure_truthfulness"] = closure_truthfulness(
        str(payload.get("learning_closure_status") or "learning_not_closed"),
        payload.get("learning_evidence", {}),
    )
    artifact = write_artifact(
        ctx,
        "learning.update_manifest",
        relative_path,
        json.dumps(payload, ensure_ascii=False, indent=2),
        "VPhiPotentialAgent",
    )
    ctx.update_run_settings(
        learning_update_manifest=artifact.path,
        learning_closure_status=payload.get("learning_closure_status"),
    )
    return artifact.path


def _v_phi_has_real_learning_signal(manifest: dict) -> bool:
    """Return whether V_phi training used real MD/physical labels.

    Args:
        manifest: V_phi manifest payload.

    Returns:
        True when the manifest records at least one physical or historical label.
    """

    label_source = manifest.get("label_source", {}) if isinstance(manifest.get("label_source"), dict) else {}
    return int(label_source.get("physical_label_count") or 0) > 0


def _v_phi_learning_evidence(manifest: dict) -> dict:
    """Classify learning evidence from V_phi label-source metadata.

    Args:
        manifest: V_phi manifest payload.

    Returns:
        Learning-evidence classification payload.
    """

    label_source = manifest.get("label_source", {}) if isinstance(manifest.get("label_source"), dict) else {}
    source_counts = label_source.get("label_source_counts", {}) if isinstance(label_source.get("label_source_counts"), dict) else {}
    return classify_learning_evidence(
        label_sources=list(source_counts.keys()),
        source_counts=source_counts,
        record_count=manifest.get("training_example_count"),
        physical_label_count=label_source.get("physical_label_count"),
        true_trajectory_label_count=label_source.get("true_trajectory_label_count"),
    )


def _merge_rerank_policy_payload(ctx: RunContext, payload: dict, manifest: dict) -> None:
    """Merge rerank-policy provenance into a learning-update payload.

    Args:
        ctx: Active run context.
        payload: Mutable learning-update payload.
        manifest: V_phi manifest containing rerank policy summary.

    Returns:
        None.
    """

    rerank_summary = manifest.get("rerank_policy") or {}
    policy_path = rerank_summary.get("policy_path")
    if not policy_path:
        payload["rerank_policy"] = {
            "rerank_policy_status": "policy_unavailable",
            "unavailable_reason": "v_phi_manifest did not record a rerank policy path",
        }
        _append_unique_blocker(payload, "rerank policy path missing from v_phi_manifest")
        return
    policy_payload, unavailable_reason = _load_rerank_policy(ctx, str(policy_path))
    if not policy_payload:
        payload["rerank_policy"] = {
            "rerank_policy_path": str(policy_path),
            "rerank_policy_status": "policy_unavailable",
            "unavailable_reason": unavailable_reason,
        }
        _append_unique_blocker(payload, unavailable_reason)
        return
    provenance = policy_provenance(str(policy_path), policy_payload)
    payload["rerank_policy"] = provenance
    payload["rerank_policy_path"] = provenance.get("rerank_policy_path")
    payload["rerank_policy_status"] = provenance.get("rerank_policy_status")
    payload["rerank_policy_rule_count"] = provenance.get("rerank_policy_rule_count")
    policy_evidence = classify_learning_evidence(
        label_sources=provenance.get("policy_label_sources", []),
        record_count=provenance.get("policy_label_record_count"),
    )
    payload["rerank_policy_learning_evidence"] = policy_evidence
    if provenance.get("rerank_policy_status") == "policy_available" and not proxy_or_unavailable_learning(
        policy_evidence.get("learning_evidence_class")
    ):
        payload["rerank_policy_available"] = True
    else:
        payload["rerank_policy_available"] = False
        _append_unique_blocker(
            payload,
            provenance.get("unavailable_reason")
            or (
                "rerank policy has only proxy/unavailable evidence"
                if proxy_or_unavailable_learning(policy_evidence.get("learning_evidence_class"))
                else "rerank policy is unavailable"
            ),
        )


def _load_rerank_policy(ctx: RunContext, relative_path: str) -> tuple[dict | None, str | None]:
    """Load a run-relative rerank policy artifact.

    Args:
        ctx: Active run context.
        relative_path: Run-relative policy path.

    Returns:
        Tuple of policy payload and unavailable reason.
    """

    path = ctx.run_dir / relative_path
    if not path.exists():
        return None, f"rerank policy artifact does not exist: {relative_path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"failed to parse rerank policy artifact {relative_path}: {type(exc).__name__}: {exc}"
    return payload, None


def _refresh_learning_closure(payload: dict) -> None:
    """Refresh learning closure status from adapter, V_phi, and rerank policy.

    Args:
        payload: Mutable learning-update payload.

    Returns:
        None.
    """

    if proxy_or_unavailable_learning(payload.get("learning_evidence_class")):
        payload["learning_closure_status"] = "learning_not_closed"
    elif payload.get("adapter_checkpoint_path"):
        payload["learning_closure_status"] = "closed_by_adapter"
    elif _v_phi_direct_backend_consumption_available(payload):
        payload["learning_closure_status"] = "closed_by_v_phi"
    elif payload.get("rerank_policy_available") and int(payload.get("rerank_policy_rule_count") or 0) > 0:
        payload["learning_closure_status"] = "policy_available"
    else:
        payload["learning_closure_status"] = "learning_not_closed"


def _append_unique_blocker(payload: dict, blocker: str | None) -> None:
    """Append a blocker once to a learning-update payload.

    Args:
        payload: Mutable learning-update payload.
        blocker: Blocker text.

    Returns:
        None.
    """

    if not blocker:
        return
    blockers = list(payload.get("blockers") or [])
    if blocker not in blockers:
        blockers.append(blocker)
    payload["blockers"] = blockers


def _v_phi_direct_backend_consumption_available(payload: dict) -> bool:
    """Return whether a learning update has direct Boltz-side V_phi use.

    Args:
        payload: Learning-update payload.

    Returns:
        True only when the recorded backend contract says the custom V_phi model
        file was consumed by Boltz itself.
    """

    contract = payload.get("v_phi_backend_contract") if isinstance(payload.get("v_phi_backend_contract"), dict) else {}
    return bool(payload.get("v_phi_model_path") and contract.get("custom_v_phi_model_file_consumed_by_boltz"))


# End of file: workflow stage for V_phi workflow-policy artifacts and status.
