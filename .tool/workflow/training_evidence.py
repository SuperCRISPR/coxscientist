from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from project_tool.runtime.core.run_context import RunContext
from project_tool.training.learning_closure import classify_dataset_learning_evidence, closure_truthfulness
from project_tool.training.boltz_adapter import validate_adapter_checkpoint
from project_tool.training.local_training_contracts import validate_local_v_phi_model


def collect_current_training_evidence(ctx: RunContext) -> dict[str, Any]:
    """Collect deterministic training evidence for the active workflow iteration.

    Args:
        ctx: Active run context containing settings and artifact paths.

    Returns:
        Serializable evidence payload used by review and reporting stages.
    """

    settings = ctx.load_run_settings()
    iteration = int(settings.get("current_iteration") or settings.get("iterations") or 1)
    evidence = collect_training_evidence_for_iteration(ctx, iteration)
    evidence["current_iteration"] = iteration
    evidence["md_traj_review_mode"] = bool(settings.get("md_traj_review_mode"))
    return evidence


def collect_training_evidence_for_iteration(ctx: RunContext, iteration: int) -> dict[str, Any]:
    """Collect training evidence for a specific iteration.

    Args:
        ctx: Active run context.
        iteration: Iteration number to inspect.

    Returns:
        Evidence payload with artifact paths, statuses, validations, and blockers.
    """

    paths = _training_paths(iteration)
    dataset = _read_json(ctx.run_dir / paths["dataset_manifest"])
    adapter_manifest = _read_json(ctx.run_dir / paths["adapter_manifest"])
    adapter_summary = _read_json(ctx.run_dir / paths["adapter_summary"])
    v_phi_manifest = _read_json(ctx.run_dir / paths["v_phi_manifest"])
    learning_update = _read_json(ctx.run_dir / paths["learning_update"])
    metrics = _read_json(ctx.run_dir / paths["metrics"])
    adapter_evidence = _adapter_evidence(ctx, adapter_manifest, adapter_summary, paths)
    v_phi_evidence = _v_phi_evidence(v_phi_manifest, paths)
    learning_evidence = _learning_evidence(learning_update, metrics, paths)
    dataset_learning_evidence = _dataset_learning_evidence(dataset, learning_update)
    closure_truth = closure_truthfulness(learning_evidence["closure_status"], dataset_learning_evidence)
    training_confirmed = bool(
        adapter_evidence["trained_and_valid"]
        or v_phi_evidence["trained_and_valid"]
        or learning_evidence["closure_status"] in {"closed_by_adapter", "closed_by_v_phi", "policy_available"}
    )
    blockers = [
        *adapter_evidence.get("blockers", []),
        *v_phi_evidence.get("blockers", []),
        *learning_evidence.get("blockers", []),
    ]
    return {
        "schema_version": "training-evidence-v1",
        "iteration": iteration,
        "artifact_paths": paths,
        "dataset": {
            "exists": bool(dataset),
            "record_count": dataset.get("record_count"),
            "train_count": dataset.get("train_count"),
            "validation_count": dataset.get("validation_count"),
            "dataset_mode": dataset.get("dataset_mode"),
            "label_sources": dataset.get("label_sources", []),
            "label_source_counts": dataset.get("label_source_counts", {}),
            "learning_evidence_class": dataset_learning_evidence.get("learning_evidence_class"),
            "learning_evidence": dataset_learning_evidence,
        },
        "adapter": adapter_evidence,
        "v_phi": v_phi_evidence,
        "learning_update": learning_evidence,
        "training_confirmed": training_confirmed,
        "reporting_truthfulness": {
            "may_claim_adapter_training_success": bool(adapter_evidence["trained_and_valid"]),
            "may_claim_v_phi_training_success": bool(v_phi_evidence["trained_and_valid"]),
            "may_claim_learning_closed": bool(closure_truth.get("may_claim_learning_closed")),
            "may_claim_trajectory_derived_learning_closure": bool(
                closure_truth.get("may_claim_trajectory_derived_learning_closure")
            ),
            "must_not_claim_proxy_as_trajectory_derived": bool(closure_truth.get("must_not_claim_proxy_as_trajectory_derived")),
            "must_report_blockers": blockers,
            "native_boltz_checkpoint": bool(adapter_manifest.get("native_boltz_checkpoint", False)),
            "native_boltz_potential": bool(v_phi_manifest.get("native_boltz_potential", False)),
            "learning_closure_truthfulness": closure_truth,
        },
    }


def render_training_evidence_report(evidence: dict[str, Any]) -> str:
    """Render training evidence as markdown for review and reporting.

    Args:
        evidence: Payload returned by `collect_current_training_evidence()`.

    Returns:
        Markdown section that can be appended to review/report artifacts.
    """

    adapter = evidence.get("adapter", {})
    v_phi = evidence.get("v_phi", {})
    learning = evidence.get("learning_update", {})
    dataset = evidence.get("dataset", {})
    truth = evidence.get("reporting_truthfulness", {})
    blockers = truth.get("must_report_blockers") or []
    lines = [
        "## Deterministic Training Evidence",
        "",
        f"- Iteration: `{evidence.get('iteration')}`",
        f"- MD review mode: `{evidence.get('md_traj_review_mode')}`",
        f"- Training confirmed: `{evidence.get('training_confirmed')}`",
        f"- Dataset records: `{dataset.get('record_count')}`; train/validation: `{dataset.get('train_count')}` / `{dataset.get('validation_count')}`",
        f"- Dataset mode: `{dataset.get('dataset_mode')}`",
        f"- Label sources: `{', '.join(dataset.get('label_sources') or []) or 'none'}`",
        f"- Learning evidence class: `{dataset.get('learning_evidence_class')}`",
        f"- Boltz adapter status: `{adapter.get('status')}`",
        f"- Boltz adapter command status: `{adapter.get('command_status')}`; returncode: `{adapter.get('returncode')}`",
        f"- Boltz adapter checkpoint valid: `{adapter.get('checkpoint_valid')}`",
        f"- Boltz adapter checkpoint: `{adapter.get('checkpoint_path')}`",
        f"- V_phi status: `{v_phi.get('status')}`",
        f"- V_phi command status: `{v_phi.get('command_status')}`; returncode: `{v_phi.get('returncode')}`",
        f"- V_phi model valid: `{v_phi.get('model_valid')}`",
        f"- V_phi model: `{v_phi.get('model_path')}`",
        f"- V_phi training examples: `{v_phi.get('training_example_count')}`",
        f"- Learning closure status: `{learning.get('closure_status')}`",
        f"- Rerank policy status: `{learning.get('rerank_policy_status')}`; rules: `{learning.get('rerank_policy_rule_count')}`",
        f"- May claim adapter training success: `{truth.get('may_claim_adapter_training_success')}`",
        f"- May claim V_phi training success: `{truth.get('may_claim_v_phi_training_success')}`",
        f"- May claim learning closure: `{truth.get('may_claim_learning_closed')}`",
        f"- May claim trajectory-derived learning closure: `{truth.get('may_claim_trajectory_derived_learning_closure')}`",
        f"- Native Boltz checkpoint: `{truth.get('native_boltz_checkpoint')}`",
        f"- Native Boltz potential: `{truth.get('native_boltz_potential')}`",
        f"- Blockers: `{'; '.join(blockers) if blockers else 'none'}`",
        "",
        "This section is generated from artifact files and validation checks, not from LLM interpretation.",
    ]
    return "\n".join(lines) + "\n"


def _training_paths(iteration: int) -> dict[str, str]:
    """Return standard training artifact paths for an iteration.

    Args:
        iteration: Iteration number.

    Returns:
        Mapping of artifact names to run-relative paths.
    """

    return {
        "dataset_manifest": f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json",
        "adapter_manifest": f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json",
        "adapter_summary": f"artifacts/training/iter_{iteration:03d}/adapter_training_summary.json",
        "adapter_metrics": f"artifacts/training/iter_{iteration:03d}/adapter/adapter_training_metrics.json",
        "adapter_stdout": f"artifacts/training/iter_{iteration:03d}/adapter/train_stdout.log",
        "adapter_stderr": f"artifacts/training/iter_{iteration:03d}/adapter/train_stderr.log",
        "v_phi_manifest": f"artifacts/v_phi/iter_{iteration:03d}/v_phi_manifest.json",
        "v_phi_metrics": f"artifacts/v_phi/iter_{iteration:03d}/v_phi_training_metrics.json",
        "v_phi_stdout": f"artifacts/v_phi/iter_{iteration:03d}/v_phi_train_stdout.log",
        "v_phi_stderr": f"artifacts/v_phi/iter_{iteration:03d}/v_phi_train_stderr.log",
        "learning_update": f"artifacts/learning/iter_{iteration:03d}/learning_update_manifest.json",
        "metrics": f"artifacts/experiments/iter_{iteration:03d}/metrics.json",
        "iteration_report": f"artifacts/experiments/iter_{iteration:03d}/iteration_report.md",
    }


def _adapter_evidence(ctx: RunContext, manifest: dict[str, Any], summary: dict[str, Any], paths: dict[str, str]) -> dict[str, Any]:
    """Build Boltz adapter evidence from manifest and summary artifacts.

    Args:
        ctx: Active run context.
        manifest: Boltz adaptation manifest.
        summary: Adapter training summary.
        paths: Standard artifact path mapping.

    Returns:
        Adapter evidence dictionary.
    """

    command = manifest.get("training_command") if isinstance(manifest.get("training_command"), dict) else {}
    checkpoint_path = manifest.get("checkpoint_path") or summary.get("checkpoint_path")
    checkpoint_sha = manifest.get("checkpoint_sha256") or summary.get("checkpoint_sha256")
    validation = summary.get("validation", {}).get("checkpoint_validation") or manifest.get("failure_diagnostics", {}).get("checkpoint_validation") or {}
    if checkpoint_path and not validation.get("valid"):
        validation = validate_adapter_checkpoint(checkpoint_path, checkpoint_sha, run_dir=ctx.run_dir)
    metrics_validation = manifest.get("failure_diagnostics", {}).get("metrics_validation") or {}
    blockers = list(summary.get("blockers") or manifest.get("blockers") or [])
    if manifest and manifest.get("status") == "succeeded" and not validation.get("valid"):
        blockers.append("adapter checkpoint validation failed despite succeeded status")
    trained_and_valid = bool(
        manifest.get("status") == "succeeded"
        and summary.get("closure_eligible")
        and validation.get("valid")
        and not summary.get("failure_diagnostics", {}).get("closure_blocked")
    )
    return {
        "exists": bool(manifest),
        "status": manifest.get("status", "missing") if manifest else "missing",
        "command_status": command.get("status") or manifest.get("training_command", {}).get("status"),
        "returncode": command.get("returncode") or manifest.get("returncode"),
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_valid": bool(validation.get("valid")),
        "metrics_valid": bool(metrics_validation.get("valid", False)),
        "closure_eligible": bool(summary.get("closure_eligible")),
        "trained_and_valid": trained_and_valid,
        "blockers": blockers,
        "manifest_path": paths["adapter_manifest"],
        "summary_path": paths["adapter_summary"],
        "metrics_path": paths["adapter_metrics"],
    }


def _v_phi_evidence(manifest: dict[str, Any], paths: dict[str, str]) -> dict[str, Any]:
    """Build V_phi evidence from its manifest artifact.

    Args:
        manifest: V_phi manifest.
        paths: Standard artifact path mapping.

    Returns:
        V_phi evidence dictionary.
    """

    command = manifest.get("training_command") if isinstance(manifest.get("training_command"), dict) else {}
    model_path = manifest.get("model_path")
    model_sha = manifest.get("model_sha256")
    validation = command.get("model_validation") or manifest.get("model_validation") or {}
    if model_path and not validation.get("valid"):
        validation = validate_local_v_phi_model(model_path, expected_sha256=model_sha)
    metrics_validation = command.get("metrics_validation") or {}
    blockers = list(command.get("blockers") or manifest.get("blockers") or [])
    if manifest and manifest.get("status") == "trained_and_available" and not validation.get("valid"):
        blockers.append("V_phi model validation failed despite trained status")
    trained_and_valid = bool(
        manifest.get("status") == "trained_and_available"
        and manifest.get("model_usable")
        and validation.get("valid")
        and metrics_validation.get("valid", True)
    )
    return {
        "exists": bool(manifest),
        "status": manifest.get("status", "missing") if manifest else "missing",
        "command_status": command.get("status"),
        "returncode": command.get("returncode"),
        "model_path": model_path,
        "model_sha256": model_sha,
        "model_valid": bool(validation.get("valid")),
        "metrics_valid": bool(metrics_validation.get("valid", False)),
        "training_example_count": manifest.get("training_example_count"),
        "trained_and_valid": trained_and_valid,
        "blockers": blockers,
        "manifest_path": paths["v_phi_manifest"],
        "metrics_path": paths["v_phi_metrics"],
    }


def _learning_evidence(learning: dict[str, Any], metrics: dict[str, Any], paths: dict[str, str]) -> dict[str, Any]:
    """Build learning-update evidence from closure artifacts.

    Args:
        learning: Learning update manifest.
        metrics: Iteration metrics payload.
        paths: Standard artifact path mapping.

    Returns:
        Learning update evidence dictionary.
    """

    blockers = list(learning.get("blockers") or [])
    closure_status = learning.get("learning_closure_status") or metrics.get("learning_closure_status") or "missing"
    return {
        "exists": bool(learning),
        "closure_status": closure_status,
        "learning_evidence_class": learning.get("learning_evidence_class"),
        "learning_evidence": learning.get("learning_evidence", {}),
        "learning_closure_truthfulness": learning.get("learning_closure_truthfulness", {}),
        "adapter_training_closure_eligible": bool(learning.get("adapter_training_closure_eligible")),
        "adapter_checkpoint_path": learning.get("adapter_checkpoint_path"),
        "v_phi_model_path": learning.get("v_phi_model_path"),
        "v_phi_status": learning.get("v_phi_status"),
        "rerank_policy_status": learning.get("rerank_policy_status"),
        "rerank_policy_rule_count": learning.get("rerank_policy_rule_count"),
        "metrics_closure_status": metrics.get("learning_closure_status"),
        "blockers": blockers,
        "manifest_path": paths["learning_update"],
        "metrics_path": paths["metrics"],
    }


def _dataset_learning_evidence(dataset: dict[str, Any], learning: dict[str, Any]) -> dict[str, Any]:
    """Return learning evidence classification from current artifacts.

    Args:
        dataset: Dataset manifest payload.
        learning: Learning-update manifest payload.

    Returns:
        Learning evidence classification payload.
    """

    if isinstance(learning.get("learning_evidence"), dict) and learning.get("learning_evidence"):
        return learning.get("learning_evidence", {})
    return classify_dataset_learning_evidence(dataset)


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object if it exists.

    Args:
        path: JSON file path.

    Returns:
        Parsed JSON object, or an empty dictionary when absent/invalid.
    """

    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


# End of file: deterministic training evidence collection for review/report stages.
