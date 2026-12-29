from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from project_tool.runtime.core.progress import ProgressReporter, run_with_progress
from project_tool.runtime.core.run_context import RunContext
from project_tool.training.boltz_local_trainer import train_local_boltz_adapter
from project_tool.training.learning_closure import classify_dataset_learning_evidence
from project_tool.training.local_training_contracts import inspect_local_training_metrics, validate_local_boltz_checkpoint


ADAPTER_TRAINING_SUMMARY_SCHEMA_VERSION = "boltz-adapter-training-summary-v1"
ADAPTER_FAILURE_DIAGNOSTICS_SCHEMA_VERSION = "boltz-adapter-failure-diagnostics-v1"
BOLTZ_LOCAL_METRICS_SCHEMA_VERSION = "boltz-local-adapter-training-metrics-v1"
ADAPTER_ARTIFACT_CONTRACT_SCHEMA_VERSION = "boltz-adapter-artifact-contract-v1"
REAL_LEARNING_LABEL_SOURCES = {"md_physical_label", "true_trajectory_analysis", "historical_md_review"}


def prepare_or_run_boltz_adaptation(run_dir: Path, iteration: int, settings: dict, dataset: dict) -> dict:
    """Prepare or execute a guarded Boltz-2 adaptation step.

    Args:
        run_dir: Active run directory.
        iteration: Current iteration.
        settings: Run settings with training controls.
        dataset: Dataset manifest produced for this iteration.

    Returns:
        Serializable adaptation manifest.
    """

    default_adapter_dir = run_dir / "artifacts" / "training" / f"iter_{iteration:03d}" / "adapter"
    adapter_dir_resolution = _resolve_adapter_dir(settings, run_dir, iteration, default_adapter_dir)
    adapter_dir = adapter_dir_resolution["path"]
    adapter_dir.mkdir(parents=True, exist_ok=True)
    config = _adapter_config(iteration, settings, dataset, adapter_dir)
    config_path = adapter_dir / "adapter_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    train_command = settings.get("boltz_train_command")
    enabled = bool(settings.get("enable_boltz_finetune", False))
    api_status = inspect_boltz_training_api()
    dataset_manifest_path = run_dir / f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json"
    expected_checkpoint_path = adapter_dir / "adapter_checkpoint.ckpt"
    expected_metrics_path = adapter_dir / "adapter_training_metrics.json"
    manifest = {
        "schema_version": "boltz-adaptation-manifest-v1",
        "iteration": iteration,
        "run_dir": str(run_dir),
        "enabled": enabled,
        "adapter_dir": str(adapter_dir),
        "adapter_dir_resolution": _serializable_adapter_dir_resolution(adapter_dir_resolution, run_dir),
        "config_path": str(config_path),
        "dataset_manifest_path": str(dataset_manifest_path),
        "dataset_record_count": dataset.get("record_count", 0),
        "training_api_status": api_status,
        "status": "prepared",
        "blockers": [],
        "checkpoint_path": None,
        "checkpoint_load_path": None,
        "checkpoint_run_relative_path": None,
        "checkpoint_sha256": None,
        "checkpoint_validation": validate_adapter_checkpoint(None, run_dir=run_dir),
        "adapter_artifact_contract": boltz_adapter_artifact_contract(),
        "expected_checkpoint_path": str(expected_checkpoint_path),
        "expected_metrics_path": str(expected_metrics_path),
        "metrics_path": None,
        "metrics_exists": False,
        "backend": "external_command" if train_command else "repo_local_boltz_adapter",
        "command": train_command,
        "command_contract": _training_command_contract(
            dataset_manifest_path,
            config_path,
            expected_checkpoint_path,
            expected_metrics_path,
            adapter_dir,
        ),
        "notes": [],
    }
    if adapter_dir_resolution.get("ignored_requested_path"):
        manifest["notes"].append(
            "Ignored stale configured boltz_adapter_dir because it belongs to a different iteration; "
            "using the current iteration-owned adapter directory instead."
        )
    if not enabled:
        manifest["status"] = "skipped"
        manifest["notes"].append("Boltz fine-tuning is disabled; dataset and adapter config were prepared only.")
        return _finalize_adapter_manifest(manifest)
    if int(dataset.get("train_count", 0)) <= 0:
        manifest["status"] = "blocked"
        _append_manifest_blocker(manifest, "training dataset has no train records")
        return _finalize_adapter_manifest(manifest)
    if train_command:
        return _finalize_adapter_manifest(_run_external_training_command(run_dir, adapter_dir, train_command, manifest))
    return _finalize_adapter_manifest(_run_local_training_backend(run_dir, adapter_dir, manifest))


def build_adapter_training_summary(manifest: dict, dataset: dict, settings: dict) -> dict:
    """Build an auditable adapter training summary payload.

    Args:
        manifest: Boltz adaptation manifest produced by this stage.
        dataset: Dataset manifest used as training input.
        settings: Run settings controlling adapter training.

    Returns:
        Serializable `adapter_training_summary.json` payload.
    """

    checkpoint_path = manifest.get("checkpoint_path")
    run_dir = Path(str(manifest["run_dir"])) if manifest.get("run_dir") else None
    checkpoint_validation = validate_adapter_checkpoint(
        checkpoint_path,
        expected_sha256=manifest.get("checkpoint_sha256"),
        run_dir=run_dir,
    )
    checkpoint_usage = inspect_boltz_checkpoint_usage(
        checkpoint_path,
        expected_sha256=manifest.get("checkpoint_sha256"),
        run_dir=run_dir,
    )
    artifact_contract = boltz_adapter_artifact_contract(checkpoint_usage)
    checkpoint_exists = bool(checkpoint_validation.get("non_empty"))
    metrics_path = manifest.get("metrics_path") or manifest.get("expected_metrics_path")
    status = manifest.get("status", "prepared")
    metrics_inspection = _inspect_metrics_file(metrics_path, required=status == "succeeded")
    metrics_exists = bool(metrics_inspection.get("exists"))
    metrics_summary = manifest.get("metrics_summary")
    if not metrics_summary and metrics_inspection.get("summary") is not None:
        metrics_summary = metrics_inspection.get("summary")
    failure_diagnostics = adapter_failure_diagnostics(
        manifest,
        checkpoint_validation=checkpoint_validation,
        metrics_inspection=metrics_inspection,
    )
    learning_signal = dataset_physical_learning_signal(dataset)
    learning_evidence = classify_dataset_learning_evidence(dataset, learning_signal)
    blockers = list(failure_diagnostics.get("blockers", []))
    if not learning_evidence.get("has_md_physical_signal"):
        blockers.append("dataset has no MD/trajectory/historical physical label source")
    closure_eligible = (
        status == "succeeded"
        and bool(checkpoint_validation.get("valid"))
        and not bool(failure_diagnostics.get("closure_blocked"))
        and bool(learning_evidence.get("has_md_physical_signal"))
    )
    next_generation_checkpoint = checkpoint_validation.get("run_relative_path") or checkpoint_validation.get("resolved_path")
    return {
        "schema_version": ADAPTER_TRAINING_SUMMARY_SCHEMA_VERSION,
        "iteration": manifest.get("iteration"),
        "status": status,
        "enabled": bool(manifest.get("enabled")),
        "closure_eligible": closure_eligible,
        "closure_status_if_used": "closed_by_adapter" if closure_eligible else "learning_not_closed",
        "blockers": list(dict.fromkeys(blockers)),
        "failure_diagnostics": failure_diagnostics,
        "command": {
            "provided": bool(manifest.get("command")),
            "backend": manifest.get("backend"),
            "raw_command": manifest.get("command"),
            "resolved_command": manifest.get("resolved_command"),
            "returncode": manifest.get("returncode"),
            "timeout_seconds": manifest.get("timeout_seconds"),
            "timeout_occurred": bool(manifest.get("timeout_occurred")),
            "contract": manifest.get("command_contract", {}),
        },
        "inputs": {
            "dataset_manifest_path": manifest.get("dataset_manifest_path"),
            "adapter_config_path": manifest.get("config_path"),
            "dataset_record_count": dataset.get("record_count", 0),
            "train_count": dataset.get("train_count", 0),
            "validation_count": dataset.get("validation_count", 0),
            "label_sources": dataset.get("label_sources", []),
            "physical_summary": dataset.get("physical_summary", {}),
            "physical_learning_signal": learning_signal,
            "learning_evidence": learning_evidence,
        },
        "outputs": {
            "adapter_dir": manifest.get("adapter_dir"),
            "adapter_dir_resolution": manifest.get("adapter_dir_resolution", {}),
            "expected_checkpoint_path": manifest.get("expected_checkpoint_path"),
            "checkpoint_path": checkpoint_path,
            "checkpoint_load_path": checkpoint_validation.get("resolved_path"),
            "checkpoint_run_relative_path": checkpoint_validation.get("run_relative_path"),
            "checkpoint_exists": checkpoint_exists,
            "checkpoint_size_bytes": checkpoint_validation.get("size_bytes"),
            "checkpoint_sha256": checkpoint_validation.get("sha256"),
            "checkpoint_usage": checkpoint_usage,
            "expected_metrics_path": manifest.get("expected_metrics_path"),
            "metrics_path": metrics_path if metrics_exists else None,
            "metrics_exists": metrics_exists,
            "metrics_summary": metrics_summary,
            "metrics_validation": metrics_inspection,
            "stdout_log": manifest.get("stdout_log"),
            "stderr_log": manifest.get("stderr_log"),
            "training_log_validation": failure_diagnostics.get("training_log_validation"),
            "adapter_artifact_contract": artifact_contract,
        },
        "validation": {
            "checkpoint_non_empty": checkpoint_exists,
            "checkpoint_sha256_recorded": bool(checkpoint_validation.get("sha256")),
            "checkpoint_sha256_matches": bool(checkpoint_validation.get("sha256_matches")),
            "checkpoint_validation": checkpoint_validation,
            "boltz_predict_checkpoint_arg_allowed": bool(checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed")),
            "native_boltz_checkpoint": bool(checkpoint_usage.get("native_boltz_checkpoint")),
            "workflow_local_adapter_checkpoint": bool(checkpoint_usage.get("workflow_local_adapter_checkpoint")),
            "native_boltz_model_updated": bool(artifact_contract.get("native_boltz_model_updated")),
            "workflow_local_policy_updated": bool(closure_eligible and artifact_contract.get("workflow_local_policy_artifact")),
            "metrics_file_recorded": metrics_exists,
            "metrics_parse_valid": bool(metrics_inspection.get("parse_valid")),
            "metrics_validation_valid": bool(metrics_inspection.get("valid")),
            "failure_blocker_count": len(failure_diagnostics.get("blockers", [])),
            "adapter_training_failed": bool(failure_diagnostics.get("training_failed")),
            "real_physical_learning_signal": bool(learning_evidence.get("has_md_physical_signal")),
            "learning_evidence_class": learning_evidence.get("learning_evidence_class"),
            "can_update_generation_settings": closure_eligible,
            "must_not_claim_adapter_closure": not closure_eligible,
        },
        "safety": {
            "memory_cleanup_after_training": True,
            "catastrophic_forgetting_guard": settings.get("boltz_adapter_forgetting_guard", "pending_phase_5_2"),
            "training_targets_include_sample_weight": _dataset_has_sample_weight(dataset),
            "training_targets_include_positive_negative": _dataset_has_positive_negative_targets(dataset),
        },
        "next_generation_contract": {
            "adapter_artifact_contract": artifact_contract,
            "set_boltz_adapter_checkpoint_path": next_generation_checkpoint if closure_eligible else None,
            "set_boltz_local_adapter_policy_path": (
                next_generation_checkpoint
                if closure_eligible and bool(checkpoint_usage.get("workflow_local_adapter_checkpoint"))
                else None
            ),
            "set_boltz_checkpoint_path": (
                next_generation_checkpoint
                if closure_eligible and bool(checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed"))
                else None
            ),
            "set_boltz_adapter_checkpoint_sha256": checkpoint_validation.get("sha256") if closure_eligible else None,
            "set_boltz_checkpoint_sha256": (
                checkpoint_validation.get("sha256")
                if closure_eligible and bool(checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed"))
                else None
            ),
            "set_boltz_local_adapter_policy_sha256": (
                checkpoint_validation.get("sha256")
                if closure_eligible and bool(checkpoint_usage.get("workflow_local_adapter_checkpoint"))
                else None
            ),
            "boltz_predict_checkpoint_arg_allowed": bool(checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed")),
            "direct_boltz_predict_checkpoint_compatible": bool(checkpoint_usage.get("direct_boltz_predict_checkpoint_compatible")),
            "native_boltz_checkpoint": bool(checkpoint_usage.get("native_boltz_checkpoint")),
            "workflow_local_adapter_checkpoint": bool(checkpoint_usage.get("workflow_local_adapter_checkpoint")),
            "generation_consumption_mode": artifact_contract.get("generation_consumption_mode") if closure_eligible else "not_consumed",
            "native_boltz_model_updated": bool(closure_eligible and artifact_contract.get("native_boltz_model_updated")),
            "workflow_local_policy_updated": bool(closure_eligible and artifact_contract.get("workflow_local_policy_artifact")),
            "do_not_close_learning_without_checkpoint": True,
        },
        "anti_overclaim": {
            "adapter_claim_allowed": closure_eligible,
            "must_not_claim_closed_by_adapter": not closure_eligible,
            "allowed_closure_status": "closed_by_adapter" if closure_eligible else "learning_not_closed",
            "blocked_reason": failure_diagnostics.get("primary_blocker")
            or (None if learning_evidence.get("has_md_physical_signal") else "dataset has no MD/trajectory/historical physical label source"),
            "reporting_requirement": (
                "Iteration reports may claim closed_by_adapter only when closure_eligible is true; "
                "otherwise adapter failure/blockers must be reported explicitly. Repo-local adapter "
                "policy artifacts must not be reported as native Boltz checkpoint fine-tunes unless "
                "adapter_artifact_contract.native_boltz_model_updated is true."
            ),
        },
        "notes": manifest.get("notes", []),
    }


def _resolve_adapter_dir(settings: dict, run_dir: Path, iteration: int, default_adapter_dir: Path) -> dict:
    """Resolve the current iteration's Boltz adapter artifact directory.

    Args:
        settings: Run settings.
        run_dir: Active run directory.
        iteration: Current iteration number.
        default_adapter_dir: Iteration-owned default adapter directory.

    Returns:
        Resolution dictionary containing the selected path and ownership data.
    """

    value = settings.get("boltz_adapter_dir")
    if not value:
        return {
            "path": default_adapter_dir.resolve(),
            "path_source": "iteration_default",
            "requested_path": None,
            "ignored_requested_path": None,
            "ignored_reason": None,
            "iteration_owner": iteration,
        }
    requested_path = Path(str(value)).expanduser()
    if not requested_path.is_absolute():
        requested_path = run_dir / requested_path
    requested_path = requested_path.resolve()
    requested_owner = _training_iteration_owner(requested_path)
    if requested_owner is not None and requested_owner != iteration:
        return {
            "path": default_adapter_dir.resolve(),
            "path_source": "iteration_default_after_stale_adapter_dir_override",
            "requested_path": requested_path,
            "ignored_requested_path": requested_path,
            "ignored_reason": (
                f"configured boltz_adapter_dir belongs to iter_{requested_owner:03d}, "
                f"not current iter_{iteration:03d}"
            ),
            "iteration_owner": iteration,
        }
    return {
        "path": requested_path,
        "path_source": "explicit_boltz_adapter_dir",
        "requested_path": requested_path,
        "ignored_requested_path": None,
        "ignored_reason": None,
        "iteration_owner": requested_owner,
    }


def _training_iteration_owner(path: Path) -> int | None:
    """Extract the training iteration owner encoded in an artifact path.

    Args:
        path: Candidate training artifact path.

    Returns:
        Iteration number when the path contains `artifacts/training/iter_NNN`,
        otherwise None for custom non-iteration paths.
    """

    parts = path.parts
    for index, part in enumerate(parts[:-1]):
        if part != "training":
            continue
        if index == 0 or parts[index - 1] != "artifacts":
            continue
        owner_part = parts[index + 1]
        if owner_part.startswith("iter_"):
            try:
                return int(owner_part.removeprefix("iter_"))
            except ValueError:
                return None
    return None


def _serializable_adapter_dir_resolution(resolution: dict, run_dir: Path) -> dict:
    """Convert adapter directory resolution data into manifest-safe strings.

    Args:
        resolution: Adapter directory resolution dictionary.
        run_dir: Active run directory.

    Returns:
        JSON-serializable resolution payload.
    """

    payload = {
        "path_source": resolution.get("path_source"),
        "iteration_owner": resolution.get("iteration_owner"),
        "ignored_reason": resolution.get("ignored_reason"),
    }
    for key in ["path", "requested_path", "ignored_requested_path"]:
        value = resolution.get(key)
        payload[key] = _manifest_path(value, run_dir) if isinstance(value, Path) else None
    return payload


def _manifest_path(path: Path, run_dir: Path) -> str:
    """Render a path as run-relative when possible.

    Args:
        path: Path to render.
        run_dir: Active run directory.

    Returns:
        Run-relative string for paths inside the run directory, otherwise an
        absolute path string.
    """

    resolved = path.expanduser().resolve()
    return str(resolved.relative_to(run_dir)) if _is_relative_to(resolved, run_dir) else str(resolved)


def dataset_physical_learning_signal(dataset: dict) -> dict:
    """Summarize whether a dataset contains real physical feedback labels.

    Args:
        dataset: Adapter dataset manifest.

    Returns:
        Dictionary with source counts and a closure-safety boolean.
    """

    records = list(dataset.get("train") or []) + list(dataset.get("validation") or [])
    source_counts: dict[str, int] = {}
    real_record_count = 0
    for record in records:
        source = str(record.get("weak_label_source") or record.get("adapter_training_target", {}).get("label_source") or "")
        if not source:
            continue
        source_counts[source] = source_counts.get(source, 0) + 1
        if source in REAL_LEARNING_LABEL_SOURCES:
            real_record_count += 1
    manifest_sources = [str(source) for source in dataset.get("label_sources", []) if source]
    manifest_has_real = any(source in REAL_LEARNING_LABEL_SOURCES for source in manifest_sources)
    physical_summary = dataset.get("physical_summary", {}) if isinstance(dataset.get("physical_summary"), dict) else {}
    physical_label_count = int(physical_summary.get("label_count") or physical_summary.get("usable_trajectory_count") or 0)
    true_trajectory_count = int(
        physical_summary.get("true_trajectory_label_count")
        or physical_summary.get("true_trajectory_merged_label_count")
        or physical_summary.get("trajectory_merge", {}).get("true_trajectory_merged_label_count", 0)
        or 0
    )
    has_real_signal = bool(real_record_count > 0 or manifest_has_real or physical_label_count > 0)
    return {
        "has_real_learning_signal": has_real_signal,
        "real_record_count": real_record_count,
        "record_count": len(records),
        "label_sources": manifest_sources,
        "source_counts": source_counts,
        "physical_label_count": physical_label_count,
        "true_trajectory_label_count": true_trajectory_count,
        "allowed_real_sources": sorted(REAL_LEARNING_LABEL_SOURCES),
        "proxy_only": not has_real_signal and set(manifest_sources or source_counts.keys()) <= {"boltz_proxy_and_diversity"},
    }


def inspect_boltz_training_api() -> dict:
    """Inspect the installed Boltz package for visible training entrypoints."""

    try:
        import boltz
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}", "entrypoints": []}
    package_dir = Path(boltz.__file__).resolve().parent
    entrypoints = []
    for path in sorted(package_dir.rglob("*.py")):
        rel = str(path.relative_to(package_dir))
        lower = rel.lower()
        if any(term in lower for term in ["train", "finetune", "fine_tune", "lora", "adapter"]):
            entrypoints.append(rel)
        if len(entrypoints) >= 40:
            break
    return {
        "available": bool(entrypoints),
        "package_dir": str(package_dir),
        "entrypoints": entrypoints,
        "stable_public_api_detected": False,
    }


def boltz_adapter_artifact_contract(checkpoint_usage: dict | None = None) -> dict:
    """Build the explicit contract for a Boltz adaptation artifact.

    Args:
        checkpoint_usage: Optional usage classification from `inspect_boltz_checkpoint_usage()`.

    Returns:
        Serializable contract describing whether the artifact is a native Boltz
        checkpoint or a workflow-local steering/rerank policy.
    """

    usage = checkpoint_usage or {}
    artifact_kind = usage.get("artifact_kind") or "workflow_local_adapter_policy"
    workflow_local = bool(usage.get("workflow_local_adapter_checkpoint", True))
    native_checkpoint = bool(usage.get("native_boltz_checkpoint", False))
    direct_predict = bool(usage.get("direct_boltz_predict_checkpoint_compatible", False))
    checkpoint_arg_allowed = bool(usage.get("boltz_predict_checkpoint_arg_allowed", False))
    native_model_updated = bool(native_checkpoint and direct_predict and checkpoint_arg_allowed)
    if native_model_updated:
        consumption_mode = "native_boltz_predict_checkpoint"
        contract_label = "native/loadable Boltz checkpoint"
    elif workflow_local:
        consumption_mode = "workflow_local_steering_rerank_policy"
        contract_label = "workflow-local steering/rerank policy"
    else:
        consumption_mode = "not_consumable_by_generation"
        contract_label = "unknown or unsupported checkpoint artifact"
    return {
        "schema_version": ADAPTER_ARTIFACT_CONTRACT_SCHEMA_VERSION,
        "artifact_kind": artifact_kind,
        "contract_label": contract_label,
        "generation_consumption_mode": consumption_mode,
        "workflow_local_policy_artifact": workflow_local,
        "native_boltz_checkpoint": native_checkpoint,
        "direct_boltz_predict_checkpoint_compatible": direct_predict,
        "boltz_predict_checkpoint_arg_allowed": checkpoint_arg_allowed,
        "native_boltz_model_updated": native_model_updated,
        "must_not_claim_native_finetune": not native_model_updated,
        "allowed_claim": (
            "Native Boltz checkpoint finetune may be claimed."
            if native_model_updated
            else "Workflow-local steering/rerank policy may be claimed; native Boltz model finetune must not be claimed."
        ),
    }


def render_adaptation_report(manifest: dict) -> str:
    """Render a Markdown report from an adaptation manifest."""

    blockers = manifest.get("blockers") or []
    artifact_contract = manifest.get("adapter_artifact_contract") or boltz_adapter_artifact_contract()
    return f"""# Boltz-2 Adaptation Report

- Iteration: {manifest.get("iteration")}
- Enabled: `{manifest.get("enabled")}`
- Status: `{manifest.get("status")}`
- Adapter directory: `{manifest.get("adapter_dir")}`
- Dataset records: {manifest.get("dataset_record_count")}
- Training command: `{manifest.get("command")}`
- Checkpoint path: `{manifest.get("checkpoint_path")}`
- Expected checkpoint: `{manifest.get("expected_checkpoint_path")}`
- Metrics path: `{manifest.get("metrics_path") or manifest.get("expected_metrics_path")}`
- Summary artifact: `adapter_training_summary.json`
- Artifact contract: `{artifact_contract.get("contract_label")}`
- Native Boltz model updated: `{artifact_contract.get("native_boltz_model_updated")}`
- Generation consumption mode: `{artifact_contract.get("generation_consumption_mode")}`
- Blockers: {", ".join(blockers or ["none"])}
- Adapter closure may be claimed: `{not bool(manifest.get("failure_diagnostics", {}).get("closure_blocked", True))}`

## API Inspection

```json
{json.dumps(manifest.get("training_api_status", {}), ensure_ascii=False, indent=2)}
```

## Failure Diagnostics

```json
{json.dumps(manifest.get("failure_diagnostics", {}), ensure_ascii=False, indent=2)}
```

## Notes

{_bullet_list(manifest.get("notes") or [])}

The workflow must not claim native Boltz fine-tuning unless the artifact
contract says `native_boltz_model_updated=true`. A successful repo-local
adapter policy may close workflow-local steering/rerank learning only.
"""


def _adapter_config(iteration: int, settings: dict, dataset: dict, adapter_dir: Path) -> dict:
    """Build a small LoRA/adaptation config."""

    return {
        "iteration": iteration,
        "method": "lora_or_adapter",
        "base_model": "boltz2",
        "adapter_dir": str(adapter_dir),
        "lora_rank": int(settings.get("lora_rank", 8)),
        "lora_alpha": int(settings.get("lora_alpha", 16)),
        "max_steps": int(settings.get("training_max_steps", 50)),
        "batch_size": int(settings.get("training_batch_size", 1)),
        "crop_size": int(settings.get("training_crop_size", 384)),
        "train_count": dataset.get("train_count", 0),
        "validation_count": dataset.get("validation_count", 0),
        "label_sources": dataset.get("label_sources", []),
        "memory_policy": [
            "freeze backbone where possible",
            "train only LoRA/adapters/head layers",
            "batch size 1 by default",
            "run explicit CUDA cleanup after training",
        ],
    }


def _training_command_contract(
    dataset_manifest_path: Path,
    config_path: Path,
    expected_checkpoint_path: Path,
    expected_metrics_path: Path,
    adapter_dir: Path,
) -> dict:
    """Build the user-facing Boltz adapter training command contract.

    Args:
        dataset_manifest_path: Dataset manifest path passed to training.
        config_path: Adapter config path passed to training.
        expected_checkpoint_path: Required checkpoint output path.
        expected_metrics_path: Optional metrics output path.
        adapter_dir: Directory for adapter training artifacts and logs.

    Returns:
        Serializable command contract dictionary.
    """

    return {
        "schema_version": "boltz-adapter-training-command-contract-v1",
        "required_environment": {
            "RUN_DIR": "<active run directory>",
            "BOLTZ_ADAPTER_DIR": str(adapter_dir),
            "BOLTZ_TRAIN_DATASET_MANIFEST": str(dataset_manifest_path),
            "BOLTZ_ADAPTER_CONFIG": str(config_path),
            "BOLTZ_OUTPUT_CHECKPOINT": str(expected_checkpoint_path),
            "BOLTZ_TRAIN_METRICS_PATH": str(expected_metrics_path),
            "PYTHONUNBUFFERED": "1",
        },
        "argv_appended": [
            "--dataset-manifest", str(dataset_manifest_path),
            "--adapter-config", str(config_path),
            "--output-checkpoint", str(expected_checkpoint_path),
            "--output-metrics", str(expected_metrics_path),
        ],
        "input_artifacts": {
            "dataset_manifest": str(dataset_manifest_path),
            "adapter_config": str(config_path),
        },
        "output_artifacts": {
            "checkpoint_required": str(expected_checkpoint_path),
            "metrics_required": str(expected_metrics_path),
            "stdout_log": str(adapter_dir / "train_stdout.log"),
            "stderr_log": str(adapter_dir / "train_stderr.log"),
            "summary": str(adapter_dir.parent / "adapter_training_summary.json"),
        },
        "artifact_contract": {
            "default_artifact_kind": "workflow_local_adapter_policy",
            "default_generation_consumption": "workflow-local steering/rerank policy",
            "native_boltz_checkpoint_requires": [
                "checkpoint payload or binary artifact declares native_boltz_checkpoint=true",
                "checkpoint payload or binary artifact declares direct_boltz_predict_checkpoint_compatible=true",
                "inspect_boltz_checkpoint_usage().boltz_predict_checkpoint_arg_allowed == true",
            ],
            "must_not_claim": "repo-local JSON adapter policy as native Boltz checkpoint fine-tune",
        },
        "validation_rules": [
            "Command exit code must be 0.",
            "Checkpoint must exist and be non-empty after command completion.",
            "Checkpoint sha256 must be recorded before learning closure can become closed_by_adapter.",
            "Checkpoint usage classification must explicitly separate native Boltz checkpoint compatibility from workflow-local policy use.",
            "Metrics must exist, parse as a JSON object, use the expected local schema, and report status=succeeded.",
            "Training stdout/stderr logs must be readable so failures can be audited.",
        ],
        "repo_local_fallback": "If no command is configured, train_local_boltz_adapter() runs inside the workflow process.",
        "failure_policy": "Any command launch failure, non-zero return code, timeout, missing/invalid checkpoint, missing/invalid metrics JSON, sha256 mismatch, or unreadable training log records a blocker and keeps learning_not_closed.",
    }


def _run_local_training_backend(run_dir: Path, adapter_dir: Path, manifest: dict) -> dict:
    """Run the repo-local Boltz adapter trainer without external commands.

    Args:
        run_dir: Active run directory.
        adapter_dir: Directory where training artifacts are written.
        manifest: Adaptation manifest to update.

    Returns:
        Updated adaptation manifest with unified blocker diagnostics.
    """

    dataset_path = run_dir / f"artifacts/training/iter_{manifest['iteration']:03d}/dataset_manifest.json"
    config_path = adapter_dir / "adapter_config.json"
    checkpoint_path = adapter_dir / "adapter_checkpoint.ckpt"
    metrics_path = adapter_dir / "adapter_training_metrics.json"
    manifest["backend"] = "repo_local_boltz_adapter"
    manifest["resolved_command"] = "repo_local_boltz_adapter"
    manifest["stdout_log"] = str((adapter_dir / "train_stdout.log").relative_to(run_dir)) if _is_relative_to(adapter_dir, run_dir) else str(adapter_dir / "train_stdout.log")
    manifest["stderr_log"] = str((adapter_dir / "train_stderr.log").relative_to(run_dir)) if _is_relative_to(adapter_dir, run_dir) else str(adapter_dir / "train_stderr.log")
    manifest["metrics_path"] = str(metrics_path)
    try:
        result = train_local_boltz_adapter(
            dataset_manifest=dataset_path,
            adapter_config=config_path,
            output_checkpoint=checkpoint_path,
            output_metrics=metrics_path,
        )
        manifest["returncode"] = int(result.get("exit_code", 4))
        manifest["local_training_result"] = {
            "status": result.get("status"),
            "checkpoint_path": result.get("checkpoint_path"),
            "checkpoint_sha256": result.get("checkpoint_sha256"),
            "metrics_path": result.get("metrics_path"),
            "train_count": result.get("train_count"),
            "validation_count": result.get("validation_count"),
        }
        local_validation = validate_local_boltz_checkpoint(checkpoint_path, expected_sha256=result.get("checkpoint_sha256"))
        checkpoint_validation = validate_adapter_checkpoint(
            checkpoint_path,
            expected_sha256=result.get("checkpoint_sha256"),
            run_dir=run_dir,
        )
        manifest["local_checkpoint_validation"] = local_validation
        manifest["checkpoint_validation"] = checkpoint_validation
        metrics_validation = inspect_local_training_metrics(
            metrics_path,
            expected_schema_version=BOLTZ_LOCAL_METRICS_SCHEMA_VERSION,
            expected_status="succeeded",
            required=result.get("status") == "succeeded",
        )
        manifest["metrics_validation"] = metrics_validation
        manifest["metrics_exists"] = bool(metrics_validation.get("exists"))
        manifest["metrics_summary"] = metrics_validation.get("summary")
        if (
            result.get("status") == "succeeded"
            and checkpoint_validation.get("valid")
            and local_validation.get("valid")
            and metrics_validation.get("valid")
        ):
            manifest["status"] = "succeeded"
            manifest["checkpoint_path"] = checkpoint_validation.get("run_relative_path") or checkpoint_validation.get("resolved_path")
            manifest["checkpoint_load_path"] = checkpoint_validation.get("resolved_path")
            manifest["checkpoint_run_relative_path"] = checkpoint_validation.get("run_relative_path")
            manifest["checkpoint_size_bytes"] = checkpoint_validation.get("size_bytes")
            manifest["checkpoint_sha256"] = checkpoint_validation.get("sha256")
        else:
            manifest["status"] = "blocked"
            for blocker in result.get("blockers") or []:
                _append_manifest_blocker(manifest, str(blocker))
            if not checkpoint_validation.get("valid"):
                _append_manifest_blocker(manifest, checkpoint_validation.get("blocker") or "adapter checkpoint validation failed")
            if not local_validation.get("valid"):
                _append_manifest_blocker(manifest, local_validation.get("blocker") or "local Boltz adapter checkpoint schema validation failed")
            if not metrics_validation.get("valid") and result.get("status") == "succeeded":
                _append_manifest_blocker(manifest, metrics_validation.get("blocker") or "adapter training metrics validation failed")
            if not manifest.get("blockers"):
                _append_manifest_blocker(manifest, "repo-local Boltz adapter training failed without detailed blocker")
    except Exception as exc:
        manifest["status"] = "blocked"
        _append_manifest_blocker(manifest, f"repo-local Boltz adapter training failed: {type(exc).__name__}: {exc}")
    finally:
        _cleanup_memory()
    return manifest


def _run_external_training_command(run_dir: Path, adapter_dir: Path, command: str, manifest: dict) -> dict:
    """Run a user-provided Boltz training command with a strict contract.

    Args:
        run_dir: Active run directory.
        adapter_dir: Directory where training artifacts are written.
        command: User-provided executable command prefix.
        manifest: Adaptation manifest to update.

    Returns:
        Updated adaptation manifest.
    """

    command_cwd = _repo_root_from_run_dir(run_dir)
    env = os.environ.copy()
    env["RUN_DIR"] = str(run_dir)
    env["BOLTZ_ADAPTER_DIR"] = str(adapter_dir)
    env["BOLTZ_TRAIN_DATASET_MANIFEST"] = str(run_dir / f"artifacts/training/iter_{manifest['iteration']:03d}/dataset_manifest.json")
    env["BOLTZ_ADAPTER_CONFIG"] = str(adapter_dir / "adapter_config.json")
    env["BOLTZ_OUTPUT_CHECKPOINT"] = str(adapter_dir / "adapter_checkpoint.ckpt")
    env["BOLTZ_TRAIN_METRICS_PATH"] = str(adapter_dir / "adapter_training_metrics.json")
    env["PYTHONUNBUFFERED"] = "1"
    contracted_command = (
        f"{command} --dataset-manifest {env['BOLTZ_TRAIN_DATASET_MANIFEST']} "
        f"--adapter-config {env['BOLTZ_ADAPTER_CONFIG']} "
        f"--output-checkpoint {env['BOLTZ_OUTPUT_CHECKPOINT']} "
        f"--output-metrics {env['BOLTZ_TRAIN_METRICS_PATH']}"
    )
    manifest["resolved_command"] = contracted_command
    manifest["command_cwd"] = str(command_cwd)
    manifest["stdout_log"] = str((adapter_dir / "train_stdout.log").relative_to(run_dir)) if _is_relative_to(adapter_dir, run_dir) else str(adapter_dir / "train_stdout.log")
    manifest["stderr_log"] = str((adapter_dir / "train_stderr.log").relative_to(run_dir)) if _is_relative_to(adapter_dir, run_dir) else str(adapter_dir / "train_stderr.log")
    timeout = int(os.environ.get("BOLTZ_TRAIN_TIMEOUT_SECONDS", "7200"))
    manifest["timeout_seconds"] = timeout
    try:
        reporter = ProgressReporter(_ctx_from_run_dir(run_dir), "BoltzFineTuneAgent", int(manifest["iteration"]))
        returncode = run_with_progress(
            ["bash", "-lc", contracted_command],
            cwd=command_cwd,
            env=env,
            reporter=reporter,
            stage_step="boltz_adapter_training",
            timeout=timeout,
            log_path=adapter_dir / "train_stdout.log",
        )
        (adapter_dir / "train_stderr.log").touch()
        manifest["returncode"] = returncode
        if returncode != 0:
            manifest["status"] = "blocked"
            _append_manifest_blocker(manifest, f"training command exited with {returncode}")
        else:
            checkpoint = Path(env["BOLTZ_OUTPUT_CHECKPOINT"])
            if not checkpoint.exists() or checkpoint.stat().st_size == 0:
                discovered = _find_checkpoint(adapter_dir)
                checkpoint = Path(discovered) if discovered else checkpoint
            checkpoint_validation = validate_adapter_checkpoint(checkpoint, run_dir=run_dir)
            manifest["checkpoint_validation"] = checkpoint_validation
            if checkpoint_validation.get("valid"):
                manifest["status"] = "succeeded"
                manifest["checkpoint_path"] = checkpoint_validation.get("run_relative_path") or checkpoint_validation.get("resolved_path")
                manifest["checkpoint_load_path"] = checkpoint_validation.get("resolved_path")
                manifest["checkpoint_run_relative_path"] = checkpoint_validation.get("run_relative_path")
                manifest["checkpoint_size_bytes"] = checkpoint_validation.get("size_bytes")
                manifest["checkpoint_sha256"] = checkpoint_validation.get("sha256")
                _attach_metrics_summary(manifest, Path(env["BOLTZ_TRAIN_METRICS_PATH"]))
                metrics_validation = manifest.get("metrics_validation") or {}
                if not metrics_validation.get("valid"):
                    manifest["status"] = "blocked"
                    _append_manifest_blocker(
                        manifest,
                        metrics_validation.get("blocker") or "adapter training metrics validation failed",
                    )
            else:
                manifest["status"] = "blocked"
                _append_manifest_blocker(
                    manifest,
                    checkpoint_validation.get("blocker")
                    or "training command succeeded but the contracted output checkpoint is invalid"
                )
    except subprocess.TimeoutExpired as exc:
        (adapter_dir / "train_stdout.log").write_text(_tail_text(exc.stdout), encoding="utf-8")
        (adapter_dir / "train_stderr.log").write_text(_tail_text(exc.stderr), encoding="utf-8")
        manifest["status"] = "blocked"
        manifest["timeout_occurred"] = True
        _append_manifest_blocker(manifest, f"training command timed out after {timeout} seconds")
    except RuntimeError as exc:
        manifest["status"] = "blocked"
        message = str(exc)
        if "timed out" in message:
            manifest["timeout_occurred"] = True
            _append_manifest_blocker(manifest, f"training command timed out after {timeout} seconds")
        else:
            _append_manifest_blocker(manifest, f"training command failed: {type(exc).__name__}: {exc}")
    except OSError as exc:
        manifest["status"] = "blocked"
        _append_manifest_blocker(manifest, f"training command failed to start: {type(exc).__name__}: {exc}")
    finally:
        _cleanup_memory()
    return manifest


def _attach_metrics_summary(manifest: dict, metrics_path: Path) -> None:
    """Attach optional adapter training metrics to the manifest.

    Args:
        manifest: Mutable adaptation manifest.
        metrics_path: Expected metrics JSON path.

    Returns:
        None.
    """

    inspection = _inspect_metrics_file(metrics_path, required=manifest.get("status") == "succeeded")
    manifest["metrics_path"] = str(metrics_path)
    manifest["metrics_exists"] = bool(inspection.get("exists"))
    manifest["metrics_validation"] = inspection
    if not manifest["metrics_exists"]:
        return
    manifest["metrics_summary"] = inspection.get("summary")
    if inspection.get("parse_error"):
        _append_manifest_blocker(manifest, f"adapter training metrics parse failed: {inspection.get('parse_error')}")
    elif not inspection.get("parse_valid"):
        _append_manifest_blocker(manifest, "adapter training metrics JSON must be an object")
    elif not inspection.get("valid"):
        _append_manifest_blocker(manifest, inspection.get("blocker") or "adapter training metrics validation failed")


def _finalize_adapter_manifest(manifest: dict) -> dict:
    """Attach normalized diagnostics and prevent successful status with blockers.

    Args:
        manifest: Mutable adaptation manifest.

    Returns:
        The same manifest with diagnostics and normalized blockers attached.
    """

    run_dir = Path(str(manifest["run_dir"])) if manifest.get("run_dir") else None
    checkpoint_usage = inspect_boltz_checkpoint_usage(
        manifest.get("checkpoint_path"),
        expected_sha256=manifest.get("checkpoint_sha256"),
        run_dir=run_dir,
    )
    manifest["adapter_artifact_contract"] = boltz_adapter_artifact_contract(checkpoint_usage)
    diagnostics = adapter_failure_diagnostics(manifest)
    manifest["failure_diagnostics"] = diagnostics
    manifest["blockers"] = diagnostics.get("blockers", [])
    if manifest.get("status") == "succeeded" and diagnostics.get("closure_blocked"):
        manifest["status"] = "blocked"
        diagnostics["status_after_diagnostics"] = "blocked"
    else:
        diagnostics["status_after_diagnostics"] = manifest.get("status")
    return manifest


def adapter_failure_diagnostics(
    manifest: dict,
    *,
    checkpoint_validation: dict | None = None,
    metrics_inspection: dict | None = None,
) -> dict:
    """Build normalized adapter failure diagnostics for manifests and summaries.

    Args:
        manifest: Adaptation manifest to inspect.
        checkpoint_validation: Optional precomputed checkpoint validation payload.
        metrics_inspection: Optional precomputed metrics validation payload.

    Returns:
        Serializable diagnostics with blocker classes and anti-overclaim state.
    """

    run_dir = Path(str(manifest["run_dir"])) if manifest.get("run_dir") else None
    checkpoint_validation = checkpoint_validation or validate_adapter_checkpoint(
        manifest.get("checkpoint_path"),
        expected_sha256=manifest.get("checkpoint_sha256"),
        run_dir=run_dir,
    )
    metrics_path = manifest.get("metrics_path") or manifest.get("expected_metrics_path")
    metrics_inspection = metrics_inspection or _inspect_metrics_file(metrics_path, required=manifest.get("status") == "succeeded")
    log_validation = _validate_training_logs(manifest, run_dir)
    blockers = []
    blocker_classes = []
    enabled = bool(manifest.get("enabled"))
    status = manifest.get("status", "prepared")
    command_provided = bool(manifest.get("command"))
    repo_local_backend = manifest.get("backend") == "repo_local_boltz_adapter"
    if manifest.get("blockers"):
        for blocker in manifest.get("blockers") or []:
            _append_unique_text(blockers, str(blocker))
    if enabled and status == "blocked" and not blockers:
        _append_unique_text(blockers, "adapter training is blocked without a recorded blocker")
    if enabled and not command_provided and not repo_local_backend:
        _append_unique_text(blockers, "no --boltz-train-command was provided and no stable public Boltz training API was detected")
        blocker_classes.append("missing_training_command")
    if manifest.get("returncode") not in (None, 0):
        _append_unique_text(blockers, f"training command exited with {manifest.get('returncode')}")
        blocker_classes.append("nonzero_returncode")
    if manifest.get("timeout_occurred") or any("timed out" in item for item in blockers):
        blocker_classes.append("timeout")
    if enabled and command_provided and status in {"succeeded", "blocked"} and not checkpoint_validation.get("valid"):
        _append_unique_text(
            blockers,
            checkpoint_validation.get("blocker") or "adapter checkpoint is invalid after training",
        )
        blocker_classes.append("invalid_checkpoint")
    local_checkpoint_validation = manifest.get("local_checkpoint_validation") or {}
    if repo_local_backend and status in {"succeeded", "blocked"} and local_checkpoint_validation and not local_checkpoint_validation.get("valid"):
        _append_unique_text(
            blockers,
            local_checkpoint_validation.get("blocker") or "local Boltz adapter checkpoint schema validation failed",
        )
        blocker_classes.append("invalid_checkpoint")
    if enabled and status == "succeeded" and not metrics_inspection.get("valid"):
        _append_unique_text(blockers, metrics_inspection.get("blocker") or "adapter training metrics validation failed")
        blocker_classes.append("metrics_schema_error")
    if metrics_inspection.get("parse_error"):
        _append_unique_text(blockers, f"adapter training metrics parse failed: {metrics_inspection.get('parse_error')}")
        blocker_classes.append("metrics_parse_error")
    elif metrics_inspection.get("exists") and not metrics_inspection.get("parse_valid"):
        _append_unique_text(blockers, "adapter training metrics JSON must be an object")
        blocker_classes.append("metrics_schema_error")
    for blocker in log_validation.get("blockers", []):
        _append_unique_text(blockers, blocker)
        blocker_classes.append("training_log_error")
    blocker_classes = list(dict.fromkeys(blocker_classes))
    training_failed = enabled and (status == "blocked" or bool(blockers))
    closure_blocked = training_failed or not (status == "succeeded" and checkpoint_validation.get("valid"))
    if not enabled:
        closure_blocked = True
    return {
        "schema_version": ADAPTER_FAILURE_DIAGNOSTICS_SCHEMA_VERSION,
        "status": status,
        "enabled": enabled,
        "command_provided": command_provided,
        "backend": manifest.get("backend"),
        "training_failed": bool(training_failed),
        "closure_blocked": bool(closure_blocked),
        "primary_blocker": blockers[0] if blockers else None,
        "blockers": blockers,
        "blocker_classes": blocker_classes,
        "checkpoint_validation": checkpoint_validation,
        "metrics_validation": metrics_inspection,
        "training_log_validation": log_validation,
        "anti_overclaim_policy": {
            "closed_by_adapter_requires": [
                "status == succeeded",
                "checkpoint validation valid == true",
                "failure diagnostics closure_blocked == false",
            ],
            "must_report_learning_not_closed_when_blocked": True,
        },
    }


def _inspect_metrics_file(metrics_path: str | Path | None, required: bool = False) -> dict:
    """Inspect optional adapter metrics without requiring the file to exist.

    Args:
        metrics_path: Metrics JSON path from the training contract.
        required: Whether a missing/empty metrics file is a blocker.

    Returns:
        Serializable metrics inspection payload.
    """

    return inspect_local_training_metrics(
        metrics_path,
        expected_schema_version=BOLTZ_LOCAL_METRICS_SCHEMA_VERSION,
        expected_status="succeeded",
        required=required,
    )


def _validate_training_logs(manifest: dict, run_dir: Path | None) -> dict:
    """Validate external training logs for auditability.

    Args:
        manifest: Adaptation manifest with stdout/stderr log paths.
        run_dir: Active run directory used for resolving run-relative log paths.

    Returns:
        Serializable log validation payload.
    """

    result = {
        "stdout_log": manifest.get("stdout_log"),
        "stderr_log": manifest.get("stderr_log"),
        "stdout_exists": False,
        "stderr_exists": False,
        "stdout_readable": False,
        "stderr_readable": False,
        "returncode_line_present": False,
        "blockers": [],
    }
    if not manifest.get("command"):
        return result
    stdout_path = _resolve_manifest_path(manifest.get("stdout_log"), run_dir)
    stderr_path = _resolve_manifest_path(manifest.get("stderr_log"), run_dir)
    stdout_tail, stdout_error = _read_tail_file(stdout_path)
    stderr_tail, stderr_error = _read_tail_file(stderr_path)
    result["stdout_exists"] = bool(stdout_path and stdout_path.exists())
    result["stderr_exists"] = bool(stderr_path and stderr_path.exists())
    result["stdout_readable"] = stdout_error is None and result["stdout_exists"]
    result["stderr_readable"] = stderr_error is None and result["stderr_exists"]
    result["returncode_line_present"] = f"returncode={manifest.get('returncode')}" in stdout_tail if manifest.get("returncode") is not None else False
    if stdout_error:
        result["blockers"].append(f"training stdout log read failed: {stdout_error}")
    if stderr_error:
        result["blockers"].append(f"training stderr log read failed: {stderr_error}")
    if manifest.get("status") == "succeeded" and not result["stdout_exists"]:
        result["blockers"].append("training stdout log missing after external command")
    if manifest.get("status") == "succeeded" and manifest.get("returncode") is not None and not result["returncode_line_present"]:
        result["blockers"].append("training stdout log did not record the command returncode")
    return result


def _resolve_manifest_path(path_value: str | None, run_dir: Path | None) -> Path | None:
    """Resolve an absolute or run-relative path from a manifest.

    Args:
        path_value: Path string stored in an artifact manifest.
        run_dir: Active run directory.

    Returns:
        Resolved path, or None when no path was provided.
    """

    if not path_value:
        return None
    path = Path(str(path_value)).expanduser()
    if path.is_absolute() or not run_dir:
        return path
    return run_dir / path


def _read_tail_file(path: Path | None, limit: int = 8000) -> tuple[str, str | None]:
    """Read a bounded tail from a text log.

    Args:
        path: Log file path.
        limit: Maximum trailing bytes to read.

    Returns:
        Tuple of decoded tail text and optional error string.
    """

    if not path or not path.exists() or not path.is_file():
        return "", None
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - limit))
            return handle.read().decode("utf-8", errors="replace"), None
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"


def _append_manifest_blocker(manifest: dict, blocker: str | None) -> None:
    """Append a unique blocker to an adaptation manifest.

    Args:
        manifest: Mutable adaptation manifest.
        blocker: Blocker text.

    Returns:
        None.
    """

    blockers = list(manifest.get("blockers") or [])
    _append_unique_text(blockers, blocker)
    manifest["blockers"] = blockers


def _append_unique_text(items: list[str], value: str | None) -> None:
    """Append a non-empty text value only once.

    Args:
        items: Mutable text list.
        value: Candidate value.

    Returns:
        None.
    """

    if value and value not in items:
        items.append(value)


def _ctx_from_run_dir(run_dir: Path) -> RunContext:
    """Build a RunContext from a run directory path.

    Args:
        run_dir: Path like `repo/runs/{run_id}`.

    Returns:
        RunContext for progress reporting.
    """

    return RunContext(run_id=run_dir.name, repo_root=run_dir.parents[1])


def _repo_root_from_run_dir(run_dir: Path) -> Path:
    """Return the repository root for a run directory.

    Args:
        run_dir: Path like `repo/runs/{run_id}`.

    Returns:
        Repository root path used as cwd for repo-relative commands.
    """

    return run_dir.parents[1]


def _find_checkpoint(adapter_dir: Path) -> str | None:
    """Find a checkpoint-like file under the adapter directory."""

    for pattern in ["*.ckpt", "*.pt", "*.pth", "*.safetensors", "checkpoint*"]:
        for path in sorted(adapter_dir.rglob(pattern)):
            if path.is_file():
                return str(path)
    return None


def _path_exists_and_non_empty(path_value: str | None) -> bool:
    """Return whether a path string points to a non-empty file.

    Args:
        path_value: Absolute or relative path string.

    Returns:
        True when the path exists, is a file, and has positive size.
    """

    if not path_value:
        return False
    path = Path(str(path_value)).expanduser()
    return bool(path.exists() and path.is_file() and path.stat().st_size > 0)


def _dataset_has_sample_weight(dataset: dict) -> bool:
    """Return whether any dataset record exposes sample weights.

    Args:
        dataset: Dataset manifest.

    Returns:
        True when train or validation records include sample weights.
    """

    for item in [*dataset.get("train", []), *dataset.get("validation", [])]:
        target = item.get("weak_target", {}) if isinstance(item, dict) else {}
        adapter_target = item.get("adapter_training_target", {}) if isinstance(item, dict) else {}
        if "sample_weight" in item or "sample_weight" in target or "sample_weight" in adapter_target:
            return True
    return False


def _dataset_has_positive_negative_targets(dataset: dict) -> bool:
    """Return whether the dataset exposes positive and negative target roles.

    Args:
        dataset: Dataset manifest.

    Returns:
        True when at least one prefer target and one avoid/negative target exist.
    """

    has_positive = False
    has_negative = False
    for item in [*dataset.get("train", []), *dataset.get("validation", [])]:
        target = item.get("weak_target", {}) if isinstance(item, dict) else {}
        adapter_target = item.get("adapter_training_target", {}) if isinstance(item, dict) else {}
        has_positive = has_positive or bool(target.get("prefer_for_generation") or adapter_target.get("classification_target", {}).get("positive"))
        has_negative = has_negative or bool(
            target.get("avoid_for_generation")
            or target.get("md_preflight_rejected")
            or adapter_target.get("classification_target", {}).get("negative")
        )
    return has_positive and has_negative


def _cleanup_memory() -> None:
    """Release Python and CUDA memory after training attempts."""

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether a path can be represented relative to a parent path.

    Args:
        path: Candidate child path.
        parent: Candidate parent path.

    Returns:
        True when `path.relative_to(parent)` succeeds.
    """

    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _tail_text(value: str | bytes | None, limit: int = 4000) -> str:
    """Return a compact text tail for timeout logs.

    Args:
        value: Subprocess output payload.
        limit: Maximum trailing characters.

    Returns:
        Decoded tail text.
    """

    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-limit:]
    return value[-limit:]


def validate_adapter_checkpoint(
    checkpoint_path: str | Path | None,
    expected_sha256: str | None = None,
    run_dir: Path | str | None = None,
) -> dict:
    """Validate an adapter checkpoint before closure or generation loading.

    Args:
        checkpoint_path: Checkpoint path recorded by training artifacts.
        expected_sha256: Optional expected digest from provenance.
        run_dir: Active run directory for resolving run-relative paths.

    Returns:
        Serializable validation payload with path, size, digest, and blocker.
    """

    result = {
        "schema_version": "adapter-checkpoint-validation-v1",
        "input_path": str(checkpoint_path) if checkpoint_path else None,
        "resolved_path": None,
        "run_relative_path": None,
        "exists": False,
        "is_file": False,
        "non_empty": False,
        "size_bytes": 0,
        "sha256": None,
        "expected_sha256": expected_sha256,
        "sha256_matches": False,
        "valid": False,
        "blocker": None,
    }
    if not checkpoint_path:
        result["blocker"] = "adapter checkpoint path is missing"
        return result
    resolved = resolve_adapter_checkpoint_path(checkpoint_path, run_dir=run_dir)
    result["resolved_path"] = str(resolved)
    run_relative = adapter_checkpoint_run_relative_path(resolved, run_dir=run_dir)
    result["run_relative_path"] = run_relative
    if not resolved.exists():
        result["blocker"] = f"adapter checkpoint does not exist: {resolved}"
        return result
    result["exists"] = True
    result["is_file"] = resolved.is_file()
    if not result["is_file"]:
        result["blocker"] = f"adapter checkpoint is not a file: {resolved}"
        return result
    size_bytes = resolved.stat().st_size
    result["size_bytes"] = size_bytes
    result["non_empty"] = size_bytes > 0
    if size_bytes <= 0:
        result["blocker"] = f"adapter checkpoint is empty: {resolved}"
        return result
    sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
    result["sha256"] = sha256
    result["sha256_matches"] = (not expected_sha256) or sha256 == expected_sha256
    if expected_sha256 and sha256 != expected_sha256:
        result["blocker"] = "adapter checkpoint sha256 does not match recorded provenance"
        return result
    result["valid"] = True
    return result


def inspect_boltz_checkpoint_usage(
    checkpoint_path: str | Path | None,
    expected_sha256: str | None = None,
    run_dir: Path | str | None = None,
) -> dict:
    """Classify whether a checkpoint may be passed to `boltz predict`.

    Args:
        checkpoint_path: Candidate checkpoint path from workflow provenance.
        expected_sha256: Optional expected digest from provenance.
        run_dir: Active run directory for resolving run-relative paths.

    Returns:
        Serializable usage classification. Workflow-local JSON adapter
        checkpoints remain valid training artifacts, but are not native Boltz
        weight files unless their payload explicitly declares direct
        compatibility.
    """

    validation = validate_adapter_checkpoint(
        checkpoint_path,
        expected_sha256=expected_sha256,
        run_dir=run_dir,
    )
    result = {
        "schema_version": "boltz-checkpoint-usage-v1",
        "input_path": str(checkpoint_path) if checkpoint_path else None,
        "resolved_path": validation.get("resolved_path"),
        "run_relative_path": validation.get("run_relative_path"),
        "sha256": validation.get("sha256"),
        "validation": validation,
        "payload_schema_version": None,
        "model_kind": None,
        "artifact_kind": None,
        "workflow_local_adapter_checkpoint": False,
        "native_boltz_checkpoint": False,
        "direct_boltz_predict_checkpoint_compatible": False,
        "boltz_predict_checkpoint_arg_allowed": False,
        "generation_policy": None,
        "artifact_contract": None,
        "blocker": validation.get("blocker"),
    }
    if not validation.get("valid"):
        result["artifact_contract"] = boltz_adapter_artifact_contract(result)
        return result
    resolved = Path(str(validation["resolved_path"]))
    json_like = _checkpoint_looks_like_json_text(resolved)
    payload = _read_checkpoint_json_payload(resolved)
    if payload is None:
        if json_like:
            result.update(
                {
                    "artifact_kind": "invalid_or_non_object_json_checkpoint",
                    "blocker": "checkpoint looks like JSON text but is not a valid JSON object checkpoint",
                }
            )
            result["artifact_contract"] = boltz_adapter_artifact_contract(result)
            return result
        result.update(
            {
                "artifact_kind": "native_or_binary_checkpoint",
                "native_boltz_checkpoint": True,
                "direct_boltz_predict_checkpoint_compatible": True,
                "boltz_predict_checkpoint_arg_allowed": True,
                "blocker": None,
            }
        )
        result["artifact_contract"] = boltz_adapter_artifact_contract(result)
        return result
    schema_version = payload.get("schema_version")
    model_kind = payload.get("model_kind")
    generation_policy = payload.get("generation_policy") if isinstance(payload.get("generation_policy"), dict) else {}
    result.update(
        {
            "payload_schema_version": schema_version,
            "model_kind": model_kind,
            "generation_policy": generation_policy or None,
        }
    )
    is_local_adapter = (
        schema_version == "boltz-local-adapter-checkpoint-v1"
        or model_kind == "boltz_local_adapter_policy"
    )
    native_flag = bool(payload.get("native_boltz_checkpoint") or generation_policy.get("native_boltz_checkpoint"))
    direct_flag = bool(
        payload.get("direct_boltz_predict_checkpoint_compatible")
        or generation_policy.get("direct_boltz_predict_checkpoint_compatible")
    )
    if is_local_adapter:
        result.update(
            {
                "artifact_kind": "workflow_local_adapter_policy",
                "workflow_local_adapter_checkpoint": True,
                "native_boltz_checkpoint": native_flag,
                "direct_boltz_predict_checkpoint_compatible": direct_flag,
                "boltz_predict_checkpoint_arg_allowed": bool(native_flag and direct_flag),
                "blocker": None if bool(native_flag and direct_flag) else (
                    "workflow-local JSON adapter checkpoints are not native Boltz predict checkpoints; "
                    "use them through workflow steering/rerank metadata, not `boltz predict --checkpoint`"
                ),
            }
        )
        result["artifact_contract"] = boltz_adapter_artifact_contract(result)
        return result
    if native_flag or direct_flag:
        result.update(
            {
                "artifact_kind": "json_native_checkpoint",
                "native_boltz_checkpoint": native_flag,
                "direct_boltz_predict_checkpoint_compatible": direct_flag,
                "boltz_predict_checkpoint_arg_allowed": bool(native_flag and direct_flag),
                "blocker": None if bool(native_flag and direct_flag) else "JSON checkpoint did not declare both native and direct Boltz predict compatibility",
            }
        )
        result["artifact_contract"] = boltz_adapter_artifact_contract(result)
        return result
    result.update(
        {
            "artifact_kind": "unknown_json_checkpoint",
            "blocker": "JSON checkpoint is not a recognized native Boltz predict checkpoint",
        }
    )
    result["artifact_contract"] = boltz_adapter_artifact_contract(result)
    return result


def _read_checkpoint_json_payload(path: Path) -> dict | None:
    """Read a checkpoint as JSON when it is a text JSON artifact.

    Args:
        path: Candidate checkpoint path.

    Returns:
        Parsed JSON object, or None when the checkpoint is not JSON text.
    """

    try:
        prefix = path.read_bytes().lstrip()[:1]
        if prefix not in {b"{", b"["}:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, OSError):
        return None
    return payload if isinstance(payload, dict) else None


def _checkpoint_looks_like_json_text(path: Path) -> bool:
    """Return whether a checkpoint begins like JSON text.

    Args:
        path: Candidate checkpoint path.

    Returns:
        True when the first non-whitespace byte is `{` or `[`.
    """

    try:
        return path.read_bytes().lstrip()[:1] in {b"{", b"["}
    except OSError:
        return False


def resolve_adapter_checkpoint_path(checkpoint_path: str | Path, run_dir: Path | str | None = None) -> Path:
    """Resolve an adapter checkpoint path against the active run directory.

    Args:
        checkpoint_path: Absolute or run-relative checkpoint path.
        run_dir: Active run directory used for relative checkpoint paths.

    Returns:
        Resolved filesystem path.
    """

    path = Path(str(checkpoint_path)).expanduser()
    if path.is_absolute():
        return path.resolve()
    if run_dir:
        return (Path(str(run_dir)) / path).resolve()
    return path.resolve()


def adapter_checkpoint_run_relative_path(checkpoint_path: str | Path, run_dir: Path | str | None = None) -> str | None:
    """Return a run-relative checkpoint path when the file is inside run_dir.

    Args:
        checkpoint_path: Checkpoint filesystem path.
        run_dir: Active run directory.

    Returns:
        Run-relative path, or None when unavailable.
    """

    if not run_dir:
        return None
    try:
        return str(Path(str(checkpoint_path)).resolve().relative_to(Path(str(run_dir)).resolve()))
    except ValueError:
        return None


def _bullet_list(items: list[str]) -> str:
    """Render a Markdown bullet list."""

    return "\n".join(f"- {item}" for item in items) if items else "- none"


# End of file: guarded Boltz-2 adaptation preparation and optional training execution.
