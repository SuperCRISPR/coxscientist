from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from project_tool.training.local_training_contracts import (
    LOCAL_BOLTZ_ADAPTER_CHECKPOINT_SCHEMA_VERSION,
    LOCAL_TRAINING_EXIT_CODES,
    build_boltz_local_training_contract,
    file_sha256,
    validate_local_boltz_checkpoint,
)


LOCAL_BOLTZ_TRAINER_NAME = "repo_local_boltz_adapter_trainer"
LOCAL_BOLTZ_TRAINER_VERSION = "boltz-local-adapter-trainer-v1"
MAX_FEATURE_VECTOR_VALUES = 16
MAX_PROFILE_FEATURES = 20


def train_local_boltz_adapter(
    dataset_manifest: str | Path,
    adapter_config: str | Path,
    output_checkpoint: str | Path,
    output_metrics: str | Path | None = None,
) -> dict[str, Any]:
    """Train a repo-local Boltz adapter policy from workflow dataset records.

    Args:
        dataset_manifest: Path to `dataset_manifest.json` produced by DatasetBuilderAgent.
        adapter_config: Path to `adapter_config.json` produced by BoltzFineTuneAgent.
        output_checkpoint: Required checkpoint JSON path to write.
        output_metrics: Optional metrics JSON path to write.

    Returns:
        Serializable training result with exit code, paths, metrics, and blockers.
    """

    start_time = time.time()
    checkpoint_path = Path(output_checkpoint).expanduser().resolve()
    metrics_path = Path(output_metrics).expanduser().resolve() if output_metrics else checkpoint_path.with_name("adapter_training_metrics.json")
    stdout_log_path = checkpoint_path.parent / "train_stdout.log"
    stderr_log_path = checkpoint_path.parent / "train_stderr.log"
    trace_lines: list[str] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(message: str) -> None:
        """Print and retain one local trainer progress message.

        Args:
            message: Message to print to terminal/stdout.

        Returns:
            None.
        """

        rendered = f"[train_boltz:local] {message}"
        trace_lines.append(rendered)
        print(rendered, flush=True)

    try:
        emit("step=load_inputs status=started")
        dataset_path = Path(dataset_manifest).expanduser().resolve()
        config_path = Path(adapter_config).expanduser().resolve()
        dataset = _read_required_json(dataset_path, "dataset manifest")
        config = _read_required_json(config_path, "adapter config")
        contract = build_boltz_local_training_contract(dataset_path, config_path, checkpoint_path, metrics_path)
        train_records = _record_list(dataset.get("train"))
        validation_records = _record_list(dataset.get("validation"))
        all_records = train_records + validation_records
        if not train_records:
            return _fail_training(
                exit_code=3,
                status="no_trainable_examples",
                blocker="dataset manifest has no train records",
                metrics_path=metrics_path,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
                trace_lines=trace_lines,
                started_at=start_time,
                dataset_path=dataset_path,
                config_path=config_path,
            )
        feature_names = _build_feature_names(all_records)
        train_examples = _examples_from_records(train_records, feature_names)
        validation_examples = _examples_from_records(validation_records, feature_names)
        trainable_examples = [example for example in train_examples if example["weight"] > 0.0]
        if not trainable_examples:
            return _fail_training(
                exit_code=3,
                status="no_trainable_examples",
                blocker="all train records have zero adapter loss weight",
                metrics_path=metrics_path,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
                trace_lines=trace_lines,
                started_at=start_time,
                dataset_path=dataset_path,
                config_path=config_path,
            )

        emit(
            "step=fit_model status=started "
            f"train={len(trainable_examples)} validation={len(validation_examples)} features={len(feature_names)}"
        )
        normalized_train, normalization = _normalize_examples(trainable_examples)
        normalized_validation = _apply_normalization(validation_examples, normalization)
        training_config = _training_config(config)
        fitted = _fit_weighted_logistic_policy(normalized_train, normalized_validation, training_config, emit)
        metrics = _build_metrics(
            dataset=dataset,
            config=config,
            train_examples=normalized_train,
            validation_examples=normalized_validation,
            fitted=fitted,
            feature_names=feature_names,
            dataset_path=dataset_path,
            config_path=config_path,
            started_at=start_time,
        )
        checkpoint_payload = _build_checkpoint_payload(
            dataset=dataset,
            config=config,
            contract=contract,
            feature_names=feature_names,
            normalization=normalization,
            fitted=fitted,
            metrics=metrics,
            dataset_path=dataset_path,
            config_path=config_path,
        )
        emit("step=write_artifacts status=started")
        checkpoint_path.write_text(json.dumps(checkpoint_payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        checkpoint_sha256 = file_sha256(checkpoint_path)
        metrics["checkpoint"] = {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha256,
            "schema_version": LOCAL_BOLTZ_ADAPTER_CHECKPOINT_SCHEMA_VERSION,
        }
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        validation = validate_local_boltz_checkpoint(checkpoint_path)
        if not validation.get("valid"):
            return _fail_training(
                exit_code=5,
                status="output_validation_failed",
                blocker=str(validation.get("blocker") or "local Boltz checkpoint validation failed"),
                metrics_path=metrics_path,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
                trace_lines=trace_lines,
                started_at=start_time,
                dataset_path=dataset_path,
                config_path=config_path,
                extra_metrics={"checkpoint_validation": validation},
            )
        emit(f"step=complete status=succeeded checkpoint_sha256={checkpoint_sha256}")
        _finalize_direct_logs(stdout_log_path, stderr_log_path, trace_lines)
        return {
            "schema_version": "boltz-local-training-result-v1",
            "status": "succeeded",
            "exit_code": 0,
            "exit_label": LOCAL_TRAINING_EXIT_CODES[0],
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "metrics_path": str(metrics_path),
            "validation": validation,
            "train_count": metrics["data"]["train_count"],
            "validation_count": metrics["data"]["validation_count"],
            "elapsed_seconds": round(time.time() - start_time, 3),
            "blockers": [],
        }
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return _fail_training(
            exit_code=2,
            status="invalid_arguments_or_missing_inputs",
            blocker=f"{type(exc).__name__}: {exc}",
            metrics_path=metrics_path,
            stdout_log_path=stdout_log_path,
            stderr_log_path=stderr_log_path,
            trace_lines=trace_lines,
            started_at=start_time,
            dataset_path=Path(dataset_manifest),
            config_path=Path(adapter_config),
        )
    except Exception as exc:
        return _fail_training(
            exit_code=4,
            status="training_failed",
            blocker=f"{type(exc).__name__}: {exc}",
            metrics_path=metrics_path,
            stdout_log_path=stdout_log_path,
            stderr_log_path=stderr_log_path,
            trace_lines=trace_lines,
            started_at=start_time,
            dataset_path=Path(dataset_manifest),
            config_path=Path(adapter_config),
        )


def run_cli(argv: list[str] | None = None) -> int:
    """Run the local Boltz adapter trainer as a command-line program.

    Args:
        argv: Optional argument list for tests or direct embedding.

    Returns:
        Integer process exit code.
    """

    parser = argparse.ArgumentParser(description="Train a repo-local Boltz adapter checkpoint from workflow labels.")
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--adapter-config", required=True)
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--output-metrics", default=None)
    args = parser.parse_args(argv)
    result = train_local_boltz_adapter(
        dataset_manifest=args.dataset_manifest,
        adapter_config=args.adapter_config,
        output_checkpoint=args.output_checkpoint,
        output_metrics=args.output_metrics,
    )
    if result.get("status") != "succeeded":
        print(f"[train_boltz:local] failed blockers={result.get('blockers')}", flush=True)
    return int(result.get("exit_code", 4))


def _read_required_json(path: Path, label: str) -> dict[str, Any]:
    """Read a required JSON object.

    Args:
        path: JSON path to read.
        label: Human-readable input label.

    Returns:
        Parsed JSON object.

    Raises:
        FileNotFoundError: If the path is missing or empty.
        ValueError: If the JSON payload is not an object.
    """

    if not path.exists() or not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"{label} is missing or empty: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def _record_list(value: Any) -> list[dict[str, Any]]:
    """Normalize a dataset record list.

    Args:
        value: Candidate list payload.

    Returns:
        List containing only dictionary records.
    """

    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _build_feature_names(records: list[dict[str, Any]]) -> list[str]:
    """Build deterministic feature names from train and validation records.

    Args:
        records: Dataset records used to discover categorical and profile keys.

    Returns:
        Ordered feature-name list.
    """

    base_features = [
        "sequence_length_scaled",
        "has_cif_path",
        "target_confidence",
        "target_sample_weight",
        "target_stability_score",
        "state_occupancy",
        "delta_g_proxy",
        "transition_proxy",
        "precision_risk_state",
        "low_support_state",
        "flag_stable_basin",
        "flag_near_fel_minimum",
        "flag_transition_path",
        "flag_high_uncertainty",
        "flag_coverage_gap",
    ]
    vector_features = [f"feature_vector_{index:02d}" for index in range(MAX_FEATURE_VECTOR_VALUES)]
    profile_keys = sorted(
        {
            str(key)
            for record in records
            for key, value in _as_dict(record.get("feature_profile")).items()
            if _is_number(value)
        }
    )[:MAX_PROFILE_FEATURES]
    region_values = sorted({str(record.get("mesoscopic_region")) for record in records if record.get("mesoscopic_region")})
    source_values = sorted({str(record.get("weak_label_source")) for record in records if record.get("weak_label_source")})
    backend_values = sorted({str(record.get("backend")) for record in records if record.get("backend")})
    categorical_features = (
        [f"region::{value}" for value in region_values]
        + [f"label_source::{value}" for value in source_values]
        + [f"backend::{value}" for value in backend_values]
    )
    profile_features = [f"profile::{key}" for key in profile_keys]
    return base_features + vector_features + profile_features + categorical_features


def _examples_from_records(records: list[dict[str, Any]], feature_names: list[str]) -> list[dict[str, Any]]:
    """Convert dataset records into supervised examples.

    Args:
        records: Dataset records with adapter training targets.
        feature_names: Ordered feature names.

    Returns:
        Example dictionaries containing feature vectors, labels, weights, and provenance.
    """

    examples = []
    for record in records:
        target = _as_dict(record.get("adapter_training_target"))
        role = str(target.get("target_role") or "ignore")
        label = _target_label(role, target)
        weight = max(0.0, _safe_float(target.get("loss_weight"), _safe_float(target.get("sample_weight"), 0.0)))
        if role == "explore":
            weight *= 0.5
        features = _features_for_record(record, feature_names)
        examples.append(
            {
                "features": features,
                "label": label,
                "weight": round(weight, 6),
                "target_role": role,
                "candidate_id": record.get("candidate_id"),
                "problem_id": record.get("problem_id"),
            }
        )
    return examples


def _target_label(role: str, target: dict[str, Any]) -> float:
    """Resolve one supervised label from adapter target semantics.

    Args:
        role: Adapter target role.
        target: Adapter target dictionary.

    Returns:
        Float label in `[0, 1]` for weighted logistic regression.
    """

    explicit = target.get("positive_negative_label")
    if explicit in {0, 1}:
        return float(explicit)
    if role in {"positive", "weak_positive"}:
        return 1.0
    if role == "negative":
        return 0.0
    if role == "explore":
        return 0.55
    return 0.5


def _features_for_record(record: dict[str, Any], feature_names: list[str]) -> list[float]:
    """Extract a deterministic numeric feature vector for one record.

    Args:
        record: Dataset record.
        feature_names: Ordered feature names.

    Returns:
        Numeric feature vector aligned to `feature_names`.
    """

    target = _as_dict(record.get("adapter_training_target"))
    weak_target = _as_dict(record.get("weak_target"))
    physical_flags = _as_dict(target.get("physical_flags"))
    feature_vector = _numeric_list(record.get("feature_vector"))[:MAX_FEATURE_VECTOR_VALUES]
    feature_profile = _as_dict(record.get("feature_profile"))
    values = {
        "sequence_length_scaled": _safe_float(record.get("sequence_length"), len(str(record.get("sequence") or ""))) / 1000.0,
        "has_cif_path": 1.0 if record.get("cif_path") else 0.0,
        "target_confidence": _safe_float(target.get("confidence"), _safe_float(weak_target.get("confidence"), 0.0)),
        "target_sample_weight": _safe_float(target.get("sample_weight"), _safe_float(record.get("sample_weight"), 0.0)),
        "target_stability_score": _safe_float(target.get("stability_score"), _safe_float(weak_target.get("stability_score"), 0.0)),
        "state_occupancy": _safe_float(physical_flags.get("state_occupancy"), _safe_float(record.get("state_occupancy"), 0.0)),
        "delta_g_proxy": _safe_float(physical_flags.get("delta_g_proxy"), _safe_float(record.get("delta_g_proxy"), 0.0)),
        "transition_proxy": _safe_float(physical_flags.get("transition_proxy"), _safe_float(record.get("transition_proxy"), 0.0)),
        "precision_risk_state": 1.0 if physical_flags.get("precision_risk_state") or record.get("precision_risk_state") else 0.0,
        "low_support_state": 1.0 if physical_flags.get("low_support_state") or record.get("low_support_state") else 0.0,
        "flag_stable_basin": 1.0 if physical_flags.get("stable_basin") or weak_target.get("stable_basin") else 0.0,
        "flag_near_fel_minimum": 1.0 if physical_flags.get("near_fel_minimum") or weak_target.get("near_fel_minimum") else 0.0,
        "flag_transition_path": 1.0 if physical_flags.get("transition_path") or weak_target.get("transition_path") else 0.0,
        "flag_high_uncertainty": 1.0 if physical_flags.get("high_uncertainty") or weak_target.get("high_uncertainty") else 0.0,
        "flag_coverage_gap": 1.0 if physical_flags.get("coverage_gap") or weak_target.get("coverage_gap") else 0.0,
    }
    for index in range(MAX_FEATURE_VECTOR_VALUES):
        values[f"feature_vector_{index:02d}"] = feature_vector[index] if index < len(feature_vector) else 0.0
    for key, value in feature_profile.items():
        if _is_number(value):
            values[f"profile::{key}"] = _safe_float(value, 0.0)
    region = str(record.get("mesoscopic_region") or "")
    label_source = str(record.get("weak_label_source") or "")
    backend = str(record.get("backend") or "")
    values[f"region::{region}"] = 1.0
    values[f"label_source::{label_source}"] = 1.0
    values[f"backend::{backend}"] = 1.0
    return [round(_safe_float(values.get(name), 0.0), 8) for name in feature_names]


def _normalize_examples(examples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize examples with train-set mean and standard deviation.

    Args:
        examples: Training examples with raw features.

    Returns:
        Tuple of normalized examples and normalization payload.
    """

    feature_count = len(examples[0]["features"])
    means = []
    standard_deviations = []
    for index in range(feature_count):
        column = [float(example["features"][index]) for example in examples]
        mean_value = sum(column) / len(column)
        spread = statistics.pstdev(column) if len(column) > 1 else 0.0
        means.append(mean_value)
        standard_deviations.append(spread if spread > 1e-8 else 1.0)
    normalization = {
        "mean": [round(value, 8) for value in means],
        "std": [round(value, 8) for value in standard_deviations],
    }
    return _apply_normalization(examples, normalization), normalization


def _apply_normalization(examples: list[dict[str, Any]], normalization: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply a stored normalization payload to examples.

    Args:
        examples: Examples with raw features.
        normalization: Mean and standard-deviation payload.

    Returns:
        New examples with normalized features.
    """

    means = [float(value) for value in normalization.get("mean", [])]
    standard_deviations = [float(value) if float(value) > 1e-8 else 1.0 for value in normalization.get("std", [])]
    normalized = []
    for example in examples:
        features = [
            round((float(value) - means[index]) / standard_deviations[index], 8)
            for index, value in enumerate(example["features"])
        ]
        normalized.append({**example, "features": features})
    return normalized


def _training_config(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve bounded local trainer hyperparameters.

    Args:
        config: Adapter configuration payload.

    Returns:
        Training hyperparameter dictionary.
    """

    return {
        "max_steps": max(10, min(2000, int(config.get("max_steps", 80) or 80))),
        "learning_rate": max(0.001, min(1.0, float(config.get("local_adapter_learning_rate", 0.05) or 0.05))),
        "l2": max(0.0, min(1.0, float(config.get("local_adapter_l2", 0.001) or 0.001))),
        "log_every": max(1, int(config.get("local_adapter_log_every", 20) or 20)),
    }


def _fit_weighted_logistic_policy(
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    config: dict[str, Any],
    emit,
) -> dict[str, Any]:
    """Fit a weighted logistic policy using full-batch gradient descent.

    Args:
        train_examples: Normalized training examples.
        validation_examples: Normalized validation examples.
        config: Training hyperparameters.
        emit: Progress callback.

    Returns:
        Fitted parameters and loss history.
    """

    feature_count = len(train_examples[0]["features"])
    weights = [0.0 for _ in range(feature_count)]
    intercept = _logit(_weighted_mean_label(train_examples))
    loss_history = []
    max_steps = int(config["max_steps"])
    learning_rate = float(config["learning_rate"])
    l2_value = float(config["l2"])
    log_every = int(config["log_every"])
    total_weight = max(1e-8, sum(float(example["weight"]) for example in train_examples))
    for step in range(1, max_steps + 1):
        gradient_weights = [0.0 for _ in range(feature_count)]
        gradient_intercept = 0.0
        for example in train_examples:
            prediction = _sigmoid(intercept + _dot(weights, example["features"]))
            error = (prediction - float(example["label"])) * float(example["weight"])
            gradient_intercept += error
            for index, value in enumerate(example["features"]):
                gradient_weights[index] += error * float(value)
        gradient_intercept /= total_weight
        intercept -= learning_rate * gradient_intercept
        for index in range(feature_count):
            gradient = gradient_weights[index] / total_weight + l2_value * weights[index]
            weights[index] -= learning_rate * gradient
        if step == 1 or step == max_steps or step % log_every == 0:
            train_loss = _weighted_loss(train_examples, weights, intercept, l2_value)
            validation_loss = _weighted_loss(validation_examples, weights, intercept, l2_value) if validation_examples else None
            loss_history.append(
                {
                    "step": step,
                    "train_loss": round(train_loss, 6),
                    "validation_loss": round(validation_loss, 6) if validation_loss is not None else None,
                }
            )
            if validation_loss is None:
                emit(
                    f"step=fit_model progress={step}/{max_steps} "
                    f"train_loss={train_loss:.6f} validation_loss=none"
                )
            else:
                emit(
                    f"step=fit_model progress={step}/{max_steps} "
                    f"train_loss={train_loss:.6f} validation_loss={validation_loss:.6f}"
                )
    return {
        "weights": [round(value, 10) for value in weights],
        "intercept": round(intercept, 10),
        "loss_history": loss_history,
        "hyperparameters": config,
    }


def _build_metrics(
    *,
    dataset: dict[str, Any],
    config: dict[str, Any],
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    fitted: dict[str, Any],
    feature_names: list[str],
    dataset_path: Path,
    config_path: Path,
    started_at: float,
) -> dict[str, Any]:
    """Build training metrics for the local Boltz adapter.

    Args:
        dataset: Dataset manifest payload.
        config: Adapter configuration payload.
        train_examples: Normalized training examples.
        validation_examples: Normalized validation examples.
        fitted: Fitted model payload.
        feature_names: Ordered feature names.
        dataset_path: Dataset manifest path.
        config_path: Adapter config path.
        started_at: Start timestamp.

    Returns:
        Metrics JSON payload.
    """

    weights = fitted["weights"]
    intercept = float(fitted["intercept"])
    l2_value = float(fitted["hyperparameters"]["l2"])
    return {
        "schema_version": "boltz-local-adapter-training-metrics-v1",
        "trainer": LOCAL_BOLTZ_TRAINER_NAME,
        "trainer_version": LOCAL_BOLTZ_TRAINER_VERSION,
        "status": "succeeded",
        "data": {
            "dataset_manifest": str(dataset_path),
            "dataset_sha256": file_sha256(dataset_path),
            "adapter_config": str(config_path),
            "adapter_config_sha256": file_sha256(config_path),
            "dataset_schema_version": dataset.get("schema_version"),
            "dataset_mode": dataset.get("dataset_mode", "active_iteration"),
            "record_count": dataset.get("record_count"),
            "train_count": len(train_examples),
            "validation_count": len(validation_examples),
            "label_sources": dataset.get("label_sources", []),
            "adapter_target_summary": dataset.get("adapter_target_summary", {}),
        },
        "model": {
            "feature_count": len(feature_names),
            "objective": "weighted_logistic_adapter_policy",
            "base_model": config.get("base_model", "boltz2"),
            "method": config.get("method", "lora_or_adapter"),
            "native_boltz_checkpoint": False,
        },
        "performance": {
            "train_loss": round(_weighted_loss(train_examples, weights, intercept, l2_value), 6),
            "validation_loss": round(_weighted_loss(validation_examples, weights, intercept, l2_value), 6) if validation_examples else None,
            "train_binary_accuracy": _binary_accuracy(train_examples, weights, intercept),
            "validation_binary_accuracy": _binary_accuracy(validation_examples, weights, intercept) if validation_examples else None,
            "loss_history": fitted.get("loss_history", []),
        },
        "runtime": {
            "elapsed_seconds": round(time.time() - started_at, 3),
            "max_steps": fitted["hyperparameters"]["max_steps"],
        },
    }


def _build_checkpoint_payload(
    *,
    dataset: dict[str, Any],
    config: dict[str, Any],
    contract: dict[str, Any],
    feature_names: list[str],
    normalization: dict[str, Any],
    fitted: dict[str, Any],
    metrics: dict[str, Any],
    dataset_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Build the checkpoint JSON payload.

    Args:
        dataset: Dataset manifest payload.
        config: Adapter config payload.
        contract: Local training contract.
        feature_names: Ordered feature names.
        normalization: Feature normalization payload.
        fitted: Fitted model parameters.
        metrics: Metrics payload.
        dataset_path: Dataset manifest path.
        config_path: Adapter config path.

    Returns:
        Checkpoint JSON object with required local schema fields.
    """

    return {
        "schema_version": LOCAL_BOLTZ_ADAPTER_CHECKPOINT_SCHEMA_VERSION,
        "artifact_contract": {
            "schema_version": "boltz-adapter-artifact-contract-v1",
            "artifact_kind": "workflow_local_adapter_policy",
            "contract_label": "workflow-local steering/rerank policy",
            "generation_consumption_mode": "workflow_local_steering_rerank_policy",
            "workflow_local_policy_artifact": True,
            "native_boltz_checkpoint": False,
            "direct_boltz_predict_checkpoint_compatible": False,
            "boltz_predict_checkpoint_arg_allowed": False,
            "native_boltz_model_updated": False,
            "must_not_claim_native_finetune": True,
            "allowed_claim": (
                "Workflow-local steering/rerank policy may be claimed; native Boltz model finetune must not be claimed."
            ),
        },
        "trainer": {
            "name": LOCAL_BOLTZ_TRAINER_NAME,
            "version": LOCAL_BOLTZ_TRAINER_VERSION,
            "backend": "repo_local_python",
            "external_command_required": False,
        },
        "model_kind": "boltz_local_adapter_policy",
        "base_model": config.get("base_model", "boltz2"),
        "trained_on": {
            "dataset_manifest": str(dataset_path),
            "dataset_sha256": file_sha256(dataset_path),
            "adapter_config": str(config_path),
            "adapter_config_sha256": file_sha256(config_path),
            "iteration": dataset.get("iteration"),
            "dataset_mode": dataset.get("dataset_mode", "active_iteration"),
            "record_count": dataset.get("record_count"),
            "train_count": metrics["data"]["train_count"],
            "validation_count": metrics["data"]["validation_count"],
            "label_sources": dataset.get("label_sources", []),
        },
        "feature_names": feature_names,
        "parameters": {
            "objective": "weighted_logistic_adapter_policy",
            "intercept": fitted["intercept"],
            "weights": fitted["weights"],
            "normalization": normalization,
            "hyperparameters": fitted["hyperparameters"],
        },
        "generation_policy": {
            "policy_type": "score_and_steer",
            "score_formula": "sigmoid(intercept + dot(weights, normalized_features))",
            "prefer_threshold": 0.65,
            "avoid_threshold": 0.35,
            "explore_band": [0.45, 0.65],
            "native_boltz_checkpoint": False,
            "direct_boltz_predict_checkpoint_compatible": False,
            "intended_workflow_use": (
                "Use as a workflow-local Boltz generation steering adapter; do not pass this JSON "
                "directly to `boltz predict --checkpoint` as a native Boltz weight file."
            ),
        },
        "metrics": metrics,
        "contract": contract,
    }


def _fail_training(
    *,
    exit_code: int,
    status: str,
    blocker: str,
    metrics_path: Path,
    stdout_log_path: Path,
    stderr_log_path: Path,
    trace_lines: list[str],
    started_at: float,
    dataset_path: Path,
    config_path: Path,
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write failure diagnostics and return a failed training result.

    Args:
        exit_code: Local trainer exit code.
        status: Failure status label.
        blocker: Primary blocker text.
        metrics_path: Metrics output path.
        stdout_log_path: Stdout log path.
        stderr_log_path: Stderr log path.
        trace_lines: Retained progress messages.
        started_at: Start timestamp.
        dataset_path: Dataset manifest path.
        config_path: Adapter config path.
        extra_metrics: Optional extra diagnostics.

    Returns:
        Failed result payload.
    """

    failure_metrics = {
        "schema_version": "boltz-local-adapter-training-metrics-v1",
        "trainer": LOCAL_BOLTZ_TRAINER_NAME,
        "trainer_version": LOCAL_BOLTZ_TRAINER_VERSION,
        "status": status,
        "exit_code": exit_code,
        "exit_label": LOCAL_TRAINING_EXIT_CODES.get(exit_code, "unknown"),
        "blockers": [blocker],
        "data": {
            "dataset_manifest": str(dataset_path),
            "adapter_config": str(config_path),
        },
        "runtime": {
            "elapsed_seconds": round(time.time() - started_at, 3),
        },
    }
    if extra_metrics:
        failure_metrics.update(extra_metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(failure_metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    trace_lines.append(f"[train_boltz:local] step=failed status={status} blocker={blocker}")
    _finalize_direct_logs(stdout_log_path, stderr_log_path, trace_lines, stderr_text=blocker)
    return {
        "schema_version": "boltz-local-training-result-v1",
        "status": status,
        "exit_code": exit_code,
        "exit_label": LOCAL_TRAINING_EXIT_CODES.get(exit_code, "unknown"),
        "metrics_path": str(metrics_path),
        "blockers": [blocker],
        "elapsed_seconds": round(time.time() - started_at, 3),
    }


def _finalize_direct_logs(
    stdout_log_path: Path,
    stderr_log_path: Path,
    trace_lines: list[str],
    stderr_text: str | None = None,
) -> None:
    """Ensure local trainer stdout/stderr audit files exist.

    Args:
        stdout_log_path: Path to stdout log.
        stderr_log_path: Path to stderr log.
        trace_lines: Retained progress messages.
        stderr_text: Optional stderr text.

    Returns:
        None.
    """

    stdout_log_path.parent.mkdir(parents=True, exist_ok=True)
    if not stdout_log_path.exists() or stdout_log_path.stat().st_size == 0:
        stdout_log_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    stderr_log_path.write_text((stderr_text or "") + ("\n" if stderr_text else ""), encoding="utf-8")


def _weighted_loss(examples: list[dict[str, Any]], weights: list[float], intercept: float, l2_value: float) -> float:
    """Compute weighted logistic cross-entropy.

    Args:
        examples: Normalized examples.
        weights: Model weights.
        intercept: Model intercept.
        l2_value: L2 penalty.

    Returns:
        Weighted loss value.
    """

    if not examples:
        return 0.0
    total_weight = max(1e-8, sum(float(example["weight"]) for example in examples))
    loss_value = 0.0
    for example in examples:
        prediction = min(1.0 - 1e-8, max(1e-8, _sigmoid(intercept + _dot(weights, example["features"]))))
        label = float(example["label"])
        loss_value += float(example["weight"]) * (-(label * math.log(prediction) + (1.0 - label) * math.log(1.0 - prediction)))
    penalty = 0.5 * l2_value * sum(weight * weight for weight in weights)
    return loss_value / total_weight + penalty


def _binary_accuracy(examples: list[dict[str, Any]], weights: list[float], intercept: float) -> float | None:
    """Compute binary accuracy for positive/negative records.

    Args:
        examples: Normalized examples.
        weights: Model weights.
        intercept: Model intercept.

    Returns:
        Accuracy or None when no binary records exist.
    """

    binary_examples = [example for example in examples if float(example["label"]) in {0.0, 1.0} and float(example["weight"]) > 0.0]
    if not binary_examples:
        return None
    correct = 0
    for example in binary_examples:
        prediction = 1.0 if _sigmoid(intercept + _dot(weights, example["features"])) >= 0.5 else 0.0
        if prediction == float(example["label"]):
            correct += 1
    return round(correct / len(binary_examples), 6)


def _weighted_mean_label(examples: list[dict[str, Any]]) -> float:
    """Compute the weighted mean supervised label.

    Args:
        examples: Training examples.

    Returns:
        Weighted label mean clipped away from 0 and 1.
    """

    total_weight = max(1e-8, sum(float(example["weight"]) for example in examples))
    mean_value = sum(float(example["label"]) * float(example["weight"]) for example in examples) / total_weight
    return min(1.0 - 1e-4, max(1e-4, mean_value))


def _dot(weights: list[float], features: list[float]) -> float:
    """Compute a dot product.

    Args:
        weights: Model weights.
        features: Feature vector.

    Returns:
        Dot product.
    """

    return sum(weight * value for weight, value in zip(weights, features))


def _sigmoid(value: float) -> float:
    """Compute a numerically stable sigmoid.

    Args:
        value: Raw model score.

    Returns:
        Sigmoid probability.
    """

    if value >= 0:
        exponent = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + exponent)
    exponent = math.exp(max(value, -60.0))
    return exponent / (1.0 + exponent)


def _logit(value: float) -> float:
    """Compute a clipped logit.

    Args:
        value: Probability value.

    Returns:
        Logit value.
    """

    clipped = min(1.0 - 1e-6, max(1e-6, value))
    return math.log(clipped / (1.0 - clipped))


def _as_dict(value: Any) -> dict[str, Any]:
    """Return a dictionary payload or an empty dictionary.

    Args:
        value: Candidate object.

    Returns:
        Dictionary payload.
    """

    return value if isinstance(value, dict) else {}


def _numeric_list(value: Any) -> list[float]:
    """Return numeric values from a candidate list.

    Args:
        value: Candidate list.

    Returns:
        Numeric list.
    """

    if not isinstance(value, list):
        return []
    numbers = []
    for item in value:
        if _is_number(item):
            numbers.append(_safe_float(item, 0.0))
    return numbers


def _is_number(value: Any) -> bool:
    """Return whether a value can be interpreted as a finite number.

    Args:
        value: Candidate value.

    Returns:
        True for finite numeric values.
    """

    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _safe_float(value: Any, default: float) -> float:
    """Convert a value to float with fallback.

    Args:
        value: Candidate value.
        default: Fallback value.

    Returns:
        Float value.
    """

    try:
        converted = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(converted):
        return float(default)
    return converted


if __name__ == "__main__":
    raise SystemExit(run_cli())


# End of file: trains a real repo-local Boltz adapter scoring checkpoint from workflow dataset records.
