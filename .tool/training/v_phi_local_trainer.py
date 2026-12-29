from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

from project_tool.training.local_training_contracts import (
    LOCAL_TRAINING_EXIT_CODES,
    LOCAL_V_PHI_MODEL_SCHEMA_VERSION,
    build_v_phi_local_training_contract,
    file_sha256,
    validate_local_v_phi_model,
)


LOCAL_V_PHI_TRAINER_NAME = "repo_local_v_phi_trainer"
LOCAL_V_PHI_TRAINER_VERSION = "v-phi-local-trainer-v1"
MAX_FEATURE_VECTOR_VALUES = 16
MAX_PROFILE_FEATURES = 20


def train_local_v_phi_model(
    training_data: str | Path,
    output_model: str | Path,
    output_metrics: str | Path | None = None,
) -> dict[str, Any]:
    """Train a repo-local V_phi bias model from workflow V_phi examples.

    Args:
        training_data: JSONL file produced by `build_v_phi_artifacts()`.
        output_model: Required local V_phi model JSON path to write.
        output_metrics: Optional metrics JSON path to write.

    Returns:
        Serializable training result with exit code, paths, validation, and blockers.
    """

    started_at = time.time()
    model_path = Path(output_model).expanduser().resolve()
    metrics_path = Path(output_metrics).expanduser().resolve() if output_metrics else model_path.with_name("v_phi_training_metrics.json")
    stdout_log_path = model_path.parent / "v_phi_train_stdout.log"
    stderr_log_path = model_path.parent / "v_phi_train_stderr.log"
    trace_lines: list[str] = []
    model_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(message: str) -> None:
        """Print and retain one local V_phi trainer progress message.

        Args:
            message: Progress message body.

        Returns:
            None.
        """

        rendered = f"[train_v_phi:local] {message}"
        trace_lines.append(rendered)
        print(rendered, flush=True)

    try:
        emit("step=load_inputs status=started")
        data_path = Path(training_data).expanduser().resolve()
        records = _read_required_jsonl(data_path, "V_phi training data")
        contract = build_v_phi_local_training_contract(data_path, model_path, metrics_path)
        feature_names = _build_feature_names(records)
        examples = _examples_from_records(records, feature_names)
        if not examples:
            return _fail_training(
                exit_code=3,
                status="no_trainable_examples",
                blocker="V_phi training data has no records with numeric target_bias",
                metrics_path=metrics_path,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
                trace_lines=trace_lines,
                started_at=started_at,
                training_data_path=data_path,
            )
        train_examples, validation_examples = _split_examples(examples)
        trainable_examples = [example for example in train_examples if float(example["weight"]) > 0.0]
        if not trainable_examples:
            return _fail_training(
                exit_code=3,
                status="no_trainable_examples",
                blocker="all V_phi examples have zero training weight",
                metrics_path=metrics_path,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
                trace_lines=trace_lines,
                started_at=started_at,
                training_data_path=data_path,
            )

        emit(
            "step=fit_model status=started "
            f"train={len(trainable_examples)} validation={len(validation_examples)} features={len(feature_names)}"
        )
        normalized_train, normalization = _normalize_examples(trainable_examples)
        normalized_validation = _apply_normalization(validation_examples, normalization)
        training_config = _training_config_from_env()
        fitted = _fit_weighted_ridge_model(normalized_train, normalized_validation, training_config, emit)
        metrics = _build_metrics(
            records=records,
            examples=examples,
            train_examples=normalized_train,
            validation_examples=normalized_validation,
            fitted=fitted,
            feature_names=feature_names,
            training_data_path=data_path,
            started_at=started_at,
        )
        model_payload = _build_model_payload(
            contract=contract,
            records=records,
            feature_names=feature_names,
            normalization=normalization,
            fitted=fitted,
            metrics=metrics,
            training_data_path=data_path,
        )
        emit("step=write_artifacts status=started")
        model_path.write_text(json.dumps(model_payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        model_sha256 = file_sha256(model_path)
        validation = validate_local_v_phi_model(model_path)
        metrics["model"] = {
            "path": str(model_path),
            "sha256": model_sha256,
            "schema_version": LOCAL_V_PHI_MODEL_SCHEMA_VERSION,
            "validation": validation,
        }
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        if not validation.get("valid"):
            return _fail_training(
                exit_code=5,
                status="output_validation_failed",
                blocker=str(validation.get("blocker") or "local V_phi model validation failed"),
                metrics_path=metrics_path,
                stdout_log_path=stdout_log_path,
                stderr_log_path=stderr_log_path,
                trace_lines=trace_lines,
                started_at=started_at,
                training_data_path=data_path,
                extra_metrics={"model_validation": validation},
            )
        emit(f"step=complete status=succeeded model_sha256={model_sha256}")
        _finalize_direct_logs(stdout_log_path, stderr_log_path, trace_lines)
        return {
            "schema_version": "v-phi-local-training-result-v1",
            "status": "succeeded",
            "exit_code": 0,
            "exit_label": LOCAL_TRAINING_EXIT_CODES[0],
            "model_path": str(model_path),
            "model_sha256": model_sha256,
            "metrics_path": str(metrics_path),
            "validation": validation,
            "train_count": metrics["data"]["train_count"],
            "validation_count": metrics["data"]["validation_count"],
            "elapsed_seconds": round(time.time() - started_at, 3),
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
            started_at=started_at,
            training_data_path=Path(training_data),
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
            started_at=started_at,
            training_data_path=Path(training_data),
        )


def run_cli(argv: list[str] | None = None) -> int:
    """Run the local V_phi trainer as a command-line program.

    Args:
        argv: Optional argument list for tests or direct embedding.

    Returns:
        Integer process exit code.
    """

    parser = argparse.ArgumentParser(description="Train a repo-local V_phi model from workflow labels.")
    parser.add_argument("--training-data", required=True)
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--output-metrics", default=None)
    args = parser.parse_args(argv)
    result = train_local_v_phi_model(
        training_data=args.training_data,
        output_model=args.output_model,
        output_metrics=args.output_metrics,
    )
    if result.get("status") != "succeeded":
        print(f"[train_v_phi:local] failed blockers={result.get('blockers')}", flush=True)
    return int(result.get("exit_code", 4))


def _read_required_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    """Read a required JSONL file containing object records.

    Args:
        path: JSONL path to read.
        label: Human-readable input label.

    Returns:
        List of parsed object records.

    Raises:
        FileNotFoundError: If the path is missing or empty.
        ValueError: If any non-empty row is not a JSON object.
    """

    if not path.exists() or not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"{label} is missing or empty: {path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f"{label} line {line_number} must be a JSON object")
        records.append(payload)
    if not records:
        raise FileNotFoundError(f"{label} has no non-empty records: {path}")
    return records


def _build_feature_names(records: list[dict[str, Any]]) -> list[str]:
    """Build deterministic feature names from V_phi records.

    Args:
        records: Training records used to discover categorical and profile keys.

    Returns:
        Ordered feature-name list.
    """

    base_features = [
        "stable_after_relaxation",
        "confidence",
        "trajectory_rmsd_final_nm",
        "trajectory_rg_final_nm",
        "trajectory_rmsd_drift_nm",
        "trajectory_rg_drift_nm",
        "potential_energy_delta",
        "state_occupancy",
        "delta_g_proxy",
        "transition_proxy",
        "precision_risk_state",
        "low_support_state",
        "manifold_projection_pc1",
        "manifold_projection_pc2",
        "sample_weight",
        "flag_stable_basin",
        "flag_near_fel_minimum",
        "flag_transition_path",
        "flag_high_uncertainty",
        "flag_unstable_or_drifted",
        "flag_coverage_gap",
        "flag_prefer_for_generation",
        "flag_avoid_for_generation",
        "flag_explore_for_generation",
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
    categorical_features = []
    for field_name, prefix in [
        ("mesoscopic_region", "region"),
        ("label_source", "label_source"),
        ("value_class", "value_class"),
        ("label_role", "label_role"),
        ("potential_energy_status", "energy_status"),
        ("potential_energy_trend", "energy_trend"),
    ]:
        values = sorted({str(record.get(field_name)) for record in records if record.get(field_name)})
        categorical_features.extend(f"{prefix}::{value}" for value in values)
    profile_features = [f"profile::{key}" for key in profile_keys]
    return base_features + vector_features + profile_features + categorical_features


def _examples_from_records(records: list[dict[str, Any]], feature_names: list[str]) -> list[dict[str, Any]]:
    """Convert V_phi records into weighted regression examples.

    Args:
        records: Training data records from JSONL.
        feature_names: Ordered feature names.

    Returns:
        Example dictionaries containing features, target bias, weight, and provenance.
    """

    examples: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not _is_number(record.get("target_bias")):
            continue
        target_bias = _clip(_safe_float(record.get("target_bias"), 0.0), -1.0, 1.0)
        weight = _sample_weight(record)
        examples.append(
            {
                "features": _features_for_record(record, feature_names),
                "target": round(target_bias, 6),
                "weight": round(weight, 6),
                "candidate_id": record.get("candidate_id"),
                "md_job_id": record.get("md_job_id"),
                "iteration": record.get("iteration"),
                "input_index": index,
                "label_source": record.get("label_source"),
                "mesoscopic_region": record.get("mesoscopic_region"),
                "value_class": record.get("value_class"),
            }
        )
    return examples


def _features_for_record(record: dict[str, Any], feature_names: list[str]) -> list[float]:
    """Extract a numeric feature vector aligned to `feature_names`.

    Args:
        record: One V_phi training record.
        feature_names: Ordered feature-name list.

    Returns:
        Numeric feature vector.
    """

    derived_labels = _as_dict(record.get("derived_labels"))
    training_targets = _as_dict(record.get("training_targets"))
    feature_vector = _numeric_list(record.get("feature_vector"))[:MAX_FEATURE_VECTOR_VALUES]
    feature_profile = _as_dict(record.get("feature_profile"))
    values: dict[str, float] = {
        "stable_after_relaxation": 1.0 if record.get("stable_after_relaxation") else 0.0,
        "confidence": _safe_float(record.get("confidence"), 0.0),
        "trajectory_rmsd_final_nm": _safe_float(record.get("trajectory_rmsd_final_nm"), 0.0),
        "trajectory_rg_final_nm": _safe_float(record.get("trajectory_rg_final_nm"), 0.0),
        "trajectory_rmsd_drift_nm": _safe_float(record.get("trajectory_rmsd_drift_nm"), 0.0),
        "trajectory_rg_drift_nm": _safe_float(record.get("trajectory_rg_drift_nm"), 0.0),
        "potential_energy_delta": _safe_float(record.get("potential_energy_delta"), 0.0),
        "state_occupancy": _safe_float(record.get("state_occupancy"), 0.0),
        "delta_g_proxy": _safe_float(record.get("delta_g_proxy"), 0.0),
        "transition_proxy": _safe_float(record.get("transition_proxy"), 0.0),
        "precision_risk_state": 1.0 if record.get("precision_risk_state") else 0.0,
        "low_support_state": 1.0 if record.get("low_support_state") else 0.0,
        "manifold_projection_pc1": _safe_float(record.get("manifold_projection_pc1"), 0.0),
        "manifold_projection_pc2": _safe_float(record.get("manifold_projection_pc2"), 0.0),
        "sample_weight": _sample_weight(record),
        "flag_stable_basin": 1.0 if derived_labels.get("stable_basin") else 0.0,
        "flag_near_fel_minimum": 1.0 if derived_labels.get("near_fel_minimum") else 0.0,
        "flag_transition_path": 1.0 if derived_labels.get("transition_path") else 0.0,
        "flag_high_uncertainty": 1.0 if derived_labels.get("high_uncertainty") else 0.0,
        "flag_unstable_or_drifted": 1.0 if derived_labels.get("unstable_or_drifted") else 0.0,
        "flag_coverage_gap": 1.0 if derived_labels.get("coverage_gap") else 0.0,
        "flag_prefer_for_generation": 1.0 if training_targets.get("prefer_for_generation") else 0.0,
        "flag_avoid_for_generation": 1.0 if training_targets.get("avoid_for_generation") else 0.0,
        "flag_explore_for_generation": 1.0 if training_targets.get("explore_for_generation") else 0.0,
    }
    for index in range(MAX_FEATURE_VECTOR_VALUES):
        values[f"feature_vector_{index:02d}"] = feature_vector[index] if index < len(feature_vector) else 0.0
    for key, value in feature_profile.items():
        if _is_number(value):
            values[f"profile::{key}"] = _safe_float(value, 0.0)
    for record_field, prefix in [
        ("mesoscopic_region", "region"),
        ("label_source", "label_source"),
        ("value_class", "value_class"),
        ("label_role", "label_role"),
        ("potential_energy_status", "energy_status"),
        ("potential_energy_trend", "energy_trend"),
    ]:
        value = str(record.get(record_field) or "")
        if value:
            values[f"{prefix}::{value}"] = 1.0
    return [round(_safe_float(values.get(name), 0.0), 8) for name in feature_names]


def _sample_weight(record: dict[str, Any]) -> float:
    """Resolve the training weight for one V_phi record.

    Args:
        record: V_phi training record.

    Returns:
        Non-negative bounded sample weight.
    """

    explicit_weight = _safe_float(record.get("sample_weight"), -1.0)
    confidence = _safe_float(record.get("confidence"), 0.0)
    if explicit_weight > 0.0:
        weight = explicit_weight
    elif confidence > 0.0:
        weight = max(0.05, confidence)
    else:
        weight = 0.25
    value_class = str(record.get("value_class") or "")
    if value_class == "high_value":
        weight *= 1.2
    elif value_class in {"low_value", "discarded"}:
        weight *= 0.8
    if _as_dict(record.get("derived_labels")).get("high_uncertainty"):
        weight *= 0.75
    return round(_clip(weight, 0.0, 5.0), 6)


def _split_examples(examples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split examples into deterministic train and validation subsets.

    Args:
        examples: All trainable examples.

    Returns:
        Tuple of train examples and validation examples.
    """

    if len(examples) < 5:
        return examples, []
    train_examples = []
    validation_examples = []
    for index, example in enumerate(examples):
        if (index + 1) % 5 == 0:
            validation_examples.append(example)
        else:
            train_examples.append(example)
    return train_examples or examples, validation_examples


def _normalize_examples(examples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize examples using train-set mean and standard deviation.

    Args:
        examples: Raw examples.

    Returns:
        Tuple of normalized examples and normalization payload.
    """

    feature_count = len(examples[0]["features"])
    means = []
    standard_deviations = []
    for feature_index in range(feature_count):
        column = [float(example["features"][feature_index]) for example in examples]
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
        examples: Raw examples.
        normalization: Normalization payload with mean and standard deviation.

    Returns:
        Normalized examples.
    """

    if not examples:
        return []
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


def _training_config_from_env() -> dict[str, Any]:
    """Resolve bounded local V_phi training hyperparameters from environment.

    Args:
        None.

    Returns:
        Training hyperparameter dictionary.
    """

    return {
        "max_steps": max(10, min(2000, int(os.environ.get("LOCAL_V_PHI_MAX_STEPS", "120") or 120))),
        "learning_rate": max(0.001, min(1.0, float(os.environ.get("LOCAL_V_PHI_LEARNING_RATE", "0.05") or 0.05))),
        "l2": max(0.0, min(1.0, float(os.environ.get("LOCAL_V_PHI_L2", "0.001") or 0.001))),
        "log_every": max(1, int(os.environ.get("LOCAL_V_PHI_LOG_EVERY", "20") or 20)),
    }


def _fit_weighted_ridge_model(
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    config: dict[str, Any],
    emit,
) -> dict[str, Any]:
    """Fit a weighted linear V_phi bias model with ridge regularization.

    Args:
        train_examples: Normalized weighted training examples.
        validation_examples: Normalized validation examples.
        config: Training hyperparameters.
        emit: Progress callback.

    Returns:
        Fitted parameters and loss history.
    """

    feature_count = len(train_examples[0]["features"])
    weights = [0.0 for _ in range(feature_count)]
    intercept = _weighted_mean_target(train_examples)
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
            prediction = intercept + _dot(weights, example["features"])
            error = prediction - float(example["target"])
            weighted_error = error * float(example["weight"])
            gradient_intercept += weighted_error
            for feature_index, feature_value in enumerate(example["features"]):
                gradient_weights[feature_index] += weighted_error * float(feature_value)
        intercept -= learning_rate * gradient_intercept / total_weight
        for feature_index in range(feature_count):
            gradient = gradient_weights[feature_index] / total_weight + l2_value * weights[feature_index]
            weights[feature_index] -= learning_rate * gradient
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
                emit(f"step=fit_model progress={step}/{max_steps} train_loss={train_loss:.6f} validation_loss=none")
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
    records: list[dict[str, Any]],
    examples: list[dict[str, Any]],
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    fitted: dict[str, Any],
    feature_names: list[str],
    training_data_path: Path,
    started_at: float,
) -> dict[str, Any]:
    """Build local V_phi training metrics.

    Args:
        records: Raw input records.
        examples: All trainable examples.
        train_examples: Normalized train examples.
        validation_examples: Normalized validation examples.
        fitted: Fitted model payload.
        feature_names: Ordered feature names.
        training_data_path: Source JSONL path.
        started_at: Unix timestamp when training started.

    Returns:
        Serializable metrics dictionary.
    """

    final_train_loss = fitted.get("loss_history", [{}])[-1].get("train_loss")
    final_validation_loss = fitted.get("loss_history", [{}])[-1].get("validation_loss")
    loss_history = fitted.get("loss_history", [])
    loss_decreased = bool(loss_history and loss_history[-1].get("train_loss", 0.0) <= loss_history[0].get("train_loss", 0.0))
    return {
        "schema_version": "v-phi-local-training-metrics-v1",
        "trainer": {
            "name": LOCAL_V_PHI_TRAINER_NAME,
            "version": LOCAL_V_PHI_TRAINER_VERSION,
            "execution_mode": "repo_local_default",
        },
        "status": "succeeded",
        "data": {
            "training_data_path": str(training_data_path),
            "input_record_count": len(records),
            "trainable_example_count": len(examples),
            "train_count": len(train_examples),
            "validation_count": len(validation_examples),
            "feature_count": len(feature_names),
            "label_source_counts": _count_by_records(records, "label_source"),
            "mesoscopic_region_counts": _count_by_records(records, "mesoscopic_region"),
            "value_class_counts": _count_by_records(records, "value_class"),
            "label_role_counts": _count_by_records(records, "label_role"),
        },
        "targets": _target_summary(examples),
        "optimization": {
            "final_train_loss": final_train_loss,
            "final_validation_loss": final_validation_loss,
            "loss_decreased": loss_decreased,
            "loss_history": loss_history,
            "hyperparameters": fitted.get("hyperparameters", {}),
        },
        "elapsed_seconds": round(time.time() - started_at, 3),
    }


def _build_model_payload(
    *,
    contract: dict[str, Any],
    records: list[dict[str, Any]],
    feature_names: list[str],
    normalization: dict[str, Any],
    fitted: dict[str, Any],
    metrics: dict[str, Any],
    training_data_path: Path,
) -> dict[str, Any]:
    """Build the persisted local V_phi model artifact.

    Args:
        contract: Local training contract payload.
        records: Raw input records.
        feature_names: Ordered feature names.
        normalization: Feature normalization payload.
        fitted: Fitted model parameters.
        metrics: Training metrics.
        training_data_path: Source JSONL path.

    Returns:
        Serializable V_phi model dictionary.
    """

    return {
        "schema_version": LOCAL_V_PHI_MODEL_SCHEMA_VERSION,
        "trainer": {
            "name": LOCAL_V_PHI_TRAINER_NAME,
            "version": LOCAL_V_PHI_TRAINER_VERSION,
            "execution_mode": "repo_local_default",
            "external_command_required": False,
        },
        "model_kind": "weighted_linear_v_phi_bias_model",
        "trained_on": {
            "training_data_path": str(training_data_path),
            "input_record_count": len(records),
            "train_count": metrics.get("data", {}).get("train_count"),
            "validation_count": metrics.get("data", {}).get("validation_count"),
            "label_source_counts": metrics.get("data", {}).get("label_source_counts", {}),
            "mesoscopic_region_counts": metrics.get("data", {}).get("mesoscopic_region_counts", {}),
            "generated_at_unix": round(time.time(), 3),
            "contract": contract,
        },
        "feature_names": feature_names,
        "parameters": {
            "intercept": fitted.get("intercept"),
            "weights": fitted.get("weights"),
            "normalization": normalization,
            "target_bias_range": [-1.0, 1.0],
        },
        "generation_policy": {
            "score_semantics": "Lower predicted target_bias is more physically preferred; positive values are risk penalties.",
            "prefer_threshold": -0.2,
            "avoid_threshold": 0.35,
            "explore_band": [-0.2, 0.35],
            "supported_workflow_uses": ["generation_time_rerank", "candidate_rejection", "strategy_revision"],
            "native_boltz_potential_compatible": False,
            "requires_workflow_consumption": True,
        },
        "metrics": {
            "status": metrics.get("status"),
            "train_count": metrics.get("data", {}).get("train_count"),
            "validation_count": metrics.get("data", {}).get("validation_count"),
            "final_train_loss": metrics.get("optimization", {}).get("final_train_loss"),
            "final_validation_loss": metrics.get("optimization", {}).get("final_validation_loss"),
            "loss_decreased": metrics.get("optimization", {}).get("loss_decreased"),
            "target_summary": metrics.get("targets", {}),
        },
    }


def _target_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize target-bias values in trainable examples.

    Args:
        examples: Trainable examples.

    Returns:
        Target summary dictionary.
    """

    targets = [float(example["target"]) for example in examples]
    weights = [float(example["weight"]) for example in examples]
    if not targets:
        return {
            "count": 0,
            "mean": None,
            "weighted_mean": None,
            "min": None,
            "max": None,
        }
    weighted_total = max(1e-8, sum(weights))
    weighted_mean = sum(target * weights[index] for index, target in enumerate(targets)) / weighted_total
    return {
        "count": len(targets),
        "mean": round(sum(targets) / len(targets), 6),
        "weighted_mean": round(weighted_mean, 6),
        "min": round(min(targets), 6),
        "max": round(max(targets), 6),
        "prefer_count": sum(1 for target in targets if target <= -0.2),
        "avoid_count": sum(1 for target in targets if target >= 0.35),
        "neutral_count": sum(1 for target in targets if -0.2 < target < 0.35),
    }


def _weighted_loss(examples: list[dict[str, Any]], weights: list[float], intercept: float, l2_value: float) -> float:
    """Compute weighted mean squared error with ridge penalty.

    Args:
        examples: Weighted examples.
        weights: Linear model weights.
        intercept: Linear model intercept.
        l2_value: Ridge penalty strength.

    Returns:
        Weighted loss value.
    """

    if not examples:
        return 0.0
    total_weight = max(1e-8, sum(float(example["weight"]) for example in examples))
    squared_error = 0.0
    for example in examples:
        prediction = intercept + _dot(weights, example["features"])
        error = prediction - float(example["target"])
        squared_error += float(example["weight"]) * error * error
    ridge_penalty = l2_value * sum(weight * weight for weight in weights)
    return squared_error / total_weight + ridge_penalty


def _weighted_mean_target(examples: list[dict[str, Any]]) -> float:
    """Compute weighted target mean for model initialization.

    Args:
        examples: Weighted examples.

    Returns:
        Weighted target mean.
    """

    total_weight = max(1e-8, sum(float(example["weight"]) for example in examples))
    return sum(float(example["target"]) * float(example["weight"]) for example in examples) / total_weight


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
    training_data_path: Path,
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write failure artifacts for local V_phi training.

    Args:
        exit_code: Local training exit code.
        status: Failure status label.
        blocker: Human-readable blocker.
        metrics_path: Metrics path to write.
        stdout_log_path: Stdout audit log path.
        stderr_log_path: Stderr audit log path.
        trace_lines: Captured progress lines.
        started_at: Unix timestamp when training started.
        training_data_path: Source training-data path.
        extra_metrics: Optional extra diagnostic payload.

    Returns:
        Serializable failure result.
    """

    trace_lines.append(f"[train_v_phi:local] step=complete status={status} blocker={blocker}")
    metrics = {
        "schema_version": "v-phi-local-training-metrics-v1",
        "trainer": {
            "name": LOCAL_V_PHI_TRAINER_NAME,
            "version": LOCAL_V_PHI_TRAINER_VERSION,
            "execution_mode": "repo_local_default",
        },
        "status": status,
        "exit_code": exit_code,
        "exit_label": LOCAL_TRAINING_EXIT_CODES.get(exit_code, "unknown"),
        "training_data_path": str(training_data_path),
        "blockers": [blocker],
        "elapsed_seconds": round(time.time() - started_at, 3),
    }
    if extra_metrics:
        metrics.update(extra_metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    _finalize_direct_logs(stdout_log_path, stderr_log_path, trace_lines, stderr_message=blocker)
    return {
        "schema_version": "v-phi-local-training-result-v1",
        "status": status,
        "exit_code": exit_code,
        "exit_label": LOCAL_TRAINING_EXIT_CODES.get(exit_code, "unknown"),
        "metrics_path": str(metrics_path),
        "elapsed_seconds": round(time.time() - started_at, 3),
        "blockers": [blocker],
    }


def _finalize_direct_logs(
    stdout_log_path: Path,
    stderr_log_path: Path,
    trace_lines: list[str],
    stderr_message: str | None = None,
) -> None:
    """Write local trainer audit logs.

    Args:
        stdout_log_path: Stdout audit log path.
        stderr_log_path: Stderr audit log path.
        trace_lines: Captured stdout lines.
        stderr_message: Optional stderr message.

    Returns:
        None.
    """

    stdout_log_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_log_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    stderr_log_path.write_text((stderr_message or "") + ("\n" if stderr_message else ""), encoding="utf-8")


def _count_by_records(records: list[dict[str, Any]], field_name: str) -> dict[str, int]:
    """Count raw records by one field.

    Args:
        records: Raw records.
        field_name: Field name to count.

    Returns:
        Count dictionary.
    """

    counts: dict[str, int] = {}
    for record in records:
        value = record.get(field_name)
        bucket = str(value if value is not None else "missing")
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def _as_dict(value: Any) -> dict[str, Any]:
    """Return a dictionary when `value` is a dict, otherwise an empty dict.

    Args:
        value: Candidate value.

    Returns:
        Dictionary value or empty dictionary.
    """

    return value if isinstance(value, dict) else {}


def _numeric_list(value: Any) -> list[float]:
    """Convert a list-like value into a numeric list.

    Args:
        value: Candidate list.

    Returns:
        List of floats with non-numeric entries dropped.
    """

    if not isinstance(value, list):
        return []
    return [_safe_float(item, 0.0) for item in value if _is_number(item)]


def _is_number(value: Any) -> bool:
    """Return whether a value can be safely treated as a finite float.

    Args:
        value: Candidate value.

    Returns:
        True when numeric and finite.
    """

    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _safe_float(value: Any, default: float) -> float:
    """Convert a value to float with fallback.

    Args:
        value: Candidate value.
        default: Fallback float.

    Returns:
        Parsed float or fallback.
    """

    try:
        if value is None:
            return float(default)
        parsed = float(value)
        return parsed if math.isfinite(parsed) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _clip(value: float, lower: float, upper: float) -> float:
    """Clip a float into a closed interval.

    Args:
        value: Numeric value.
        lower: Lower bound.
        upper: Upper bound.

    Returns:
        Clipped value.
    """

    return min(upper, max(lower, value))


def _dot(weights: list[float], features: list[float]) -> float:
    """Compute the dot product of two numeric vectors.

    Args:
        weights: Model weights.
        features: Feature vector.

    Returns:
        Dot product.
    """

    return sum(float(weights[index]) * float(features[index]) for index in range(min(len(weights), len(features))))


if __name__ == "__main__":
    raise SystemExit(run_cli())


# End of file: repo-local V_phi trainer that fits and validates a workflow-local steering model.
