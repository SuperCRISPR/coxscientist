from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


LOCAL_TRAINING_CONTRACT_SCHEMA_VERSION = "local-training-backend-contract-v1"
LOCAL_BOLTZ_ADAPTER_CHECKPOINT_SCHEMA_VERSION = "boltz-local-adapter-checkpoint-v1"
LOCAL_V_PHI_MODEL_SCHEMA_VERSION = "v-phi-local-model-v1"
LOCAL_TRAINING_VALIDATION_SCHEMA_VERSION = "local-training-artifact-validation-v1"
LOCAL_TRAINING_METRICS_VALIDATION_SCHEMA_VERSION = "local-training-metrics-validation-v1"

LOCAL_TRAINING_EXIT_CODES = {
    0: "succeeded",
    2: "invalid_arguments_or_missing_inputs",
    3: "no_trainable_examples",
    4: "training_failed",
    5: "output_validation_failed",
}

REQUIRED_BOLTZ_CHECKPOINT_FIELDS = {
    "schema_version",
    "trainer",
    "model_kind",
    "base_model",
    "trained_on",
    "feature_names",
    "parameters",
    "generation_policy",
    "metrics",
}

REQUIRED_V_PHI_MODEL_FIELDS = {
    "schema_version",
    "trainer",
    "model_kind",
    "trained_on",
    "feature_names",
    "parameters",
    "generation_policy",
    "metrics",
}


def build_boltz_local_training_contract(
    dataset_manifest: str | Path,
    adapter_config: str | Path,
    output_checkpoint: str | Path,
    output_metrics: str | Path | None = None,
) -> dict[str, Any]:
    """Build the repo-local Boltz trainer contract.

    Args:
        dataset_manifest: Dataset manifest consumed by the trainer.
        adapter_config: Adapter config consumed by the trainer.
        output_checkpoint: Required local adapter checkpoint output path.
        output_metrics: Optional metrics JSON output path.

    Returns:
        Serializable contract defining inputs, outputs, logs, success rules,
        and failure codes for the local Boltz trainer backend.
    """

    dataset_path = Path(dataset_manifest)
    config_path = Path(adapter_config)
    checkpoint_path = Path(output_checkpoint)
    metrics_path = Path(output_metrics) if output_metrics else checkpoint_path.with_name("adapter_training_metrics.json")
    return {
        "schema_version": LOCAL_TRAINING_CONTRACT_SCHEMA_VERSION,
        "trainer_kind": "boltz_local_adapter",
        "contract_purpose": (
            "Train a workflow-local Boltz adapter policy from MD/FEL/MSM-labelled "
            "dataset records without requiring BOLTZ_TRAINER_COMMAND or any external backend. "
            "This repo-local JSON artifact is not a native Boltz weight checkpoint unless a future "
            "backend explicitly declares native_boltz_checkpoint=true and direct Boltz predict compatibility."
        ),
        "artifact_contract": {
            "artifact_kind": "workflow_local_adapter_policy",
            "default_native_boltz_checkpoint": False,
            "default_direct_boltz_predict_checkpoint_compatible": False,
            "default_workflow_consumption": "workflow-local steering/rerank policy only",
            "must_not_claim": "native Boltz model finetune or direct `boltz predict --checkpoint` compatibility by default",
        },
        "input_artifacts": {
            "dataset_manifest": str(dataset_path),
            "adapter_config": str(config_path),
        },
        "output_artifacts": {
            "checkpoint_required": str(checkpoint_path),
            "metrics_required": str(metrics_path),
            "stdout_log": str(checkpoint_path.parent / "train_stdout.log"),
            "stderr_log": str(checkpoint_path.parent / "train_stderr.log"),
            "checkpoint_schema_version": LOCAL_BOLTZ_ADAPTER_CHECKPOINT_SCHEMA_VERSION,
        },
        "environment": {
            "optional": ["RUN_DIR", "BOLTZ_ADAPTER_DIR", "PYTHONUNBUFFERED"],
            "not_required": ["BOLTZ_TRAINER_COMMAND", "BOLTZ_TRAINER_ENTRYPOINT"],
        },
        "success_criteria": [
            "Exit code is 0.",
            "Checkpoint exists, is non-empty, parses as JSON, and has schema_version boltz-local-adapter-checkpoint-v1.",
            "Checkpoint records trained_on, feature_names, parameters, generation_policy, and metrics.",
            "Checkpoint declares whether it is workflow-local policy or a native Boltz predict checkpoint.",
            "Metrics JSON exists, parses as an object, and records train/validation counts.",
            "sha256 is computed from the checkpoint and propagated into workflow provenance.",
        ],
        "failure_policy": (
            "Missing inputs, zero train examples, training exceptions, empty checkpoint, invalid checkpoint JSON, "
            "metrics parse errors, and sha256 mismatches must be blockers and must not close learning."
        ),
        "exit_codes": LOCAL_TRAINING_EXIT_CODES,
    }


def build_v_phi_local_training_contract(
    training_data: str | Path,
    output_model: str | Path,
    output_metrics: str | Path | None = None,
) -> dict[str, Any]:
    """Build the repo-local V_phi trainer contract.

    Args:
        training_data: V_phi training examples JSONL consumed by the trainer.
        output_model: Required local V_phi model output path.
        output_metrics: Optional metrics JSON output path.

    Returns:
        Serializable contract defining inputs, outputs, logs, success rules,
        and failure codes for the local V_phi trainer backend.
    """

    data_path = Path(training_data)
    model_path = Path(output_model)
    metrics_path = Path(output_metrics) if output_metrics else model_path.with_name("v_phi_training_metrics.json")
    return {
        "schema_version": LOCAL_TRAINING_CONTRACT_SCHEMA_VERSION,
        "trainer_kind": "v_phi_local_model",
        "contract_purpose": (
            "Train a workflow-local V_phi/rerank steering model from physical-label examples "
            "without requiring V_PHI_TRAINER_COMMAND or any external backend."
        ),
        "input_artifacts": {
            "training_data": str(data_path),
        },
        "output_artifacts": {
            "model_required": str(model_path),
            "metrics_required": str(metrics_path),
            "stdout_log": str(model_path.parent / "v_phi_train_stdout.log"),
            "stderr_log": str(model_path.parent / "v_phi_train_stderr.log"),
            "model_schema_version": LOCAL_V_PHI_MODEL_SCHEMA_VERSION,
        },
        "environment": {
            "optional": ["RUN_DIR", "PYTHONUNBUFFERED"],
            "not_required": ["V_PHI_TRAINER_COMMAND", "V_PHI_TRAINER_ENTRYPOINT"],
        },
        "success_criteria": [
            "Exit code is 0.",
            "Model exists, is non-empty, parses as JSON, and has schema_version v-phi-local-model-v1.",
            "Model records trained_on, feature_names, parameters, generation_policy, and metrics.",
            "Metrics JSON exists, parses as an object, and records train/validation counts.",
            "sha256 is computed from the model and propagated into workflow provenance.",
        ],
        "failure_policy": (
            "Missing inputs, zero train examples, training exceptions, empty model, invalid model JSON, "
            "metrics parse errors, and sha256 mismatches must be blockers and must not close learning."
        ),
        "exit_codes": LOCAL_TRAINING_EXIT_CODES,
    }


def validate_local_boltz_checkpoint(checkpoint_path: str | Path | None, expected_sha256: str | None = None) -> dict[str, Any]:
    """Validate a local Boltz adapter checkpoint artifact.

    Args:
        checkpoint_path: Checkpoint path to validate.
        expected_sha256: Optional digest expected from workflow provenance.

    Returns:
        Validation payload with existence, JSON schema, required-field, sha256,
        and blocker information.
    """

    return validate_local_training_artifact(
        checkpoint_path,
        expected_schema_version=LOCAL_BOLTZ_ADAPTER_CHECKPOINT_SCHEMA_VERSION,
        required_fields=REQUIRED_BOLTZ_CHECKPOINT_FIELDS,
        expected_sha256=expected_sha256,
    )


def validate_local_v_phi_model(model_path: str | Path | None, expected_sha256: str | None = None) -> dict[str, Any]:
    """Validate a local V_phi model artifact.

    Args:
        model_path: Model path to validate.
        expected_sha256: Optional digest expected from workflow provenance.

    Returns:
        Validation payload with existence, JSON schema, required-field, sha256,
        and blocker information.
    """

    return validate_local_training_artifact(
        model_path,
        expected_schema_version=LOCAL_V_PHI_MODEL_SCHEMA_VERSION,
        required_fields=REQUIRED_V_PHI_MODEL_FIELDS,
        expected_sha256=expected_sha256,
    )


def validate_local_training_artifact(
    artifact_path: str | Path | None,
    *,
    expected_schema_version: str,
    required_fields: set[str],
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a repo-local trainer output artifact.

    Args:
        artifact_path: JSON artifact path to validate.
        expected_schema_version: Required schema version string.
        required_fields: Required top-level JSON fields.
        expected_sha256: Optional digest expected from workflow provenance.

    Returns:
        Serializable validation payload suitable for manifests and summaries.
    """

    result = {
        "schema_version": LOCAL_TRAINING_VALIDATION_SCHEMA_VERSION,
        "input_path": str(artifact_path) if artifact_path else None,
        "resolved_path": None,
        "exists": False,
        "is_file": False,
        "non_empty": False,
        "size_bytes": 0,
        "sha256": None,
        "expected_sha256": expected_sha256,
        "sha256_matches": False,
        "json_valid": False,
        "payload_schema_version": None,
        "expected_schema_version": expected_schema_version,
        "required_fields_present": False,
        "missing_fields": sorted(required_fields),
        "valid": False,
        "blocker": None,
    }
    if not artifact_path:
        result["blocker"] = "artifact path is missing"
        return result
    path = Path(str(artifact_path)).expanduser().resolve()
    result["resolved_path"] = str(path)
    if not path.exists():
        result["blocker"] = f"artifact does not exist: {path}"
        return result
    result["exists"] = True
    result["is_file"] = path.is_file()
    if not result["is_file"]:
        result["blocker"] = f"artifact is not a file: {path}"
        return result
    size_bytes = path.stat().st_size
    result["size_bytes"] = size_bytes
    result["non_empty"] = size_bytes > 0
    if size_bytes <= 0:
        result["blocker"] = f"artifact is empty: {path}"
        return result
    result["sha256"] = file_sha256(path)
    result["sha256_matches"] = (not expected_sha256) or result["sha256"] == expected_sha256
    if expected_sha256 and result["sha256"] != expected_sha256:
        result["blocker"] = "artifact sha256 does not match recorded provenance"
        return result
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["blocker"] = f"artifact JSON parse failed: {type(exc).__name__}: {exc}"
        return result
    if not isinstance(payload, dict):
        result["blocker"] = "artifact JSON must be an object"
        return result
    result["json_valid"] = True
    result["payload_schema_version"] = payload.get("schema_version")
    if payload.get("schema_version") != expected_schema_version:
        result["blocker"] = (
            f"artifact schema_version must be {expected_schema_version}, "
            f"got {payload.get('schema_version')}"
        )
        return result
    missing_fields = sorted(field for field in required_fields if field not in payload)
    result["missing_fields"] = missing_fields
    result["required_fields_present"] = not missing_fields
    if missing_fields:
        result["blocker"] = "artifact missing required fields: " + ", ".join(missing_fields)
        return result
    result["valid"] = True
    return result


def inspect_local_training_metrics(
    metrics_path: str | Path | None,
    *,
    expected_schema_version: str | None = None,
    expected_status: str | None = "succeeded",
    required: bool = False,
) -> dict[str, Any]:
    """Inspect and validate a repo-local training metrics artifact.

    Args:
        metrics_path: Metrics JSON path to inspect.
        expected_schema_version: Optional required metrics schema version.
        expected_status: Optional required training status in the metrics payload.
        required: Whether a missing or empty metrics file is a blocker.

    Returns:
        Serializable metrics validation payload with parse, schema, status, and
        blocker fields.
    """

    result = {
        "schema_version": LOCAL_TRAINING_METRICS_VALIDATION_SCHEMA_VERSION,
        "path": str(metrics_path) if metrics_path else None,
        "resolved_path": None,
        "exists": False,
        "is_file": False,
        "non_empty": False,
        "size_bytes": 0,
        "json_valid": False,
        "parse_valid": False,
        "parse_error": None,
        "payload_schema_version": None,
        "expected_schema_version": expected_schema_version,
        "status": None,
        "expected_status": expected_status,
        "summary": None,
        "valid": False,
        "blocker": None,
    }
    if not metrics_path:
        if required:
            result["blocker"] = "training metrics path is missing"
        return result
    path = Path(str(metrics_path)).expanduser().resolve()
    result["resolved_path"] = str(path)
    if not path.exists():
        if required:
            result["blocker"] = f"training metrics file does not exist: {path}"
        return result
    result["exists"] = True
    result["is_file"] = path.is_file()
    if not result["is_file"]:
        result["blocker"] = f"training metrics path is not a file: {path}"
        return result
    size_bytes = path.stat().st_size
    result["size_bytes"] = size_bytes
    result["non_empty"] = size_bytes > 0
    if size_bytes <= 0:
        result["blocker"] = f"training metrics file is empty: {path}"
        return result
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        result["parse_error"] = f"{type(exc).__name__}: {exc}"
        result["summary"] = {"parse_error": result["parse_error"]}
        result["blocker"] = f"training metrics JSON parse failed: {result['parse_error']}"
        return result
    result["json_valid"] = True
    result["parse_valid"] = isinstance(payload, dict)
    result["summary"] = payload
    if not isinstance(payload, dict):
        result["blocker"] = "training metrics JSON must be an object"
        return result
    result["payload_schema_version"] = payload.get("schema_version")
    result["status"] = payload.get("status")
    if expected_schema_version and payload.get("schema_version") != expected_schema_version:
        result["blocker"] = (
            f"training metrics schema_version must be {expected_schema_version}, "
            f"got {payload.get('schema_version')}"
        )
        return result
    if expected_status and payload.get("status") != expected_status:
        result["blocker"] = f"training metrics status must be {expected_status}, got {payload.get('status')}"
        return result
    result["valid"] = True
    return result


def file_sha256(path: str | Path) -> str:
    """Compute the sha256 digest of a local artifact.

    Args:
        path: File path to read.

    Returns:
        Hexadecimal sha256 digest string.
    """

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# End of file: repo-local training contracts, schemas, and validation helpers for Phase 10 backends.
