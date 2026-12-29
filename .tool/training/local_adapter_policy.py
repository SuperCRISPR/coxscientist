from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from project_tool.training.boltz_adapter import validate_adapter_checkpoint


LOCAL_ADAPTER_POLICY_APPLICATION_SCHEMA_VERSION = "boltz-local-adapter-policy-application-v1"


def build_local_adapter_seed_decision(
    *,
    run_dir: Path,
    policy_path: str | Path | None,
    expected_sha256: str | None,
    problem_id: str,
    sequence_length: int,
    conformer_id: int,
    backend_name: str,
    base_seed: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Choose a generation seed using a workflow-local Boltz adapter policy.

    Args:
        run_dir: Active run directory used to resolve run-relative artifacts.
        policy_path: Run-relative or absolute local adapter checkpoint path.
        expected_sha256: Optional expected policy checkpoint SHA256.
        problem_id: Problem identifier for the generated conformer.
        sequence_length: Protein sequence length.
        conformer_id: Conformer index requested by the workflow.
        backend_name: Structure-generation backend name.
        base_seed: Seed that would be used without policy steering.
        settings: Run settings controlling candidate count and seed span.

    Returns:
        Serializable decision payload. `selected_seed` is always present and
        equals `base_seed` when the local adapter policy is unavailable or
        disabled.
    """

    enabled = bool(settings.get("enable_boltz_local_adapter_seed_steering", True))
    decision = {
        "schema_version": LOCAL_ADAPTER_POLICY_APPLICATION_SCHEMA_VERSION,
        "status": "disabled" if not enabled else "policy_unavailable",
        "mode": "seed_steering",
        "policy_path": str(policy_path) if policy_path else None,
        "expected_sha256": expected_sha256,
        "problem_id": problem_id,
        "conformer_id": conformer_id,
        "backend": backend_name,
        "base_seed": int(base_seed),
        "selected_seed": int(base_seed),
        "behavior_changed": False,
        "unavailable_reason": None,
        "candidate_count": 0,
        "candidate_decisions": [],
    }
    if not enabled:
        decision["unavailable_reason"] = "enable_boltz_local_adapter_seed_steering is false"
        return decision
    checkpoint, validation, reason = _load_local_adapter_policy(run_dir, policy_path, expected_sha256)
    decision["checkpoint_validation"] = validation
    if checkpoint is None:
        decision["unavailable_reason"] = reason
        return decision
    proposal_count = max(1, min(32, int(settings.get("boltz_local_adapter_seed_candidate_count", 5) or 5)))
    seed_span = max(1, min(1000000, int(settings.get("boltz_local_adapter_seed_span", 9973) or 9973)))
    proposals = []
    for proposal_index in range(proposal_count):
        candidate_seed = _proposal_seed(
            base_seed=base_seed,
            policy_sha256=str(validation.get("sha256") or ""),
            problem_id=problem_id,
            conformer_id=conformer_id,
            proposal_index=proposal_index,
            seed_span=seed_span,
        )
        raw_features = _proposal_features(
            checkpoint=checkpoint,
            problem_id=problem_id,
            sequence_length=sequence_length,
            conformer_id=conformer_id,
            backend_name=backend_name,
            base_seed=base_seed,
            candidate_seed=candidate_seed,
            proposal_index=proposal_index,
            proposal_count=proposal_count,
        )
        score = _score_policy(checkpoint, raw_features)
        proposals.append(
            {
                "proposal_index": proposal_index,
                "seed": candidate_seed,
                "score": round(score, 8),
                "feature_summary": _feature_summary(raw_features),
            }
        )
    selected = sorted(proposals, key=lambda item: (-float(item["score"]), int(item["seed"]), int(item["proposal_index"])))[0]
    decision.update(
        {
            "status": "applied",
            "policy_sha256": validation.get("sha256"),
            "policy_schema_version": checkpoint.get("schema_version"),
            "policy_model_kind": checkpoint.get("model_kind"),
            "policy_trained_iteration": (checkpoint.get("trained_on") or {}).get("iteration"),
            "candidate_count": len(proposals),
            "selected_seed": int(selected["seed"]),
            "selected_score": selected["score"],
            "behavior_changed": int(selected["seed"]) != int(base_seed),
            "candidate_decisions": proposals,
            "unavailable_reason": None,
        }
    )
    return decision


def render_local_adapter_policy_application_report(report: dict[str, Any]) -> str:
    """Render a markdown report for local adapter seed-steering decisions.

    Args:
        report: Application report payload written by StructureGeneratorAgent.

    Returns:
        Markdown report text.
    """

    lines = [
        f"# Local Adapter Policy Application Iteration {report.get('iteration')}",
        "",
        f"- Status: `{report.get('status')}`",
        f"- Policy path: `{report.get('policy_path')}`",
        f"- Decisions: `{report.get('decision_count')}`",
        f"- Behavior changed: `{report.get('behavior_changed_count')}`",
        "",
        "## Decisions",
        "",
    ]
    for decision in report.get("decisions", []):
        lines.append(
            "- `{problem_id}_conf{conformer_id}` status=`{status}` base_seed=`{base_seed}` "
            "selected_seed=`{selected_seed}` changed=`{changed}` score=`{score}`".format(
                problem_id=decision.get("problem_id"),
                conformer_id=decision.get("conformer_id"),
                status=decision.get("status"),
                base_seed=decision.get("base_seed"),
                selected_seed=decision.get("selected_seed"),
                changed=decision.get("behavior_changed"),
                score=decision.get("selected_score"),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _load_local_adapter_policy(
    run_dir: Path,
    policy_path: str | Path | None,
    expected_sha256: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
    """Load and validate a workflow-local Boltz adapter checkpoint.

    Args:
        run_dir: Active run directory.
        policy_path: Candidate policy checkpoint path.
        expected_sha256: Optional expected SHA256 digest.

    Returns:
        Tuple of checkpoint payload, validation payload, and unavailable reason.
    """

    validation = validate_adapter_checkpoint(policy_path, expected_sha256=expected_sha256, run_dir=run_dir)
    if not validation.get("valid"):
        return None, validation, validation.get("blocker") or "local adapter policy checkpoint is unavailable"
    resolved_path = Path(str(validation["resolved_path"]))
    try:
        checkpoint = json.loads(resolved_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, validation, f"failed to parse local adapter policy checkpoint: {type(exc).__name__}: {exc}"
    contract = checkpoint.get("artifact_contract", {}) if isinstance(checkpoint.get("artifact_contract"), dict) else {}
    if not bool(contract.get("workflow_local_policy_artifact")):
        return None, validation, "checkpoint is not declared as a workflow-local adapter policy"
    parameters = checkpoint.get("parameters", {}) if isinstance(checkpoint.get("parameters"), dict) else {}
    weights = parameters.get("weights")
    feature_names = checkpoint.get("feature_names")
    if not isinstance(weights, list) or not isinstance(feature_names, list) or len(weights) != len(feature_names):
        return None, validation, "local adapter policy checkpoint lacks aligned feature names and weights"
    return checkpoint, validation, None


def _proposal_seed(
    *,
    base_seed: int,
    policy_sha256: str,
    problem_id: str,
    conformer_id: int,
    proposal_index: int,
    seed_span: int,
) -> int:
    """Derive one deterministic seed proposal from policy and candidate identity.

    Args:
        base_seed: Unsteered seed.
        policy_sha256: Policy digest used for deterministic proposal diversity.
        problem_id: Problem identifier.
        conformer_id: Conformer index.
        proposal_index: Candidate proposal index.
        seed_span: Maximum positive offset from the base seed.

    Returns:
        Positive integer seed proposal.
    """

    if proposal_index == 0:
        return int(base_seed)
    digest = hashlib.sha256(f"{policy_sha256}|{problem_id}|{conformer_id}|{proposal_index}".encode("utf-8")).hexdigest()
    offset = 1 + (int(digest[:12], 16) % seed_span)
    return int(base_seed) + offset


def _proposal_features(
    *,
    checkpoint: dict[str, Any],
    problem_id: str,
    sequence_length: int,
    conformer_id: int,
    backend_name: str,
    base_seed: int,
    candidate_seed: int,
    proposal_index: int,
    proposal_count: int,
) -> dict[str, float]:
    """Build raw feature values for one generation-seed proposal.

    Args:
        checkpoint: Loaded local adapter checkpoint.
        problem_id: Problem identifier.
        sequence_length: Protein sequence length.
        conformer_id: Conformer index.
        backend_name: Structure backend name.
        base_seed: Unsteered seed.
        candidate_seed: Candidate seed being scored.
        proposal_index: Proposal index.
        proposal_count: Total proposal count.

    Returns:
        Raw feature mapping aligned by feature name at scoring time.
    """

    feature_names = [str(name) for name in checkpoint.get("feature_names", [])]
    seed_delta = max(0, int(candidate_seed) - int(base_seed))
    denominator = max(1, proposal_count - 1)
    values = {
        "sequence_length_scaled": float(sequence_length) / 1000.0,
        "has_cif_path": 0.0,
        "target_confidence": 0.0,
        "target_sample_weight": 0.0,
        "target_stability_score": 0.0,
        "state_occupancy": 0.0,
        "delta_g_proxy": 0.0,
        "transition_proxy": 0.0,
        "precision_risk_state": 0.0,
        "low_support_state": 0.0,
        "flag_stable_basin": 0.0,
        "flag_near_fel_minimum": 0.0,
        "flag_transition_path": 0.0,
        "flag_high_uncertainty": 0.0,
        "flag_coverage_gap": 0.0,
        "feature_vector_00": float(proposal_index) / float(denominator),
        "feature_vector_01": float(seed_delta % 1000) / 1000.0,
        "feature_vector_02": float(conformer_id) / 10.0,
    }
    values[f"backend::{backend_name}"] = 1.0
    values[f"problem::{problem_id}"] = 1.0
    return {name: float(values.get(name, 0.0)) for name in feature_names}


def _score_policy(checkpoint: dict[str, Any], raw_features: dict[str, float]) -> float:
    """Score one proposal with the checkpoint logistic policy.

    Args:
        checkpoint: Loaded local adapter checkpoint.
        raw_features: Raw feature mapping for a proposal.

    Returns:
        Logistic preference score in `[0, 1]`.
    """

    feature_names = [str(name) for name in checkpoint.get("feature_names", [])]
    parameters = checkpoint.get("parameters", {}) if isinstance(checkpoint.get("parameters"), dict) else {}
    weights = [float(value) for value in parameters.get("weights", [])]
    intercept = float(parameters.get("intercept", 0.0) or 0.0)
    normalization = parameters.get("normalization", {}) if isinstance(parameters.get("normalization"), dict) else {}
    means = [float(value) for value in normalization.get("mean", [])]
    standard_deviations = [float(value) if float(value) > 1e-8 else 1.0 for value in normalization.get("std", [])]
    linear = intercept
    for index, name in enumerate(feature_names):
        value = float(raw_features.get(name, 0.0))
        if index < len(means) and index < len(standard_deviations):
            value = (value - means[index]) / standard_deviations[index]
        linear += weights[index] * value
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, linear))))


def _feature_summary(raw_features: dict[str, float]) -> dict[str, float]:
    """Return non-zero proposal features for compact artifact reporting.

    Args:
        raw_features: Raw feature mapping.

    Returns:
        Mapping containing only non-zero features.
    """

    return {key: round(value, 8) for key, value in sorted(raw_features.items()) if abs(float(value)) > 1e-12}


# End of file: local adapter policy loading, scoring, and generation seed-steering helpers.
