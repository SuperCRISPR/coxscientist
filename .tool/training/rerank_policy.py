from __future__ import annotations

from pathlib import Path
from typing import Any

from project_tool.evaluation.trajectory_label_merge import effective_label_source, merged_trajectory_fields, trajectory_summary_from_label


RERANK_POLICY_SCHEMA_VERSION = "rerank-policy-v1"
RERANK_POLICY_PROVENANCE_VERSION = "rerank-policy-provenance-v1"

POLICY_STATUSES = {
    "policy_available",
    "policy_unavailable",
    "policy_invalid",
}
POLICY_ACTIONS = {"prefer", "avoid", "explore"}
REQUIRED_RULE_FIELDS = {
    "rule_id",
    "action",
    "priority",
    "score_delta",
    "sample_weight",
    "conditions",
    "evidence",
}


def new_policy_artifact(
    iteration: int,
    status: str = "policy_unavailable",
    rules: list[dict[str, Any]] | None = None,
    label_summary: dict[str, Any] | None = None,
    source_manifest_path: str | None = None,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    """Create a rerank/rejection policy artifact skeleton.

    Args:
        iteration: Active-learning iteration that creates the policy.
        status: Policy status, usually `policy_available` or `policy_unavailable`.
        rules: Optional policy rules. Phase 6.1 defines the schema only; later
            phases should populate these rules from MD/FEL/MSM labels.
        label_summary: Summary of the labels used or expected by the policy.
        source_manifest_path: Relative path to the source dataset or review manifest.
        unavailable_reason: Reason no policy can be used.

    Returns:
        Serializable `rerank_policy.json` payload.
    """

    policy_rules = rules or []
    payload = {
        "schema_version": RERANK_POLICY_SCHEMA_VERSION,
        "iteration": iteration,
        "status": status,
        "closure_status_if_used": "policy_available" if status == "policy_available" else "learning_not_closed",
        "source": {
            "source_manifest_path": source_manifest_path,
            "source_iterations": [],
            "label_sources": [],
            "review_mode": None,
        },
        "label_summary": label_summary or {
            "record_count": 0,
            "prefer_count": 0,
            "avoid_count": 0,
            "explore_count": 0,
            "derived_label_counts": {},
            "value_class_counts": {},
        },
        "rule_summary": {
            "rule_count": len(policy_rules),
            "actions": _count_rule_actions(policy_rules),
        },
        "rules": policy_rules,
        "selection_contract": {
            "candidate_inputs": [
                "candidate_id",
                "problem_id",
                "structure_path",
                "generator_metadata",
                "optional_state_or_cluster_id",
            ],
            "rule_actions": sorted(POLICY_ACTIONS),
            "score_semantics": "lower adjusted physical risk and higher preference are better",
            "rejection_semantics": "avoid rules can reject only when policy confidence and evidence thresholds are met",
        },
        "unavailable_reason": unavailable_reason,
        "blockers": [unavailable_reason] if unavailable_reason else [],
    }
    errors = validate_policy_artifact(payload)
    payload["validation"] = {
        "schema_valid": not errors,
        "errors": errors,
    }
    return payload


def build_fallback_policy_from_labels(
    iteration: int,
    labels: list[dict[str, Any]],
    source_manifest_path: str | None = None,
    review_mode: bool | None = None,
    min_actionable_weight: float = 0.1,
) -> dict[str, Any]:
    """Build a fallback rerank/rejection policy from MD-derived labels.

    Args:
        iteration: Active-learning iteration that creates the policy.
        labels: Historical or current MD/FEL/MSM physical-label records.
        source_manifest_path: Relative path to the dataset or review manifest.
        review_mode: Whether the labels came from MD trajectory review mode.
        min_actionable_weight: Minimum sample weight required for one rule.

    Returns:
        Serializable `rerank_policy.json` payload. When labels are missing or
        not actionable, the payload is a valid `policy_unavailable` artifact.
    """

    normalized_labels = [_normalize_label(label) for label in labels]
    label_summary = _summarize_labels(normalized_labels, min_actionable_weight)
    rules = []
    for label_index, normalized_label in enumerate(normalized_labels):
        action = _action_for_label(normalized_label)
        if not action:
            continue
        if float(normalized_label.get("sample_weight", 0.0) or 0.0) < min_actionable_weight:
            continue
        rules.append(_rule_from_label(iteration, label_index, action, normalized_label))

    if rules:
        policy = new_policy_artifact(
            iteration=iteration,
            status="policy_available",
            rules=rules,
            label_summary=label_summary,
            source_manifest_path=source_manifest_path,
        )
    else:
        policy = new_policy_artifact(
            iteration=iteration,
            status="policy_unavailable",
            rules=[],
            label_summary=label_summary,
            source_manifest_path=source_manifest_path,
            unavailable_reason=_policy_unavailable_reason(labels, normalized_labels, min_actionable_weight),
        )
    policy["source"].update(
        {
            "source_iterations": label_summary.get("source_iterations", []),
            "label_sources": label_summary.get("label_sources", []),
            "review_mode": review_mode,
        }
    )
    errors = validate_policy_artifact(policy)
    policy["validation"] = {
        "schema_valid": not errors,
        "errors": errors,
    }
    policy["rule_summary"] = {
        "rule_count": len(policy.get("rules", [])),
        "actions": _count_rule_actions(policy.get("rules", [])),
    }
    return policy


def new_policy_rule(
    rule_id: str,
    action: str,
    priority: int,
    score_delta: float,
    sample_weight: float,
    conditions: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Create one schema-compliant rerank/rejection policy rule.

    Args:
        rule_id: Stable rule identifier.
        action: One of `prefer`, `avoid`, or `explore`.
        priority: Rule priority; larger values should be applied first.
        score_delta: Signed score adjustment used by future rerank code.
        sample_weight: Aggregate training-label weight behind this rule.
        conditions: Candidate or label conditions required to match the rule.
        evidence: Provenance and physical-label evidence behind the rule.

    Returns:
        Serializable policy rule dictionary.
    """

    return {
        "rule_id": rule_id,
        "action": action,
        "priority": int(priority),
        "score_delta": float(score_delta),
        "sample_weight": float(sample_weight),
        "conditions": conditions,
        "evidence": evidence,
    }


def validate_policy_artifact(policy: dict[str, Any]) -> list[str]:
    """Validate the minimum rerank policy artifact schema.

    Args:
        policy: Candidate `rerank_policy.json` payload.

    Returns:
        List of validation errors. An empty list means the schema is valid.
    """

    errors: list[str] = []
    if policy.get("schema_version") != RERANK_POLICY_SCHEMA_VERSION:
        errors.append("schema_version must be rerank-policy-v1")
    if policy.get("status") not in POLICY_STATUSES:
        errors.append(f"status must be one of {sorted(POLICY_STATUSES)}")
    if "iteration" not in policy:
        errors.append("iteration is required")
    if not isinstance(policy.get("source", {}), dict):
        errors.append("source must be a dictionary")
    if not isinstance(policy.get("label_summary", {}), dict):
        errors.append("label_summary must be a dictionary")
    rules = policy.get("rules", [])
    if not isinstance(rules, list):
        errors.append("rules must be a list")
        return errors
    for index, rule in enumerate(rules):
        errors.extend(_validate_rule(index, rule))
    if policy.get("status") == "policy_available" and not rules:
        errors.append("policy_available requires at least one rule")
    if policy.get("status") != "policy_available" and not policy.get("unavailable_reason"):
        errors.append("non-available policies require unavailable_reason")
    return errors


def policy_provenance(policy_path: Path | str, policy: dict[str, Any]) -> dict[str, Any]:
    """Build learning-update provenance for a rerank policy artifact.

    Args:
        policy_path: Path to the future `rerank_policy.json` artifact.
        policy: Policy artifact payload.

    Returns:
        Serializable provenance payload suitable for `learning_update_manifest.json`.
    """

    label_summary = policy.get("label_summary", {}) if isinstance(policy.get("label_summary"), dict) else {}
    source = policy.get("source", {}) if isinstance(policy.get("source"), dict) else {}
    label_sources = label_summary.get("label_sources") or source.get("label_sources") or []
    return {
        "schema_version": RERANK_POLICY_PROVENANCE_VERSION,
        "rerank_policy_path": str(policy_path),
        "rerank_policy_schema_version": policy.get("schema_version"),
        "rerank_policy_status": policy.get("status"),
        "rerank_policy_rule_count": len(policy.get("rules", [])),
        "rerank_policy_validation": policy.get("validation", {}),
        "closure_status_if_used": policy.get("closure_status_if_used"),
        "unavailable_reason": policy.get("unavailable_reason"),
        "policy_label_sources": label_sources,
        "policy_label_record_count": label_summary.get("record_count"),
        "policy_actionable_record_count": label_summary.get("actionable_record_count"),
    }


def _validate_rule(index: int, rule: Any) -> list[str]:
    """Validate one policy rule.

    Args:
        index: Rule index in the policy list.
        rule: Candidate rule payload.

    Returns:
        Validation errors for this rule.
    """

    if not isinstance(rule, dict):
        return [f"rules[{index}] must be a dictionary"]
    errors = []
    missing = sorted(REQUIRED_RULE_FIELDS - set(rule))
    if missing:
        errors.append(f"rules[{index}] missing fields: {missing}")
    if rule.get("action") not in POLICY_ACTIONS:
        errors.append(f"rules[{index}].action must be one of {sorted(POLICY_ACTIONS)}")
    if not isinstance(rule.get("conditions", {}), dict):
        errors.append(f"rules[{index}].conditions must be a dictionary")
    if not isinstance(rule.get("evidence", {}), dict):
        errors.append(f"rules[{index}].evidence must be a dictionary")
    return errors


def _normalize_label(label: dict[str, Any]) -> dict[str, Any]:
    """Normalize one physical label into policy-generation fields.

    Args:
        label: Historical review label or current physical-label record.

    Returns:
        Compact dictionary with inferred action targets and evidence.
    """

    raw_labels = label.get("labels", {}) if isinstance(label.get("labels"), dict) else {}
    quality = label.get("quality", {}) if isinstance(label.get("quality"), dict) else {}
    physical_summary = label.get("physical_feature_summary", {}) if isinstance(label.get("physical_feature_summary"), dict) else {}
    trajectory_summary = trajectory_summary_from_label(label)
    trajectory_fields = merged_trajectory_fields(label)
    derived_labels = trajectory_fields.get("derived_labels", {}) or (label.get("derived_labels", {}) if isinstance(label.get("derived_labels"), dict) else {})
    training_targets = trajectory_fields.get("training_targets", {}) or (label.get("training_targets", {}) if isinstance(label.get("training_targets"), dict) else {})
    stable = bool(
        label.get("stable_after_relaxation", raw_labels.get("stable_after_relaxation", False))
        or derived_labels.get("stable_basin")
        or derived_labels.get("near_fel_minimum")
    )
    confidence = max(
        _safe_float(label.get("confidence", quality.get("confidence", physical_summary.get("confidence", 0.0))), 0.0),
        _safe_float(trajectory_summary.get("confidence"), 0.0),
    )
    sample_weight = _safe_float(label.get("sample_weight"), _safe_float(trajectory_fields.get("sample_weight"), _default_sample_weight(label, stable, confidence)))
    inferred_targets = _infer_training_targets(label, raw_labels, derived_labels, training_targets, stable)
    return {
        "schema_version": label.get("schema_version"),
        "label_source": _label_source(label),
        "trajectory_label": trajectory_fields.get("trajectory_label", trajectory_summary) if trajectory_summary else {},
        "candidate_id": label.get("candidate_id"),
        "md_job_id": label.get("md_job_id"),
        "problem_id": label.get("problem_id"),
        "source_iteration": label.get("source_iteration", label.get("iteration")),
        "structure_path": label.get("structure_path"),
        "value_class": label.get("value_class"),
        "label_role": label.get("label_role"),
        "sample_weight": sample_weight,
        "confidence": confidence,
        "stable_after_relaxation": stable,
        "training_targets": inferred_targets,
        "derived_labels": derived_labels,
        "physical_feature_summary": physical_summary or _physical_summary_from_current_label(label, raw_labels),
        "replicate_context": label.get("replicate_context", {}) if isinstance(label.get("replicate_context"), dict) else {},
        "fes_proxy": label.get("fes_proxy", {}) if isinstance(label.get("fes_proxy"), dict) else {},
        "evidence_paths": label.get("evidence_paths", []) if isinstance(label.get("evidence_paths"), list) else [],
        "rationale": label.get("rationale"),
    }


def _infer_training_targets(
    label: dict[str, Any],
    raw_labels: dict[str, Any],
    derived_labels: dict[str, Any],
    training_targets: dict[str, Any],
    stable: bool,
) -> dict[str, Any]:
    """Infer prefer/avoid/explore targets when labels do not define them.

    Args:
        label: Raw label record.
        raw_labels: Nested current-physical-label boolean fields.
        derived_labels: Phase 4 derived-label dictionary.
        training_targets: Existing target dictionary.
        stable: Whether the trajectory was stable after relaxation.

    Returns:
        Training target dictionary with generation-action booleans.
    """

    value_class = str(label.get("value_class") or "")
    label_role = str(label.get("label_role") or "")
    inferred = dict(training_targets)
    inferred.setdefault("prefer_for_generation", bool(stable or derived_labels.get("stable_basin") or derived_labels.get("near_fel_minimum")))
    inferred.setdefault(
        "avoid_for_generation",
        bool(
            raw_labels.get("md_preflight_rejected")
            or derived_labels.get("unstable_or_drifted")
            or label_role in {"negative_physical_readiness", "negative_unstable_or_drifted"}
            or value_class == "low_value"
        ),
    )
    inferred.setdefault("explore_for_generation", bool(derived_labels.get("transition_path") or derived_labels.get("coverage_gap")))
    return inferred


def _rule_from_label(iteration: int, label_index: int, action: str, normalized_label: dict[str, Any]) -> dict[str, Any]:
    """Convert one normalized label into one policy rule.

    Args:
        iteration: Active iteration number.
        label_index: Stable index of the source label.
        action: Policy action inferred from the label.
        normalized_label: Normalized label payload.

    Returns:
        Schema-compliant policy rule.
    """

    sample_weight = float(normalized_label.get("sample_weight", 0.0) or 0.0)
    confidence = float(normalized_label.get("confidence", 0.0) or 0.0)
    priority = _priority_for_rule(action, normalized_label, sample_weight, confidence)
    score_delta = _score_delta_for_rule(action, sample_weight, confidence)
    candidate_id = str(normalized_label.get("candidate_id") or f"label{label_index:04d}")
    rule_id = f"policy_iter{iteration:03d}_{action}_{label_index:04d}_{_safe_rule_token(candidate_id)}"
    conditions = {
        "match_scope": "problem_or_state",
        "problem_id": normalized_label.get("problem_id"),
        "reference_candidate_id": normalized_label.get("candidate_id"),
        "reference_md_job_id": normalized_label.get("md_job_id"),
        "reference_structure_path": normalized_label.get("structure_path"),
        "source_iteration": normalized_label.get("source_iteration"),
        "derived_labels": _true_labels(normalized_label.get("derived_labels", {})),
        "training_targets": {
            "prefer_for_generation": bool(normalized_label.get("training_targets", {}).get("prefer_for_generation")),
            "avoid_for_generation": bool(normalized_label.get("training_targets", {}).get("avoid_for_generation")),
            "explore_for_generation": bool(normalized_label.get("training_targets", {}).get("explore_for_generation")),
        },
        "candidate_metadata_requirements": {
            "match_requires_problem_id": bool(normalized_label.get("problem_id")),
            "optional_reference_candidate_id": normalized_label.get("candidate_id"),
        },
    }
    evidence = {
        "label_source": normalized_label.get("label_source"),
        "schema_version": normalized_label.get("schema_version"),
        "value_class": normalized_label.get("value_class"),
        "label_role": normalized_label.get("label_role"),
        "sample_weight": sample_weight,
        "confidence": confidence,
        "stable_after_relaxation": bool(normalized_label.get("stable_after_relaxation")),
        "physical_feature_summary": _compact_physical_summary(normalized_label.get("physical_feature_summary", {})),
        "replicate_context": normalized_label.get("replicate_context", {}),
        "fes_proxy": normalized_label.get("fes_proxy", {}),
        "evidence_paths": normalized_label.get("evidence_paths", [])[:12],
        "rationale": normalized_label.get("rationale"),
    }
    return new_policy_rule(
        rule_id=rule_id,
        action=action,
        priority=priority,
        score_delta=score_delta,
        sample_weight=sample_weight,
        conditions=conditions,
        evidence=evidence,
    )


def _action_for_label(normalized_label: dict[str, Any]) -> str | None:
    """Choose the policy action for one normalized label.

    Args:
        normalized_label: Normalized physical label.

    Returns:
        One of `prefer`, `avoid`, `explore`, or None when not actionable.
    """

    training_targets = normalized_label.get("training_targets", {})
    derived_labels = normalized_label.get("derived_labels", {})
    if training_targets.get("avoid_for_generation"):
        return "avoid"
    if training_targets.get("prefer_for_generation"):
        return "prefer"
    if training_targets.get("explore_for_generation") or derived_labels.get("transition_path") or derived_labels.get("coverage_gap"):
        return "explore"
    return None


def _priority_for_rule(action: str, normalized_label: dict[str, Any], sample_weight: float, confidence: float) -> int:
    """Compute deterministic rule priority from evidence strength.

    Args:
        action: Policy action.
        normalized_label: Normalized physical label.
        sample_weight: Label sample weight.
        confidence: Physical-label confidence.

    Returns:
        Integer priority; larger priorities are applied first.
    """

    base_by_action = {"avoid": 80, "prefer": 70, "explore": 55}
    derived_labels = normalized_label.get("derived_labels", {})
    bonus = int(round(12 * sample_weight + 8 * confidence))
    if derived_labels.get("near_fel_minimum") or derived_labels.get("unstable_or_drifted"):
        bonus += 5
    if derived_labels.get("high_uncertainty"):
        bonus -= 4
    return max(1, base_by_action.get(action, 50) + bonus)


def _score_delta_for_rule(action: str, sample_weight: float, confidence: float) -> float:
    """Compute signed policy score adjustment.

    Args:
        action: Policy action.
        sample_weight: Label sample weight.
        confidence: Physical-label confidence.

    Returns:
        Signed score delta for future rerank/rejection code.
    """

    magnitude = round(max(0.05, min(1.0, 0.5 * sample_weight + 0.5 * confidence)), 4)
    if action == "avoid":
        return magnitude
    if action == "prefer":
        return -magnitude
    return -round(magnitude * 0.35, 4)


def _summarize_labels(normalized_labels: list[dict[str, Any]], min_actionable_weight: float) -> dict[str, Any]:
    """Summarize source labels used for policy generation.

    Args:
        normalized_labels: Normalized labels.
        min_actionable_weight: Rule-generation weight threshold.

    Returns:
        Label summary payload for `rerank_policy.json`.
    """

    counts = {
        "record_count": len(normalized_labels),
        "actionable_record_count": 0,
        "prefer_count": 0,
        "avoid_count": 0,
        "explore_count": 0,
        "low_weight_record_count": 0,
        "derived_label_counts": {},
        "value_class_counts": {},
        "label_role_counts": {},
        "source_iterations": [],
        "label_sources": [],
        "min_actionable_weight": min_actionable_weight,
    }
    source_iterations = set()
    label_sources = set()
    for normalized_label in normalized_labels:
        action = _action_for_label(normalized_label)
        sample_weight = float(normalized_label.get("sample_weight", 0.0) or 0.0)
        if sample_weight < min_actionable_weight:
            counts["low_weight_record_count"] += 1
        elif action:
            counts["actionable_record_count"] += 1
            counts[f"{action}_count"] += 1
        _increment_count(counts["value_class_counts"], normalized_label.get("value_class"))
        _increment_count(counts["label_role_counts"], normalized_label.get("label_role"))
        for label_name in _true_labels(normalized_label.get("derived_labels", {})):
            _increment_count(counts["derived_label_counts"], label_name)
        if normalized_label.get("source_iteration") is not None:
            source_iterations.add(normalized_label.get("source_iteration"))
        if normalized_label.get("label_source"):
            label_sources.add(normalized_label.get("label_source"))
    counts["source_iterations"] = sorted(source_iterations, key=lambda value: str(value))
    counts["label_sources"] = sorted(label_sources)
    return counts


def _policy_unavailable_reason(
    labels: list[dict[str, Any]],
    normalized_labels: list[dict[str, Any]],
    min_actionable_weight: float,
) -> str:
    """Explain why a fallback policy cannot be used.

    Args:
        labels: Raw label list.
        normalized_labels: Normalized label list.
        min_actionable_weight: Minimum required rule sample weight.

    Returns:
        Human-readable blocker reason.
    """

    if not labels:
        return "no MD/FEL/MSM labels were available for fallback rerank policy generation"
    if not any(_action_for_label(normalized_label) for normalized_label in normalized_labels):
        return "labels did not contain prefer/avoid/explore training targets or derivable physical actions"
    return f"all actionable labels had sample_weight below min_actionable_weight={min_actionable_weight}"


def _label_source(label: dict[str, Any]) -> str:
    """Infer the source name for one label.

    Args:
        label: Raw label record.

    Returns:
        Label source string.
    """

    if label.get("schema_version") == "historical-md-training-label-v1":
        return "historical_md_review"
    return effective_label_source(label, "physical_labels")


def _default_sample_weight(label: dict[str, Any], stable: bool, confidence: float) -> float:
    """Infer a conservative sample weight when a label omits it.

    Args:
        label: Raw label record.
        stable: Whether the trajectory was stable.
        confidence: Parsed confidence score.

    Returns:
        Sample weight.
    """

    if label.get("value_class") == "discarded":
        return 0.0
    base = 0.35 if stable else 0.2
    return round(max(0.0, min(1.0, base + 0.4 * confidence)), 4)


def _physical_summary_from_current_label(label: dict[str, Any], raw_labels: dict[str, Any]) -> dict[str, Any]:
    """Build compact physical summary from current non-historical labels.

    Args:
        label: Raw current physical label.
        raw_labels: Nested labels dictionary.

    Returns:
        Physical feature summary.
    """

    return {
        "stable_after_relaxation": raw_labels.get("stable_after_relaxation"),
        "potential_energy_status": raw_labels.get("potential_energy_status"),
        "potential_energy_trend": raw_labels.get("potential_energy_trend"),
        "trajectory_rmsd_final_nm": raw_labels.get("trajectory_rmsd_final_nm"),
        "trajectory_rg_final_nm": raw_labels.get("trajectory_rg_final_nm"),
        "confidence": label.get("quality", {}).get("confidence") if isinstance(label.get("quality"), dict) else None,
    }


def _compact_physical_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Keep policy evidence compact and focused on reusable physical signals.

    Args:
        summary: Full physical summary dictionary.

    Returns:
        Compact summary dictionary.
    """

    keys = [
        "stable_after_relaxation",
        "potential_energy_status",
        "potential_energy_trend",
        "potential_energy_delta",
        "potential_energy_final",
        "trajectory_rmsd_final_nm",
        "trajectory_rmsd_drift_nm",
        "trajectory_rg_final_nm",
        "trajectory_rg_drift_nm",
        "confidence",
    ]
    return {key: summary.get(key) for key in keys if key in summary}


def _true_labels(labels: dict[str, Any]) -> list[str]:
    """Return true derived-label names.

    Args:
        labels: Derived-label dictionary.

    Returns:
        Sorted true-label names.
    """

    return sorted(key for key, value in labels.items() if key != "label_schema" and value is True)


def _increment_count(counts: dict[str, int], value: Any) -> None:
    """Increment a string-keyed count dictionary in place.

    Args:
        counts: Mutable count dictionary.
        value: Value to count.

    Returns:
        None.
    """

    if value is None:
        return
    key = str(value)
    counts[key] = counts.get(key, 0) + 1


def _safe_float(value: Any, default: float) -> float:
    """Convert a value to float with fallback.

    Args:
        value: Candidate numeric value.
        default: Fallback value.

    Returns:
        Parsed float or fallback.
    """

    try:
        if value is None:
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_rule_token(value: str) -> str:
    """Convert candidate identifiers into safe rule-id tokens.

    Args:
        value: Candidate identifier.

    Returns:
        Sanitized token.
    """

    token = "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in value)
    return token[:80] or "unknown"


def _count_rule_actions(rules: list[dict[str, Any]]) -> dict[str, int]:
    """Count policy rules by action.

    Args:
        rules: Policy rule list.

    Returns:
        Count dictionary for `prefer`, `avoid`, and `explore`.
    """

    counts = {action: 0 for action in sorted(POLICY_ACTIONS)}
    for rule in rules:
        action = rule.get("action")
        if action in counts:
            counts[action] += 1
    return counts


# End of file: defines rerank/rejection policy artifact schema helpers for Phase 6.
