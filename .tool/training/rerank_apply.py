from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from project_agents.schemas.structures import StructureRecord
from project_tool.training.rerank_policy import validate_policy_artifact


RERANK_APPLICATION_SCHEMA_VERSION = "rerank-application-v1"


def load_generation_rerank_policy(run_dir: Path, policy_path: str) -> tuple[dict[str, Any] | None, str | None]:
    """Load and validate a generation-time rerank policy artifact.

    Args:
        run_dir: Active run directory.
        policy_path: Run-relative or absolute `rerank_policy.json` path.

    Returns:
        Tuple of policy payload and unavailable reason. The reason is None when
        the policy is valid and available.
    """

    resolved_path = Path(policy_path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = run_dir / resolved_path
    if not resolved_path.exists() or resolved_path.stat().st_size == 0:
        return None, f"rerank policy artifact is missing or empty: {policy_path}"
    try:
        policy = json.loads(resolved_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"failed to parse rerank policy artifact {policy_path}: {type(exc).__name__}: {exc}"
    errors = validate_policy_artifact(policy)
    if errors:
        return None, "rerank policy artifact failed schema validation: " + "; ".join(errors)
    if policy.get("status") != "policy_available":
        return None, f"rerank policy status is {policy.get('status')}, not policy_available"
    if not policy.get("rules"):
        return None, "rerank policy has no rules"
    return policy, None


def apply_policy_to_structure_records(
    records: list[StructureRecord],
    policy: dict[str, Any],
    policy_path: str,
    run_id: str,
    iteration: int,
    settings: dict[str, Any],
) -> tuple[list[StructureRecord], dict[str, Any]]:
    """Apply a rerank/rejection policy to generated structure records.

    Args:
        records: Generated structure records before rerank filtering.
        policy: Valid `rerank_policy.json` payload.
        policy_path: Run-relative or absolute policy artifact path.
        run_id: Active workflow run ID.
        iteration: Current generation iteration.
        settings: Run settings controlling thresholds and keep guards.

    Returns:
        Filtered/reranked structure records and an auditable application report.
    """

    threshold = float(settings.get("rerank_rejection_score_threshold", 0.25))
    min_keep_per_problem = max(1, int(settings.get("rerank_min_keep_per_problem", 1)))
    max_reject_fraction = max(0.0, min(1.0, float(settings.get("rerank_max_reject_fraction_per_problem", 0.8))))
    target_manifold_summary = _target_manifold_rerank_summary(
        settings.get("v_phi_target_manifold_regions")
        or settings.get("target_manifold_regions")
        or settings.get("planned_target_manifold_regions")
        or {}
    )
    scored_candidates = [
        _score_record(record, policy, policy_path, threshold)
        for record in records
    ]
    _enforce_problem_keep_guards(scored_candidates, min_keep_per_problem, max_reject_fraction)
    kept_candidates = [candidate for candidate in scored_candidates if candidate["decision"] == "keep"]
    rejected_candidates = [candidate for candidate in scored_candidates if candidate["decision"] == "reject"]
    ordered_kept = sorted(kept_candidates, key=_candidate_sort_key)
    kept_records = [
        _record_with_rerank_metadata(candidate["record"], candidate, policy_path, target_manifold_summary)
        for candidate in ordered_kept
    ]
    report = {
        "schema_version": RERANK_APPLICATION_SCHEMA_VERSION,
        "run_id": run_id,
        "iteration": iteration,
        "status": "applied" if records else "skipped_no_candidates",
        "policy_path": policy_path,
        "policy_iteration": policy.get("iteration"),
        "policy_schema_version": policy.get("schema_version"),
        "policy_rule_count": len(policy.get("rules", [])),
        "policy_source": policy.get("source", {}),
        "policy_label_summary": policy.get("label_summary", {}),
        "target_manifold_regions": target_manifold_summary,
        "thresholds": {
            "rerank_rejection_score_threshold": threshold,
            "rerank_min_keep_per_problem": min_keep_per_problem,
            "rerank_max_reject_fraction_per_problem": max_reject_fraction,
        },
        "input_candidate_count": len(records),
        "kept_candidate_count": len(kept_candidates),
        "rejected_candidate_count": len(rejected_candidates),
        "kept_candidate_ids": [candidate["candidate_id"] for candidate in ordered_kept],
        "rejected_candidate_ids": [candidate["candidate_id"] for candidate in sorted(rejected_candidates, key=_candidate_sort_key)],
        "rule_action_counts": _rule_action_counts(policy.get("rules", [])),
        "candidate_decisions": [
            _candidate_report_payload(candidate)
            for candidate in sorted(scored_candidates, key=_candidate_sort_key)
        ],
    }
    return kept_records, report


def render_rerank_application_report(report: dict[str, Any]) -> str:
    """Render a concise markdown report for generation-time rerank decisions.

    Args:
        report: Rerank application report payload.

    Returns:
        Markdown report text.
    """

    lines = [
        f"# Rerank/Rejection Application Iteration {report.get('iteration')}",
        "",
        f"- Status: `{report.get('status')}`",
        f"- Policy path: `{report.get('policy_path')}`",
        f"- Policy rules: `{report.get('policy_rule_count')}`",
        f"- Target manifold regions: {report.get('target_manifold_regions', {}).get('region_count', 0)}",
        f"- Input candidates: {report.get('input_candidate_count')}",
        f"- Kept candidates: {report.get('kept_candidate_count')}",
        f"- Rejected candidates: {report.get('rejected_candidate_count')}",
        "",
        "## Thresholds",
        "",
    ]
    for key, value in sorted((report.get("thresholds") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Candidate Decisions", ""])
    for candidate in report.get("candidate_decisions", []):
        lines.append(
            "- `{candidate_id}`: `{decision}` score={score} reason=`{reason}` rules={rules}".format(
                candidate_id=candidate.get("candidate_id"),
                decision=candidate.get("decision"),
                score=candidate.get("adjusted_score"),
                reason=candidate.get("decision_reason"),
                rules=",".join(candidate.get("matched_rule_ids", [])) or "none",
            )
        )
    lines.append("")
    return "\n".join(lines)


def _score_record(
    record: StructureRecord,
    policy: dict[str, Any],
    policy_path: str,
    rejection_threshold: float,
) -> dict[str, Any]:
    """Score one structure record against all matching policy rules.

    Args:
        record: Structure record to score.
        policy: Rerank policy payload.
        policy_path: Policy artifact path for provenance.
        rejection_threshold: Minimum adjusted score for avoid-based rejection.

    Returns:
        Candidate decision payload with the original record attached.
    """

    candidate = _candidate_from_record(record)
    matched_rules = []
    adjusted_score = 0.0
    for rule in sorted(policy.get("rules", []), key=lambda item: int(item.get("priority", 0)), reverse=True):
        match_reason = _rule_match_reason(rule, candidate)
        if not match_reason:
            continue
        score_delta = float(rule.get("score_delta", 0.0) or 0.0)
        adjusted_score += score_delta
        matched_rules.append(_matched_rule_payload(rule, match_reason, score_delta))
    action_counts = _matched_action_counts(matched_rules)
    reject_by_score = (
        action_counts.get("avoid", 0) > 0
        and adjusted_score >= rejection_threshold
        and action_counts.get("prefer", 0) == 0
    )
    decision = "reject" if reject_by_score else "keep"
    reason = "avoid_score_above_threshold" if reject_by_score else _keep_reason(matched_rules, action_counts)
    return {
        "record": record,
        "candidate_id": candidate["candidate_id"],
        "problem_id": candidate["problem_id"],
        "conformer_id": candidate["conformer_id"],
        "structure_path": candidate["structure_path"],
        "backend": candidate["backend"],
        "adjusted_score": round(adjusted_score, 6),
        "decision": decision,
        "decision_reason": reason,
        "matched_rules": matched_rules,
        "matched_rule_ids": [rule["rule_id"] for rule in matched_rules],
        "matched_action_counts": action_counts,
        "policy_path": policy_path,
    }


def _candidate_from_record(record: StructureRecord) -> dict[str, Any]:
    """Build a policy-matching candidate payload from one structure record.

    Args:
        record: Structure record from the generated manifest.

    Returns:
        Candidate metadata used by rerank policy matching.
    """

    return {
        "candidate_id": _candidate_id(record),
        "problem_id": record.problem_id,
        "conformer_id": record.conformer_id,
        "iteration": record.iteration,
        "structure_path": record.cif_path,
        "backend": record.backend,
        "generator": record.generator,
        "parameters": record.parameters,
    }


def _rule_match_reason(rule: dict[str, Any], candidate: dict[str, Any]) -> str | None:
    """Return why a policy rule matches a candidate, or None if it does not.

    Args:
        rule: Policy rule payload.
        candidate: Candidate metadata payload.

    Returns:
        Match reason string or None.
    """

    conditions = rule.get("conditions", {}) if isinstance(rule.get("conditions"), dict) else {}
    problem_id = conditions.get("problem_id")
    if problem_id and str(problem_id) != str(candidate.get("problem_id")):
        return None
    reference_candidate_id = conditions.get("reference_candidate_id")
    if reference_candidate_id and str(reference_candidate_id) == str(candidate.get("candidate_id")):
        return "exact_candidate_id_match"
    if problem_id:
        return "problem_id_match_without_state_metadata"
    if not conditions:
        return "global_rule_without_conditions"
    return "non_exclusive_rule_conditions"


def _matched_rule_payload(rule: dict[str, Any], match_reason: str, score_delta: float) -> dict[str, Any]:
    """Build compact matched-rule provenance for one candidate decision.

    Args:
        rule: Matched policy rule.
        match_reason: Reason the rule matched.
        score_delta: Score contribution applied to the candidate.

    Returns:
        Serializable matched-rule payload.
    """

    evidence = rule.get("evidence", {}) if isinstance(rule.get("evidence"), dict) else {}
    return {
        "rule_id": rule.get("rule_id"),
        "action": rule.get("action"),
        "priority": rule.get("priority"),
        "score_delta": round(score_delta, 6),
        "sample_weight": rule.get("sample_weight"),
        "match_reason": match_reason,
        "evidence": {
            "label_source": evidence.get("label_source"),
            "value_class": evidence.get("value_class"),
            "label_role": evidence.get("label_role"),
            "confidence": evidence.get("confidence"),
            "stable_after_relaxation": evidence.get("stable_after_relaxation"),
            "evidence_paths": evidence.get("evidence_paths", [])[:8] if isinstance(evidence.get("evidence_paths"), list) else [],
        },
    }


def _matched_action_counts(matched_rules: list[dict[str, Any]]) -> dict[str, int]:
    """Count matched policy actions for one candidate.

    Args:
        matched_rules: Matched-rule payloads.

    Returns:
        Action-count dictionary.
    """

    counts = {"prefer": 0, "avoid": 0, "explore": 0}
    for rule in matched_rules:
        action = rule.get("action")
        if action in counts:
            counts[action] += 1
    return counts


def _keep_reason(matched_rules: list[dict[str, Any]], action_counts: dict[str, int]) -> str:
    """Explain why a candidate is retained before keep-guard rescue.

    Args:
        matched_rules: Matched policy rules.
        action_counts: Matched action counts.

    Returns:
        Keep reason string.
    """

    if not matched_rules:
        return "no_matching_policy_rules"
    if action_counts.get("prefer", 0) > 0:
        return "matched_prefer_policy"
    if action_counts.get("explore", 0) > 0:
        return "matched_explore_policy"
    return "avoid_score_below_threshold"


def _enforce_problem_keep_guards(
    scored_candidates: list[dict[str, Any]],
    min_keep_per_problem: int,
    max_reject_fraction: float,
) -> None:
    """Mutate decisions so every problem keeps enough candidates.

    Args:
        scored_candidates: Candidate decision payloads.
        min_keep_per_problem: Minimum records to keep for each problem.
        max_reject_fraction: Maximum fraction of candidates to reject per problem.

    Returns:
        None.
    """

    by_problem: dict[str, list[dict[str, Any]]] = {}
    for candidate in scored_candidates:
        by_problem.setdefault(str(candidate.get("problem_id")), []).append(candidate)
    for problem_candidates in by_problem.values():
        problem_candidates.sort(key=_candidate_sort_key)
        max_rejected = int(len(problem_candidates) * max_reject_fraction)
        max_rejected = min(max_rejected, max(0, len(problem_candidates) - min_keep_per_problem))
        rejected_candidates = [candidate for candidate in problem_candidates if candidate["decision"] == "reject"]
        rescued_needed = max(0, len(rejected_candidates) - max_rejected)
        kept_count = len(problem_candidates) - len(rejected_candidates)
        rescued_needed = max(rescued_needed, max(0, min_keep_per_problem - kept_count))
        for candidate in sorted(rejected_candidates, key=_candidate_sort_key)[:rescued_needed]:
            candidate["decision"] = "keep"
            candidate["decision_reason"] = "kept_by_minimum_per_problem_guard"


def _record_with_rerank_metadata(
    record: StructureRecord,
    candidate: dict[str, Any],
    policy_path: str,
    target_manifold_summary: dict[str, Any],
) -> StructureRecord:
    """Return a structure record with rerank provenance in parameters.

    Args:
        record: Original structure record.
        candidate: Candidate decision payload.
        policy_path: Policy artifact path.
        target_manifold_summary: Target-region context passed into rerank.

    Returns:
        Updated immutable structure record.
    """

    parameters = dict(record.parameters or {})
    parameters["rerank_policy"] = {
        "schema_version": RERANK_APPLICATION_SCHEMA_VERSION,
        "policy_path": policy_path,
        "decision": candidate.get("decision"),
        "decision_reason": candidate.get("decision_reason"),
        "adjusted_score": candidate.get("adjusted_score"),
        "matched_rule_ids": candidate.get("matched_rule_ids", []),
        "matched_action_counts": candidate.get("matched_action_counts", {}),
        "target_manifold_regions": target_manifold_summary,
    }
    return replace(record, parameters=parameters)


def _candidate_report_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    """Build an audit payload for one candidate decision.

    Args:
        candidate: Internal candidate decision payload.

    Returns:
        Serializable candidate decision payload.
    """

    return {
        "candidate_id": candidate.get("candidate_id"),
        "problem_id": candidate.get("problem_id"),
        "conformer_id": candidate.get("conformer_id"),
        "structure_path": candidate.get("structure_path"),
        "backend": candidate.get("backend"),
        "decision": candidate.get("decision"),
        "decision_reason": candidate.get("decision_reason"),
        "adjusted_score": candidate.get("adjusted_score"),
        "matched_rule_ids": candidate.get("matched_rule_ids", []),
        "matched_action_counts": candidate.get("matched_action_counts", {}),
        "matched_rules": candidate.get("matched_rules", []),
    }


def _candidate_sort_key(candidate: dict[str, Any]) -> tuple:
    """Return stable sort key for reranked candidates.

    Args:
        candidate: Candidate decision payload.

    Returns:
        Sort key prioritizing lower adjusted score.
    """

    return (
        str(candidate.get("problem_id")),
        float(candidate.get("adjusted_score", 0.0) or 0.0),
        int(candidate.get("conformer_id", 0) or 0),
        str(candidate.get("candidate_id")),
    )


def _target_manifold_rerank_summary(target_manifold_regions: object) -> dict[str, Any]:
    """Build compact target-region context passed to generation-time rerank.

    Args:
        target_manifold_regions: Target-manifold payload from run settings.

    Returns:
        Compact serializable summary used by reports and structure metadata.
    """

    if not isinstance(target_manifold_regions, dict):
        return {}
    encoding = target_manifold_regions.get("encoding_summary", {})
    coverage = target_manifold_regions.get("coverage_summary", {})
    regions = target_manifold_regions.get("regions", [])
    return {
        "schema_version": target_manifold_regions.get("schema_version"),
        "iteration": target_manifold_regions.get("iteration"),
        "phase": target_manifold_regions.get("phase"),
        "region_count": target_manifold_regions.get("region_count"),
        "region_ids": [
            str(region.get("region_id"))
            for region in regions
            if isinstance(region, dict)
        ],
        "condition_mode_counts": (
            encoding.get("condition_mode_counts", {})
            if isinstance(encoding, dict)
            else {}
        ),
        "coverage_summary": {
            "current_md_coverage_fraction": coverage.get("current_md_coverage_fraction") if isinstance(coverage, dict) else None,
            "previous_md_coverage_fraction": coverage.get("previous_md_coverage_fraction") if isinstance(coverage, dict) else None,
            "md_coverage_fraction_delta": coverage.get("md_coverage_fraction_delta") if isinstance(coverage, dict) else None,
        },
        "passed_to_rerank": True,
    }


def _candidate_id(record: StructureRecord) -> str:
    """Build the workflow candidate ID for one structure record.

    Args:
        record: Structure manifest record.

    Returns:
        Candidate ID shared with MD/conformation/submission artifacts.
    """

    return f"{record.problem_id}_iter{int(record.iteration):03d}_conf{int(record.conformer_id):02d}"


def _rule_action_counts(rules: list[dict[str, Any]]) -> dict[str, int]:
    """Count all policy rule actions.

    Args:
        rules: Policy rule payloads.

    Returns:
        Action-count dictionary.
    """

    counts = {"prefer": 0, "avoid": 0, "explore": 0}
    for rule in rules:
        action = rule.get("action")
        if action in counts:
            counts[action] += 1
    return counts


# End of file: generation-time rerank policy loading, scoring, filtering, and reporting helpers.
