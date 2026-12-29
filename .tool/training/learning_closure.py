from __future__ import annotations

from typing import Any


TRUE_TRAJECTORY_LABEL_SOURCES = {"true_trajectory_analysis"}
MD_PHYSICAL_LABEL_SOURCES = {"md_physical_label", "historical_md_review"}
PROXY_LABEL_SOURCES = {"boltz_proxy_and_diversity", "deterministic_proxy_fallback", "physical_labels"}


def classify_learning_evidence(
    *,
    label_sources: list[str] | tuple[str, ...] | set[str] | None = None,
    source_counts: dict[str, Any] | None = None,
    record_count: int | None = None,
    physical_label_count: int | None = None,
    true_trajectory_label_count: int | None = None,
) -> dict[str, Any]:
    """Classify the evidence behind a learning update.

    Args:
        label_sources: Label-source names recorded in dataset or policy manifests.
        source_counts: Optional per-source record counts.
        record_count: Optional total learning record count.
        physical_label_count: Optional count of MD or historical physical labels.
        true_trajectory_label_count: Optional count of true trajectory-analysis labels.

    Returns:
        Serializable learning-evidence classification payload.
    """

    normalized_sources = _normalized_sources(label_sources, source_counts)
    counts = _normalized_counts(source_counts)
    total_records = _safe_int(record_count)
    if total_records <= 0:
        total_records = sum(counts.values())
    true_count = max(
        _safe_int(true_trajectory_label_count),
        sum(counts.get(source, 0) for source in TRUE_TRAJECTORY_LABEL_SOURCES),
    )
    md_source_count = sum(counts.get(source, 0) for source in MD_PHYSICAL_LABEL_SOURCES)
    md_count = md_source_count if counts else _safe_int(physical_label_count)
    proxy_count = sum(counts.get(source, 0) for source in PROXY_LABEL_SOURCES)
    has_true = true_count > 0 or bool(normalized_sources & TRUE_TRAJECTORY_LABEL_SOURCES)
    has_md = md_count > 0 or bool(normalized_sources & MD_PHYSICAL_LABEL_SOURCES)
    has_records = total_records > 0 or bool(normalized_sources)
    if has_true:
        evidence_class = "trajectory_derived_learning"
    elif has_md:
        evidence_class = "md_physical_label_learning"
    elif has_records and normalized_sources <= PROXY_LABEL_SOURCES:
        evidence_class = "proxy_only_learning"
    else:
        evidence_class = "learning_unavailable"
    return {
        "schema_version": "learning-evidence-classification-v1",
        "learning_evidence_class": evidence_class,
        "label_sources": sorted(normalized_sources),
        "source_counts": dict(sorted(counts.items())),
        "record_count": total_records,
        "physical_label_count": md_count,
        "true_trajectory_label_count": true_count,
        "proxy_label_count": proxy_count,
        "has_trajectory_derived_signal": evidence_class == "trajectory_derived_learning",
        "has_md_physical_signal": evidence_class in {"trajectory_derived_learning", "md_physical_label_learning"},
        "proxy_only": evidence_class == "proxy_only_learning",
        "learning_available": evidence_class
        in {"trajectory_derived_learning", "md_physical_label_learning", "proxy_only_learning"},
        "may_claim_trajectory_derived_learning": evidence_class == "trajectory_derived_learning",
        "may_claim_md_physical_learning": evidence_class
        in {"trajectory_derived_learning", "md_physical_label_learning"},
    }


def classify_dataset_learning_evidence(dataset: dict[str, Any], learning_signal: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify learning evidence from a dataset manifest and optional signal summary.

    Args:
        dataset: Training dataset manifest.
        learning_signal: Optional `dataset_physical_learning_signal()` payload.

    Returns:
        Serializable learning-evidence classification payload.
    """

    signal = learning_signal or {}
    physical_summary = dataset.get("physical_summary", {}) if isinstance(dataset.get("physical_summary"), dict) else {}
    return classify_learning_evidence(
        label_sources=signal.get("label_sources") or dataset.get("label_sources", []),
        source_counts=signal.get("source_counts") or dataset.get("label_source_counts", {}),
        record_count=dataset.get("record_count") or signal.get("record_count"),
        physical_label_count=signal.get("physical_label_count") or physical_summary.get("label_count"),
        true_trajectory_label_count=signal.get("true_trajectory_label_count")
        or physical_summary.get("true_trajectory_label_count")
        or physical_summary.get("true_trajectory_merged_label_count"),
    )


def closure_truthfulness(closure_status: str, classification: dict[str, Any]) -> dict[str, Any]:
    """Describe which closure claims are allowed by an evidence classification.

    Args:
        closure_status: Current learning closure status.
        classification: Payload returned by `classify_learning_evidence()`.

    Returns:
        Serializable truthfulness guard payload.
    """

    evidence_class = str(classification.get("learning_evidence_class") or "learning_unavailable")
    closed = closure_status in {"closed_by_adapter", "closed_by_v_phi", "policy_available"}
    trajectory_claim_allowed = closed and evidence_class == "trajectory_derived_learning"
    physical_claim_allowed = closed and evidence_class in {"trajectory_derived_learning", "md_physical_label_learning"}
    return {
        "schema_version": "learning-closure-truthfulness-v1",
        "closure_status": closure_status,
        "learning_evidence_class": evidence_class,
        "may_claim_learning_closed": bool(closed and evidence_class != "learning_unavailable"),
        "may_claim_trajectory_derived_learning_closure": bool(trajectory_claim_allowed),
        "may_claim_md_physical_learning_closure": bool(physical_claim_allowed),
        "must_not_claim_trajectory_derived_learning_closure": not trajectory_claim_allowed,
        "must_not_claim_proxy_as_trajectory_derived": evidence_class == "proxy_only_learning",
    }


def proxy_or_unavailable_learning(evidence_class: str | None) -> bool:
    """Return whether a learning-evidence class cannot close the real physical loop.

    Args:
        evidence_class: Learning evidence class string.

    Returns:
        True when the class is proxy-only or unavailable.
    """

    return str(evidence_class or "learning_unavailable") in {"proxy_only_learning", "learning_unavailable"}


def _normalized_sources(label_sources: Any, source_counts: dict[str, Any] | None) -> set[str]:
    """Normalize label sources from explicit lists and count dictionaries.

    Args:
        label_sources: Raw source list-like value.
        source_counts: Optional source-count dictionary.

    Returns:
        Set of non-empty source strings.
    """

    sources: set[str] = set()
    if isinstance(label_sources, (list, tuple, set)):
        sources.update(str(source) for source in label_sources if source)
    if isinstance(source_counts, dict):
        sources.update(str(source) for source, count in source_counts.items() if source and _safe_int(count) > 0)
    return sources


def _normalized_counts(source_counts: dict[str, Any] | None) -> dict[str, int]:
    """Normalize source-count values to integers.

    Args:
        source_counts: Raw source-count dictionary.

    Returns:
        Dictionary with integer counts and string keys.
    """

    if not isinstance(source_counts, dict):
        return {}
    return {str(source): _safe_int(count) for source, count in source_counts.items() if source and _safe_int(count) > 0}


def _safe_int(value: Any) -> int:
    """Convert a value to a non-negative integer.

    Args:
        value: Candidate numeric value.

    Returns:
        Non-negative integer, or zero when parsing fails.
    """

    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


# End of file: learning-closure evidence classification helpers.
