from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from project_tool.md.trajectory_schema import DETERMINISTIC_PROXY_FALLBACK, TRUE_TRAJECTORY_ANALYSIS


MERGED_PHYSICAL_LABEL_SCHEMA_VERSION = "physical-label-trajectory-merge-v1"
TRAJECTORY_LABEL_SUMMARY_SCHEMA_VERSION = "trajectory-label-summary-v1"


def physical_label_path(run_dir: Path, iteration: int) -> Path:
    """Return the raw physical-label JSONL path.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
    Outputs:
        Path to `physical_labels.jsonl`.
    """

    return run_dir / "artifacts" / "physical_labels" / f"iter_{iteration:03d}" / "physical_labels.jsonl"


def merged_physical_label_path(run_dir: Path, iteration: int) -> Path:
    """Return the merged physical-label JSONL path.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
    Outputs:
        Path to `physical_labels_merged.jsonl`.
    """

    return run_dir / "artifacts" / "physical_labels" / f"iter_{iteration:03d}" / "physical_labels_merged.jsonl"


def trajectory_state_label_path(run_dir: Path, iteration: int) -> Path:
    """Return the trajectory state-label JSONL path.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
    Outputs:
        Path to `trajectory_state_labels.jsonl`.
    """

    return run_dir / "artifacts" / "trajectory_analysis" / f"iter_{iteration:03d}" / "trajectory_state_labels.jsonl"


def resolve_trajectory_state_label_path(run_dir: Path, iteration: int, settings: dict[str, Any] | None = None) -> Path:
    """Resolve the current-iteration trajectory state-label artifact path.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
        settings: Optional run settings containing trajectory-analysis outputs.
    Outputs:
        Existing state-label path when discoverable, otherwise the default path.
    """

    settings = settings or {}
    for path in _trajectory_state_label_candidates(run_dir, iteration, settings):
        if path.exists():
            return path
    return trajectory_state_label_path(run_dir, iteration)


def preferred_physical_label_path(run_dir: Path, iteration: int) -> Path:
    """Return the downstream physical-label path, preferring merged labels.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
    Outputs:
        Merged label path when present, otherwise raw physical-label path.
    """

    merged_path = merged_physical_label_path(run_dir, iteration)
    return merged_path if merged_path.exists() else physical_label_path(run_dir, iteration)


def load_preferred_physical_labels(run_dir: Path, iteration: int) -> list[dict[str, Any]]:
    """Load downstream physical labels, preferring trajectory-merged labels.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
    Outputs:
        Parsed JSONL label records.
    """

    return read_jsonl(preferred_physical_label_path(run_dir, iteration))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into records.

    Inputs:
        path: JSONL path.
    Outputs:
        List of dictionary records; empty when missing.
    """

    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def build_physical_label_trajectory_merge(
    run_dir: Path,
    iteration: int,
    settings: dict[str, Any] | None = None,
    physical_labels: list[dict[str, Any]] | None = None,
    trajectory_labels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Merge trajectory-derived state labels into physical-label records.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
        settings: Optional run settings controlling support thresholds.
        physical_labels: Optional raw physical-label records.
        trajectory_labels: Optional trajectory state-label records.
    Outputs:
        Merge summary with paths and merged records.
    """

    settings = settings or {}
    physical_labels = physical_labels if physical_labels is not None else read_jsonl(physical_label_path(run_dir, iteration))
    state_path = resolve_trajectory_state_label_path(run_dir, iteration, settings)
    trajectory_labels = trajectory_labels if trajectory_labels is not None else read_jsonl(state_path)
    grouped = _group_by_candidate(trajectory_labels)
    state_path_relative = _relative_path(run_dir, state_path) if state_path.exists() else None
    merged_records = [
        _merge_one_label(label, _candidate_trajectory_summary(label, grouped.get(str(label.get("candidate_id")), []), settings, state_path_relative))
        for label in physical_labels
    ]
    output_dir = run_dir / "artifacts" / "physical_labels" / f"iter_{iteration:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = output_dir / "physical_labels_merged.jsonl"
    summary_path = output_dir / "physical_label_trajectory_merge.json"
    report_path = output_dir / "physical_label_trajectory_merge.md"
    summary = _merge_summary(run_dir, iteration, physical_labels, trajectory_labels, merged_records, merged_path, summary_path, report_path, state_path)
    merged_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in merged_records), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_physical_label_trajectory_merge_report(summary), encoding="utf-8")
    return {**summary, "records": merged_records}


def render_physical_label_trajectory_merge_report(summary: dict[str, Any]) -> str:
    """Render a Markdown report for trajectory-to-physical label merge.

    Inputs:
        summary: Merge summary payload.
    Outputs:
        Markdown report text.
    """

    lines = [
        f"# Physical Label Trajectory Merge Iteration {summary.get('iteration')}",
        "",
        f"- Status: `{summary.get('merge_status')}`",
        f"- Raw physical labels: `{summary.get('raw_physical_label_count')}`",
        f"- Trajectory state labels: `{summary.get('trajectory_state_label_count')}`",
        f"- Merged labels: `{summary.get('merged_label_count')}`",
        f"- True trajectory merged labels: `{summary.get('true_trajectory_merged_label_count')}`",
        f"- Label sources: `{json.dumps(summary.get('label_source_counts', {}), sort_keys=True)}`",
        f"- Merged labels path: `{summary.get('paths', {}).get('merged_physical_labels')}`",
        f"- Trajectory state labels path: `{summary.get('paths', {}).get('trajectory_state_labels')}`",
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {item}" for item in summary.get("notes", []))
    lines.append("")
    return "\n".join(lines)


def trajectory_summary_from_label(label: dict[str, Any]) -> dict[str, Any]:
    """Return the nested trajectory summary from a merged label.

    Inputs:
        label: Physical, merged physical, or historical training label.
    Outputs:
        Trajectory summary dictionary or an empty dictionary.
    """

    summary = label.get("trajectory_label") or label.get("trajectory_evidence") or {}
    return summary if isinstance(summary, dict) else {}


def effective_label_source(label: dict[str, Any], fallback: str = "md_physical_label") -> str:
    """Resolve the effective label source for downstream training artifacts.

    Inputs:
        label: Label record.
        fallback: Source used when no explicit source exists.
    Outputs:
        Source string such as `true_trajectory_analysis`.
    """

    if label.get("label_source"):
        return str(label.get("label_source"))
    trajectory = trajectory_summary_from_label(label)
    if trajectory.get("label_source"):
        return str(trajectory.get("label_source"))
    return fallback


def merged_trajectory_fields(label: dict[str, Any]) -> dict[str, Any]:
    """Extract trajectory-derived fields in downstream-compatible names.

    Inputs:
        label: Merged physical-label record.
    Outputs:
        Dictionary containing mesoscopic state, projection, labels, and targets.
    """

    trajectory = trajectory_summary_from_label(label)
    if not trajectory or not trajectory.get("has_true_trajectory_evidence"):
        return {}
    return {
        "label_source": trajectory.get("label_source"),
        "derived_labels": trajectory.get("derived_labels", {}),
        "training_targets": trajectory.get("training_targets", {}),
        "sample_weight": trajectory.get("sample_weight"),
        "label_role": trajectory.get("label_role"),
        "value_class": trajectory.get("value_class"),
        "mesoscopic_state_id": trajectory.get("mesoscopic_state_id"),
        "mesoscopic_region": trajectory.get("mesoscopic_region"),
        "state_occupancy": trajectory.get("state_occupancy"),
        "delta_g_proxy": trajectory.get("delta_g_proxy"),
        "transition_proxy": trajectory.get("transition_proxy"),
        "precision_risk_state": trajectory.get("precision_risk_state"),
        "low_support_state": trajectory.get("low_support_state"),
        "manifold_projection": trajectory.get("manifold_projection", {}),
        "feature_profile": trajectory.get("feature_profile", {}),
        "feature_vector": trajectory.get("feature_vector", []),
        "trajectory_label": trajectory,
    }


def _group_by_candidate(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group trajectory state-label records by candidate ID.

    Inputs:
        records: Trajectory state-label records.
    Outputs:
        Mapping from candidate ID to records.
    """

    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get("candidate_id")), []).append(record)
    return grouped


def _candidate_trajectory_summary(
    physical_label: dict[str, Any],
    candidate_records: list[dict[str, Any]],
    settings: dict[str, Any],
    state_path_relative: str | None,
) -> dict[str, Any]:
    """Summarize trajectory state labels relevant to one physical label.

    Inputs:
        physical_label: Raw physical-label record.
        candidate_records: Candidate-level trajectory state-label records.
        settings: Run settings.
        state_path_relative: Run-relative state-label path.
    Outputs:
        Candidate/job-level trajectory summary.
    """

    md_job_id = str(physical_label.get("md_job_id") or "")
    matched = [item for item in candidate_records if str(item.get("md_job_id") or "") == md_job_id] or list(candidate_records)
    true_records = [item for item in matched if item.get("label_source") == TRUE_TRAJECTORY_ANALYSIS]
    usable_records = true_records or matched
    if not usable_records:
        return _empty_trajectory_summary(physical_label, state_path_relative)
    label_source = TRUE_TRAJECTORY_ANALYSIS if true_records else DETERMINISTIC_PROXY_FALLBACK
    state_counts = Counter(str(item.get("state_id") or "unknown_state") for item in usable_records)
    dominant_state_id, dominant_count = state_counts.most_common(1)[0]
    dominant_records = [item for item in usable_records if str(item.get("state_id") or "unknown_state") == dominant_state_id]
    dominant_record = _best_state_record(dominant_records)
    frame_count = len(usable_records)
    dominant_fraction = dominant_count / max(1, frame_count)
    quality_values = [_safe_float(item.get("quality", {}).get("confidence")) for item in usable_records if isinstance(item.get("quality"), dict)]
    confidence = _mean([value for value in quality_values if value is not None])
    derived = _aggregate_derived_labels(usable_records, dominant_record, dominant_fraction, settings)
    trajectory_fields = _trajectory_numeric_fields(dominant_record, derived)
    training_targets = _training_targets_from_trajectory(derived, trajectory_fields)
    sample_weight = _trajectory_sample_weight(confidence, dominant_fraction, derived, settings)
    label_role, value_class = _trajectory_label_role(training_targets, derived, sample_weight)
    return {
        "schema_version": TRAJECTORY_LABEL_SUMMARY_SCHEMA_VERSION,
        "candidate_id": physical_label.get("candidate_id"),
        "md_job_id": physical_label.get("md_job_id"),
        "label_source": label_source,
        "has_true_trajectory_evidence": label_source == TRUE_TRAJECTORY_ANALYSIS,
        "trajectory_state_label_count": len(matched),
        "true_trajectory_state_label_count": len(true_records),
        "merged_state_label_count": frame_count,
        "state_count": len(state_counts),
        "state_ids": sorted(state_counts),
        "state_frame_counts": dict(sorted(state_counts.items())),
        "dominant_state_id": dominant_state_id,
        "dominant_state_fraction": round(dominant_fraction, 6),
        "confidence": round(float(confidence or 0.0), 4),
        "sample_weight": sample_weight,
        "label_role": label_role,
        "value_class": value_class,
        "derived_labels": derived,
        "training_targets": training_targets,
        "paths": {"trajectory_state_labels": state_path_relative},
        **trajectory_fields,
    }


def _empty_trajectory_summary(physical_label: dict[str, Any], state_path_relative: str | None) -> dict[str, Any]:
    """Build a blocker-style trajectory summary when no true labels exist.

    Inputs:
        physical_label: Raw physical-label record.
        state_path_relative: Run-relative state-label path.
    Outputs:
        Empty trajectory summary with fallback provenance.
    """

    return {
        "schema_version": TRAJECTORY_LABEL_SUMMARY_SCHEMA_VERSION,
        "candidate_id": physical_label.get("candidate_id"),
        "md_job_id": physical_label.get("md_job_id"),
        "label_source": DETERMINISTIC_PROXY_FALLBACK,
        "has_true_trajectory_evidence": False,
        "trajectory_state_label_count": 0,
        "true_trajectory_state_label_count": 0,
        "merged_state_label_count": 0,
        "state_count": 0,
        "state_ids": [],
        "state_frame_counts": {},
        "dominant_state_id": None,
        "dominant_state_fraction": 0.0,
        "confidence": 0.0,
        "sample_weight": None,
        "label_role": None,
        "value_class": None,
        "derived_labels": {},
        "training_targets": {},
        "paths": {"trajectory_state_labels": state_path_relative},
        "blockers": ["no matching true trajectory state labels were available"],
    }


def _best_state_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the strongest representative trajectory state-label record.

    Inputs:
        records: State-label records belonging to one state.
    Outputs:
        Best record by confidence and support.
    """

    return max(
        records,
        key=lambda item: (
            _safe_float(item.get("quality", {}).get("confidence")) or 0.0,
            _safe_float(item.get("frame_support", {}).get("state_occupancy_fraction")) or 0.0,
            -int(item.get("frame_index", 0) or 0),
        ),
    )


def _aggregate_derived_labels(
    records: list[dict[str, Any]],
    dominant_record: dict[str, Any],
    dominant_fraction: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate frame-level trajectory labels into one candidate label.

    Inputs:
        records: Matched trajectory state-label records.
        dominant_record: Representative record for the dominant state.
        dominant_fraction: Fraction of frames in the dominant state.
        settings: Run settings with optional low-support threshold.
    Outputs:
        Derived label dictionary aligned with training and rerank code.
    """

    low_support_threshold = float(settings.get("trajectory_state_low_support_fraction", 0.15) or 0.15)
    dominant_derived = dominant_record.get("derived_labels", {}) if isinstance(dominant_record.get("derived_labels"), dict) else {}
    stable_basin = bool(dominant_derived.get("stable_basin") and dominant_fraction >= 0.5)
    near_fel = bool(dominant_derived.get("near_fel_minimum") and dominant_fraction >= 0.5)
    transition = any(bool((item.get("derived_labels") or {}).get("transition")) for item in records)
    high_uncertainty = any(bool((item.get("derived_labels") or {}).get("high_uncertainty")) for item in records)
    insufficient = any(bool((item.get("derived_labels") or {}).get("insufficient_sampling")) for item in records)
    support_fraction = _safe_float(dominant_record.get("frame_support", {}).get("state_occupancy_fraction")) or dominant_fraction
    low_support = bool(high_uncertainty or insufficient or support_fraction < low_support_threshold)
    unstable = any(bool((item.get("derived_labels") or {}).get("unstable")) for item in records) and not stable_basin
    mesoscopic_region = "trajectory_state"
    if stable_basin or near_fel:
        mesoscopic_region = "stable_basin_core"
    elif transition:
        mesoscopic_region = "transition_edge"
    elif low_support:
        mesoscopic_region = "uncertain_hole"
    elif unstable:
        mesoscopic_region = "high_risk_edge"
    return {
        "stable_basin": stable_basin,
        "unstable_or_drifted": unstable,
        "transition_path": transition,
        "near_fel_minimum": near_fel,
        "high_uncertainty": high_uncertainty or insufficient or dominant_fraction < 0.5,
        "low_support_state": low_support,
        "coverage_gap": low_support or dominant_fraction < 0.5,
        "mesoscopic_region": mesoscopic_region,
        "label_schema": "trajectory-state-merged-labels-v1",
    }


def _trajectory_numeric_fields(dominant_record: dict[str, Any], derived_labels: dict[str, Any]) -> dict[str, Any]:
    """Extract numeric mesoscopic fields from the dominant trajectory record.

    Inputs:
        dominant_record: Representative trajectory state-label record.
        derived_labels: Aggregated derived labels.
    Outputs:
        Downstream-compatible state, projection, and feature fields.
    """

    frame_support = dominant_record.get("frame_support", {}) if isinstance(dominant_record.get("frame_support"), dict) else {}
    fes = dominant_record.get("fes", {}) if isinstance(dominant_record.get("fes"), dict) else {}
    projection = dominant_record.get("projection", {}) if isinstance(dominant_record.get("projection"), dict) else {}
    features = dominant_record.get("trajectory_features", {}) if isinstance(dominant_record.get("trajectory_features"), dict) else {}
    projection_coords = projection.get("coordinates") if isinstance(projection.get("coordinates"), list) else []
    transition_proxy = _safe_float(frame_support.get("transition_support_fraction"))
    if derived_labels.get("transition_path"):
        transition_proxy = max(0.45, transition_proxy or 0.0)
    return {
        "mesoscopic_state_id": dominant_record.get("state_id"),
        "mesoscopic_region": derived_labels.get("mesoscopic_region"),
        "state_occupancy": _safe_float(frame_support.get("state_occupancy_fraction")) or _safe_float(fes.get("occupancy_fraction")),
        "delta_g_proxy": _safe_float(fes.get("free_energy_kj_mol")),
        "transition_proxy": round(float(transition_proxy or 0.0), 6),
        "precision_risk_state": bool(derived_labels.get("unstable_or_drifted")),
        "low_support_state": bool(derived_labels.get("low_support_state")),
        "manifold_projection": {
            "pc1": _safe_float(projection_coords[0]) if len(projection_coords) > 0 else 0.0,
            "pc2": _safe_float(projection_coords[1]) if len(projection_coords) > 1 else 0.0,
            "projection_method": projection.get("method"),
        },
        "feature_profile": features.get("feature_map", {}) if isinstance(features.get("feature_map"), dict) else {},
        "feature_vector": features.get("feature_vector", []) if isinstance(features.get("feature_vector"), list) else [],
    }


def _training_targets_from_trajectory(derived_labels: dict[str, Any], trajectory_fields: dict[str, Any]) -> dict[str, Any]:
    """Build generation-action targets from merged trajectory labels.

    Inputs:
        derived_labels: Aggregated trajectory labels.
        trajectory_fields: Numeric trajectory fields.
    Outputs:
        Prefer/avoid/explore target dictionary.
    """

    prefer = bool(derived_labels.get("stable_basin") or derived_labels.get("near_fel_minimum"))
    avoid = bool(derived_labels.get("unstable_or_drifted") or trajectory_fields.get("precision_risk_state"))
    explore = bool(derived_labels.get("transition_path") or derived_labels.get("coverage_gap") or derived_labels.get("high_uncertainty"))
    return {
        "prefer_for_generation": prefer,
        "avoid_for_generation": avoid,
        "explore_for_generation": explore,
        "stable_basin_target": bool(derived_labels.get("stable_basin")),
        "near_fel_target": bool(derived_labels.get("near_fel_minimum")),
        "transition_target": bool(derived_labels.get("transition_path")),
        "uncertainty_target": bool(derived_labels.get("high_uncertainty")),
    }


def _trajectory_sample_weight(
    confidence: float | None,
    dominant_fraction: float,
    derived_labels: dict[str, Any],
    settings: dict[str, Any],
) -> float:
    """Compute a bounded sample weight for true trajectory labels.

    Inputs:
        confidence: Mean trajectory label confidence.
        dominant_fraction: Dominant-state frame fraction.
        derived_labels: Aggregated trajectory labels.
        settings: Run settings with optional adapter max weight.
    Outputs:
        Sample weight float.
    """

    maximum = float(settings.get("adapter_max_sample_weight", 2.0) or 2.0)
    confidence_value = float(confidence or 0.0)
    weight = 0.2 + 0.5 * confidence_value + 0.3 * max(0.0, min(1.0, dominant_fraction))
    if derived_labels.get("high_uncertainty"):
        weight *= 0.75
    if derived_labels.get("near_fel_minimum"):
        weight *= 1.1
    return round(max(0.05, min(maximum, weight)), 4)


def _trajectory_label_role(training_targets: dict[str, Any], derived_labels: dict[str, Any], sample_weight: float) -> tuple[str, str]:
    """Resolve label role and value class for merged trajectory labels.

    Inputs:
        training_targets: Prefer/avoid/explore target dictionary.
        derived_labels: Aggregated trajectory labels.
        sample_weight: Computed sample weight.
    Outputs:
        `(label_role, value_class)` tuple.
    """

    if training_targets.get("avoid_for_generation"):
        return "negative_true_trajectory", "low_value"
    if training_targets.get("prefer_for_generation"):
        return "positive_true_trajectory", "high_value" if sample_weight >= 0.6 and derived_labels.get("near_fel_minimum") else "medium_value"
    if training_targets.get("explore_for_generation"):
        return "explore_true_trajectory", "medium_value"
    return "ignore_true_trajectory", "discarded"


def _merge_one_label(label: dict[str, Any], trajectory_summary: dict[str, Any]) -> dict[str, Any]:
    """Attach one trajectory summary to one physical-label record.

    Inputs:
        label: Raw physical-label record.
        trajectory_summary: Candidate/job-level trajectory summary.
    Outputs:
        Merged physical-label record.
    """

    merged = dict(label)
    merged["schema_version"] = MERGED_PHYSICAL_LABEL_SCHEMA_VERSION
    merged["physical_label_schema_version"] = label.get("schema_version")
    merged["physical_label_source"] = _physical_label_source(label)
    merged["trajectory_label"] = trajectory_summary
    has_true = bool(trajectory_summary.get("has_true_trajectory_evidence"))
    if has_true:
        merged["label_source"] = trajectory_summary.get("label_source")
        _merge_downstream_fields(merged, trajectory_summary)
    else:
        merged["label_source"] = label.get("label_source") or _physical_label_source(label)
    paths = dict(merged.get("paths", {}) if isinstance(merged.get("paths"), dict) else {})
    if trajectory_summary.get("paths", {}).get("trajectory_state_labels"):
        paths["trajectory_state_labels"] = trajectory_summary["paths"]["trajectory_state_labels"]
    merged["paths"] = paths
    return merged


def _merge_downstream_fields(merged: dict[str, Any], trajectory_summary: dict[str, Any]) -> None:
    """Copy trajectory fields into downstream-compatible top-level keys.

    Inputs:
        merged: Mutable merged label.
        trajectory_summary: Candidate/job-level trajectory summary.
    Outputs:
        None; `merged` is updated in place.
    """

    fields = merged_trajectory_fields({"trajectory_label": trajectory_summary})
    for key, value in fields.items():
        if key == "trajectory_label":
            continue
        if value is not None:
            merged[key] = value


def _merge_summary(
    run_dir: Path,
    iteration: int,
    physical_labels: list[dict[str, Any]],
    trajectory_labels: list[dict[str, Any]],
    merged_records: list[dict[str, Any]],
    merged_path: Path,
    summary_path: Path,
    report_path: Path,
    state_path: Path,
) -> dict[str, Any]:
    """Summarize the trajectory-to-physical label merge.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
        physical_labels: Raw physical-label records.
        trajectory_labels: Raw trajectory state-label records.
        merged_records: Merged physical-label records.
        merged_path: Output merged-label path.
        summary_path: Output summary path.
        report_path: Output report path.
        state_path: Resolved trajectory state-label path.
    Outputs:
        Merge summary payload.
    """

    true_count = sum(1 for record in merged_records if record.get("label_source") == TRUE_TRAJECTORY_ANALYSIS)
    source_counts = Counter(str(record.get("label_source") or "unknown") for record in merged_records)
    status = "merged_true_trajectory_labels" if true_count else "no_true_trajectory_labels_merged"
    return {
        "schema_version": "physical-label-trajectory-merge-summary-v1",
        "iteration": iteration,
        "merge_status": status,
        "raw_physical_label_count": len(physical_labels),
        "trajectory_state_label_count": len(trajectory_labels),
        "merged_label_count": len(merged_records),
        "true_trajectory_merged_label_count": true_count,
        "candidate_count": len({str(record.get("candidate_id")) for record in merged_records if record.get("candidate_id")}),
        "label_source_counts": dict(sorted(source_counts.items())),
        "paths": {
            "raw_physical_labels": _relative_path(run_dir, physical_label_path(run_dir, iteration)),
            "merged_physical_labels": _relative_path(run_dir, merged_path),
            "trajectory_state_labels": _relative_path(run_dir, state_path),
            "merge_summary": _relative_path(run_dir, summary_path),
            "merge_report": _relative_path(run_dir, report_path),
        },
        "notes": [
            "Merged labels preserve raw MD physical evidence and add trajectory-derived mesoscopic fields when true state labels exist.",
            "Records with `label_source=true_trajectory_analysis` are allowed to drive adapter/V_phi/rerank targets.",
            "Records without true trajectory evidence retain physical-label provenance and must not be reported as true MSM/FEL labels.",
        ],
    }


def _physical_label_source(label: dict[str, Any]) -> str:
    """Infer the raw physical label source family.

    Inputs:
        label: Raw label record.
    Outputs:
        Source family string.
    """

    if label.get("schema_version") == "historical-md-training-label-v1":
        return "historical_md_review"
    if label.get("schema_version") == "physical-label-v1":
        return "md_physical_label"
    return str(label.get("label_source") or label.get("schema_version") or "unknown_physical_label")


def _relative_path(run_dir: Path, path: Path) -> str:
    """Render a path relative to the active run when possible.

    Inputs:
        run_dir: Active run directory.
        path: Candidate path.
    Outputs:
        Relative path string when possible.
    """

    try:
        return str(path.relative_to(run_dir))
    except ValueError:
        return str(path)


def _trajectory_state_label_candidates(run_dir: Path, iteration: int, settings: dict[str, Any]) -> list[Path]:
    """List candidate current-iteration trajectory state-label paths.

    Inputs:
        run_dir: Active run directory.
        iteration: Iteration number.
        settings: Run settings that may contain execution or manifest paths.
    Outputs:
        Ordered unique candidate paths.
    """

    candidates: list[Path] = []
    for key in ("trajectory_analysis_state_labels", "last_trajectory_analysis_state_labels"):
        _append_candidate(candidates, run_dir, settings.get(key))
    execution_payload = _read_json_path(run_dir, settings.get("trajectory_analysis_execution"))
    outputs = execution_payload.get("paths", {}).get("outputs", []) if isinstance(execution_payload, dict) else []
    for output_path in outputs:
        if str(output_path).endswith("trajectory_state_labels.jsonl"):
            _append_candidate(candidates, run_dir, output_path)
    manifest_payload = _read_json_path(run_dir, settings.get("trajectory_analysis_manifest"))
    output_dir = manifest_payload.get("artifact_contract", {}).get("output_dir") if isinstance(manifest_payload, dict) else None
    if output_dir:
        _append_candidate(candidates, run_dir, Path(str(output_dir)) / "trajectory_state_labels.jsonl")
    _append_candidate(candidates, run_dir, trajectory_state_label_path(run_dir, iteration))
    return _deduplicate_paths(candidates)


def _append_candidate(candidates: list[Path], run_dir: Path, value: Any) -> None:
    """Append a normalized candidate path when a value is present.

    Inputs:
        candidates: Mutable candidate list.
        run_dir: Active run directory.
        value: Path-like value from settings or artifacts.
    Outputs:
        None; candidates may be updated.
    """

    if not value:
        return
    path = Path(str(value))
    candidates.append(path if path.is_absolute() else run_dir / path)


def _read_json_path(run_dir: Path, value: Any) -> dict[str, Any]:
    """Read a JSON artifact referenced by run-relative or absolute path.

    Inputs:
        run_dir: Active run directory.
        value: Path-like value.
    Outputs:
        Parsed JSON dictionary, or empty dictionary when unavailable.
    """

    if not value:
        return {}
    path = Path(str(value))
    if not path.is_absolute():
        path = run_dir / path
    if not path.exists() or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _deduplicate_paths(paths: list[Path]) -> list[Path]:
    """Deduplicate candidate paths while preserving order.

    Inputs:
        paths: Candidate paths.
    Outputs:
        Ordered unique paths.
    """

    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _safe_float(value: Any) -> float | None:
    """Convert a value to float when possible.

    Inputs:
        value: Candidate numeric value.
    Outputs:
        Float or None.
    """

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values: list[float]) -> float:
    """Compute a mean value with empty-list safety.

    Inputs:
        values: Numeric values.
    Outputs:
        Mean float.
    """

    return sum(values) / len(values) if values else 0.0


# End of file: trajectory-derived physical-label merge helpers.
