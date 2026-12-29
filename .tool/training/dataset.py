from __future__ import annotations

import json
from pathlib import Path
import random

from project_tool.evaluation.trajectory_label_merge import (
    effective_label_source,
    load_preferred_physical_labels,
    merged_trajectory_fields,
    preferred_physical_label_path,
)


ADAPTER_TARGET_SCHEMA_VERSION = "boltz-adapter-target-v1"
ADAPTER_DATASET_CONTRACT_VERSION = "boltz-adapter-dataset-contract-v1"


def build_training_dataset(run_dir: Path, iteration: int, settings: dict) -> dict:
    """Build a train/validation manifest for Boltz adaptation.

    Args:
        run_dir: Active run directory.
        iteration: Current active-learning iteration.
        settings: Run settings controlling split and item limits.

    Returns:
        Serializable dataset summary and split manifest.
    """

    if bool(settings.get("md_traj_review_mode")):
        return _build_historical_md_training_dataset(run_dir, iteration, settings)

    task = _read_json(run_dir / "config" / "task.json", default={})
    manifest = _read_json(run_dir / f"artifacts/experiments/iter_{iteration:03d}/structure_manifest.json", default={"records": []})
    metrics = _read_json(run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json", default={})
    physical_summary = _read_json(
        run_dir / "artifacts" / "physical_labels" / f"iter_{iteration:03d}" / "physical_label_summary.json",
        default={},
    )
    physical_labels = load_preferred_physical_labels(run_dir, iteration)
    label_by_candidate = _best_label_by_candidate(physical_labels)
    conformation = _read_json(run_dir / "artifacts" / "conformation" / f"iter_{iteration:03d}" / "conformation_evidence.json", default={})
    conformation_by_candidate = {str(item.get("candidate_id")): item for item in conformation.get("by_candidate", {}).values()}
    records = []
    for structure in manifest.get("records", []):
        problem = _problem_by_id(task, str(structure.get("problem_id")))
        candidate_id = _candidate_id(structure, iteration)
        label = label_by_candidate.get(candidate_id, {})
        conformation_item = conformation_by_candidate.get(candidate_id, {})
        trajectory_fields = merged_trajectory_fields(label)
        weak_target = _weak_target(structure, metrics, label, conformation_item)
        records.append(
            {
                "candidate_id": candidate_id,
                "problem_id": str(structure.get("problem_id")),
                "problem_name": structure.get("problem_name"),
                "sequence": problem.get("sequence", ""),
                "sequence_length": int(structure.get("sequence_length", len(problem.get("sequence", "")) or 0)),
                "cif_path": structure.get("cif_path"),
                "generator": structure.get("generator"),
                "backend": structure.get("backend"),
                "iteration": iteration,
                "seed": structure.get("seed"),
                "weak_label_source": _dataset_label_source(label),
                "weak_target": weak_target,
                "md_label": label,
                "conformation_state_id": conformation_item.get("state_id"),
                "mesoscopic_state_id": trajectory_fields.get("mesoscopic_state_id") or conformation_item.get("state_id"),
                "mesoscopic_region": trajectory_fields.get("mesoscopic_region") or conformation_item.get("manifold_region"),
                "state_occupancy": _first_non_null(trajectory_fields.get("state_occupancy"), conformation_item.get("state_occupancy")),
                "delta_g_proxy": _first_non_null(trajectory_fields.get("delta_g_proxy"), conformation_item.get("delta_g_proxy")),
                "transition_proxy": _first_non_null(trajectory_fields.get("transition_proxy"), conformation_item.get("transition_proxy")),
                "precision_risk_state": _first_non_null(trajectory_fields.get("precision_risk_state"), conformation_item.get("precision_risk_state")),
                "low_support_state": _first_non_null(trajectory_fields.get("low_support_state"), conformation_item.get("low_support_state")),
                "manifold_projection": trajectory_fields.get("manifold_projection") or conformation_item.get("manifold_projection", {}),
                "feature_profile": trajectory_fields.get("feature_profile") or conformation_item.get("feature_profile", {}),
                "feature_vector": trajectory_fields.get("feature_vector") or conformation_item.get("feature_vector", []),
                "derived_labels": trajectory_fields.get("derived_labels") or label.get("derived_labels", {}),
                "training_targets": trajectory_fields.get("training_targets") or label.get("training_targets", {}),
                "sample_weight": _first_non_null(trajectory_fields.get("sample_weight"), label.get("sample_weight")),
                "label_role": trajectory_fields.get("label_role") or label.get("label_role"),
                "value_class": trajectory_fields.get("value_class") or label.get("value_class"),
                "trajectory_label": trajectory_fields.get("trajectory_label", {}),
            }
        )
    records = _with_adapter_training_targets(_bounded_records(records, settings), settings)
    train, validation = _split_records(records, settings)
    label_source_counts = _count_by(records, "weak_label_source")
    return {
        "schema_version": "boltz-adaptation-dataset-v1",
        "adapter_target_schema_version": ADAPTER_TARGET_SCHEMA_VERSION,
        "iteration": iteration,
        "record_count": len(records),
        "train_count": len(train),
        "validation_count": len(validation),
        "label_sources": sorted({item["weak_label_source"] for item in records}),
        "label_source_counts": label_source_counts,
        "trajectory_label_summary": _trajectory_label_summary(records, run_dir, iteration),
        "adapter_training_contract": _adapter_training_contract(records),
        "adapter_target_summary": _adapter_target_summary(records),
        "sample_weight_summary": _sample_weight_summary(records),
        "label_role_summary": _label_role_summary(records),
        "physical_summary": physical_summary,
        "mesoscopic_summary": {
            "region_counts": _count_by(records, "mesoscopic_region"),
            "state_count": len({item.get("mesoscopic_state_id") for item in records if item.get("mesoscopic_state_id")}),
        },
        "metrics_summary": {
            "proxy_score": metrics.get("proxy_score"),
            "diversity_score": metrics.get("diversity_score"),
            "redundancy_rate": metrics.get("redundancy_rate"),
            "invalid_file_count": metrics.get("invalid_file_count"),
        },
        "train": train,
        "validation": validation,
        "notes": [
            "First-round records use weak labels from Boltz candidates and proxy metrics when MD labels are absent.",
            "Later records include MD-derived physical labels when available.",
            "Hidden competition ground-truth structures are not used.",
        ],
    }


def _build_historical_md_training_dataset(run_dir: Path, iteration: int, settings: dict) -> dict:
    """Build a training dataset from historical MD trajectory review labels.

    Args:
        run_dir: Active run directory.
        iteration: Current review-mode iteration.
        settings: Run settings with `historical_md_review_manifest`.

    Returns:
        Dataset manifest using historical MD labels and source structures.
    """

    task = _read_json(run_dir / "config" / "task.json", default={})
    review_manifest_path = run_dir / str(settings.get("historical_md_review_manifest", ""))
    usable_manifest = _read_json(review_manifest_path, default={"records": []})
    labels = _read_jsonl(run_dir / "artifacts" / "training" / f"iter_{iteration:03d}" / "historical_md_training_labels.jsonl")
    labels_by_job = {str(label.get("md_job_id")): label for label in labels if label.get("md_job_id")}
    records = []
    for item in usable_manifest.get("records", []):
        label = labels_by_job.get(str(item.get("md_job_id")), {})
        problem_id = str(item.get("problem_id") or _problem_id_from_candidate(str(item.get("candidate_id"))))
        problem = _problem_by_id(task, problem_id)
        records.append(
            {
                "candidate_id": item.get("candidate_id"),
                "md_job_id": item.get("md_job_id"),
                "problem_id": problem_id,
                "problem_name": problem.get("name"),
                "sequence": problem.get("sequence", ""),
                "sequence_length": len(problem.get("sequence", "")),
                "cif_path": item.get("structure_path"),
                "generator": "historical_md_review",
                "backend": "historical_reuse",
                "iteration": iteration,
                "source_iteration": item.get("source_iteration"),
                "seed": None,
                "weak_label_source": "historical_md_review",
                "weak_target": _historical_md_target(item, label),
                "md_label": item.get("physical_label", {}),
                "historical_md_label": label,
                "sample_weight": item.get("sample_weight", label.get("sample_weight", 0.0)),
                "value_class": item.get("value_class"),
                "label_role": item.get("label_role") or label.get("label_role"),
                "derived_labels": item.get("derived_labels") or label.get("derived_labels", {}),
                "physical_feature_summary": item.get("physical_feature_summary") or label.get("physical_feature_summary", {}),
                "replicate_context": item.get("replicate_context") or label.get("replicate_context", {}),
                "fes_proxy": item.get("fes_proxy") or label.get("fes_proxy", {}),
                "mesoscopic_state_id": item.get("conformation_state_id") or label.get("mesoscopic_state_id"),
                "mesoscopic_region": item.get("conformation_region") or label.get("mesoscopic_region"),
                "state_occupancy": item.get("state_occupancy") if item.get("state_occupancy") is not None else label.get("state_occupancy"),
                "delta_g_proxy": item.get("delta_g_proxy") if item.get("delta_g_proxy") is not None else label.get("delta_g_proxy"),
                "transition_proxy": item.get("transition_proxy") if item.get("transition_proxy") is not None else label.get("transition_proxy"),
                "precision_risk_state": item.get("precision_risk_state") or label.get("precision_risk_state"),
                "low_support_state": item.get("low_support_state") or label.get("low_support_state"),
                "manifold_projection": item.get("manifold_projection") or label.get("manifold_projection", {}),
                "feature_profile": item.get("feature_profile") or label.get("feature_profile", {}),
                "feature_vector": item.get("feature_vector") or label.get("feature_vector", []),
                "training_targets": label.get("training_targets", {}),
                "evidence_paths": item.get("evidence_paths", []),
            }
        )
    records = _with_adapter_training_targets(_bounded_records(records, settings), settings)
    train, validation = _split_records(records, settings)
    return {
        "schema_version": "boltz-adaptation-dataset-v1",
        "adapter_target_schema_version": ADAPTER_TARGET_SCHEMA_VERSION,
        "dataset_mode": "historical_md_review",
        "iteration": iteration,
        "record_count": len(records),
        "train_count": len(train),
        "validation_count": len(validation),
        "label_sources": sorted({item["weak_label_source"] for item in records}),
        "adapter_training_contract": _adapter_training_contract(records),
        "adapter_target_summary": _adapter_target_summary(records),
        "sample_weight_summary": _sample_weight_summary(records),
        "label_role_summary": _label_role_summary(records),
        "source_iterations": sorted({item.get("source_iteration") for item in records if item.get("source_iteration") is not None}),
        "historical_md_review_manifest": str(review_manifest_path.relative_to(run_dir)) if review_manifest_path.exists() else None,
        "physical_summary": {
            "label_count": len(labels),
            "usable_trajectory_count": usable_manifest.get("usable_count", len(records)),
            "value_class_counts": _count_by(records, "value_class"),
            "label_role_counts": _count_by(records, "label_role"),
            "derived_label_counts": _derived_label_counts(records),
        },
        "mesoscopic_summary": {
            "region_counts": _count_by(records, "mesoscopic_region"),
            "state_count": len({item.get("mesoscopic_state_id") for item in records if item.get("mesoscopic_state_id")}),
        },
        "metrics_summary": {
            "proxy_score": None,
            "diversity_score": None,
            "redundancy_rate": None,
            "invalid_file_count": None,
        },
        "train": train,
        "validation": validation,
        "notes": [
            "This dataset was built in MD trajectory review mode from prior run artifacts.",
            "No new structure generation or new MD simulation is included in this dataset.",
            "Records are weighted by historical trajectory value class and physical label confidence.",
        ],
    }


def render_dataset_report(dataset: dict) -> str:
    """Render a compact dataset report."""

    return f"""# Boltz Adaptation Dataset

- Iteration: {dataset.get("iteration")}
- Records: {dataset.get("record_count")}
- Train records: {dataset.get("train_count")}
- Validation records: {dataset.get("validation_count")}
- Label sources: {", ".join(dataset.get("label_sources") or [])}
- Label source counts: `{json.dumps(dataset.get("label_source_counts", {}), ensure_ascii=False)}`
- True trajectory records: {dataset.get("trajectory_label_summary", {}).get("true_trajectory_record_count", 0)}
- Proxy score: {dataset.get("metrics_summary", {}).get("proxy_score")}
- Diversity score: {dataset.get("metrics_summary", {}).get("diversity_score")}
- Physical label count: {dataset.get("physical_summary", {}).get("label_count", 0)}
- Mesoscopic state count: {dataset.get("mesoscopic_summary", {}).get("state_count", 0)}
- Mesoscopic regions: `{json.dumps(dataset.get("mesoscopic_summary", {}).get("region_counts", {}), ensure_ascii=False)}`
- Adapter target schema: `{dataset.get("adapter_target_schema_version")}`
- Adapter targets: `{json.dumps(dataset.get("adapter_target_summary", {}), ensure_ascii=False)}`
- Sample weights: `{json.dumps(dataset.get("sample_weight_summary", {}), ensure_ascii=False)}`

## Policy

The first round uses weak supervision from sequence-conditioned Boltz outputs,
diversity, uncertainty, and proxy structure metrics. Once MD labels exist, the
dataset includes simulation-derived physical evidence such as stability,
preflight rejection, energy/RMSD summaries, and confidence.
Every record also exposes `adapter_training_target`, so external adapter
training commands can read positive/negative/explore targets and sample weights
without depending on workflow-internal label schemas.

## Compliance

No hidden competition ground-truth structures, raw forbidden trajectories, or
official scores are used.
"""


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON with a default when missing."""

    if not path.exists() or not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    """Read JSONL records when present."""

    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _best_label_by_candidate(labels: list[dict]) -> dict[str, dict]:
    """Choose one best downstream label per candidate.

    Args:
        labels: Physical-label records, preferably trajectory-merged records.

    Returns:
        Candidate-to-label mapping.
    """

    grouped: dict[str, list[dict]] = {}
    for label in labels:
        if label.get("candidate_id"):
            grouped.setdefault(str(label.get("candidate_id")), []).append(label)
    return {candidate_id: max(items, key=_label_priority) for candidate_id, items in grouped.items()}


def _label_priority(label: dict) -> tuple:
    """Rank labels for candidate-level dataset construction.

    Args:
        label: Physical-label record.

    Returns:
        Sortable priority tuple.
    """

    trajectory_fields = merged_trajectory_fields(label)
    quality = label.get("quality", {}) if isinstance(label.get("quality"), dict) else {}
    labels = label.get("labels", {}) if isinstance(label.get("labels"), dict) else {}
    confidence = _safe_float(quality.get("confidence"), 0.0)
    sample_weight = _safe_float(trajectory_fields.get("sample_weight"), _safe_float(label.get("sample_weight"), confidence))
    return (
        effective_label_source(label) == "true_trajectory_analysis",
        sample_weight,
        confidence,
        not bool(labels.get("md_preflight_rejected")),
    )


def _dataset_label_source(label: dict) -> str:
    """Resolve dataset label source for one candidate.

    Args:
        label: Physical-label record.

    Returns:
        Dataset label-source string.
    """

    if not label:
        return "boltz_proxy_and_diversity"
    return effective_label_source(label, "md_physical_label")


def _problem_by_id(task: dict, problem_id: str) -> dict:
    """Find task problem metadata by ID."""

    for problem in task.get("problems", []):
        if str(problem.get("problem_id")) == problem_id:
            return problem
    return {}


def _candidate_id(structure: dict, iteration: int | None = None) -> str:
    """Create the MD/physical-label candidate ID from a structure record.

    Args:
        structure: Structure manifest record.
        iteration: Current iteration used when the record lacks one.

    Returns:
        Candidate ID shared by active-learning, MD, physical-label, and dataset artifacts.
    """

    if structure.get("candidate_id"):
        return str(structure.get("candidate_id"))
    problem_id = str(structure.get("problem_id"))
    record_iteration = int(structure.get("iteration", iteration if iteration is not None else 0) or 0)
    conformer_id = int(structure.get("conformer_id", 0) or 0)
    if record_iteration > 0 and conformer_id > 0:
        return f"{problem_id}_iter{record_iteration:03d}_conf{conformer_id:02d}"
    return f"{problem_id}_conf{structure.get('conformer_id')}"


def _problem_id_from_candidate(candidate_id: str) -> str:
    """Infer problem ID from a workflow candidate ID.

    Args:
        candidate_id: Candidate ID such as `1_iter021_conf06`.

    Returns:
        Problem ID string.
    """

    return str(candidate_id).split("_", 1)[0]


def _historical_md_target(item: dict, label: dict) -> dict:
    """Build a weak target from historical MD review evidence.

    Args:
        item: Usable trajectory review record.
        label: Historical MD training label.

    Returns:
        Weak training target dictionary.
    """

    value_class = str(item.get("value_class") or label.get("value_class") or "discarded")
    stable = bool(label.get("stable_after_relaxation"))
    confidence = float(label.get("confidence") or 0.0)
    sample_weight = float(item.get("sample_weight", label.get("sample_weight", 0.0)) or 0.0)
    derived_labels = item.get("derived_labels") or label.get("derived_labels", {})
    training_targets = label.get("training_targets", {})
    prefer = bool(training_targets.get("prefer_for_generation", stable and value_class in {"high_value", "medium_value"}))
    avoid = bool(training_targets.get("avoid_for_generation", value_class == "low_value" or derived_labels.get("unstable_or_drifted")))
    explore = bool(training_targets.get("explore_for_generation", derived_labels.get("transition_path") or derived_labels.get("coverage_gap")))
    return {
        "prefer_for_generation": prefer,
        "avoid_for_generation": avoid,
        "explore_for_generation": explore,
        "stability_score": 1.0 if stable else 0.0,
        "confidence": round(confidence, 4),
        "sample_weight": round(sample_weight, 4),
        "value_class": value_class,
        "label_role": item.get("label_role") or label.get("label_role"),
        "source_iteration": item.get("source_iteration"),
        "historical_md_review": True,
        "stable_basin": bool(derived_labels.get("stable_basin")),
        "near_fel_minimum": bool(derived_labels.get("near_fel_minimum")),
        "transition_path": bool(derived_labels.get("transition_path")),
        "high_uncertainty": bool(derived_labels.get("high_uncertainty")),
        "coverage_gap": bool(derived_labels.get("coverage_gap")),
    }


def _weak_target(structure: dict, metrics: dict, label: dict, conformation_item: dict | None = None) -> dict:
    """Create a weak adaptation target from proxy and physical evidence."""

    labels = label.get("labels", {}) if isinstance(label, dict) else {}
    quality = label.get("quality", {}) if isinstance(label, dict) else {}
    trajectory_fields = merged_trajectory_fields(label) if isinstance(label, dict) else {}
    derived_labels = trajectory_fields.get("derived_labels") or (label.get("derived_labels", {}) if isinstance(label, dict) else {})
    training_targets = trajectory_fields.get("training_targets") or (label.get("training_targets", {}) if isinstance(label, dict) else {})
    conformation_item = conformation_item or {}
    region = str(trajectory_fields.get("mesoscopic_region") or conformation_item.get("manifold_region") or "")
    stability = 1.0 if labels.get("stable_after_relaxation") else 0.0
    confidence = float(quality.get("confidence", 0.0)) if label else 0.25
    if trajectory_fields:
        confidence = max(confidence, float(trajectory_fields.get("trajectory_label", {}).get("confidence", 0.0) or 0.0))
        if derived_labels.get("stable_basin") or derived_labels.get("near_fel_minimum"):
            stability = 1.0
        elif derived_labels.get("transition_path"):
            stability = max(stability, 0.35)
    if not label:
        stability = max(0.0, min(1.0, float(metrics.get("proxy_score", 0.0))))
    state_occupancy = _first_non_null(trajectory_fields.get("state_occupancy"), conformation_item.get("state_occupancy"))
    delta_g_proxy = _first_non_null(trajectory_fields.get("delta_g_proxy"), conformation_item.get("delta_g_proxy"))
    transition_proxy = _first_non_null(trajectory_fields.get("transition_proxy"), conformation_item.get("transition_proxy"))
    precision_risk = bool(_first_non_null(trajectory_fields.get("precision_risk_state"), conformation_item.get("precision_risk_state")))
    return {
        "prefer_for_generation": bool(training_targets.get("prefer_for_generation") or stability >= 0.5 or not label or region == "stable_basin_core"),
        "avoid_for_generation": bool(
            training_targets.get("avoid_for_generation")
            or labels.get("md_preflight_rejected", False)
            or derived_labels.get("unstable_or_drifted")
            or region == "high_risk_edge"
            or precision_risk
        ),
        "explore_for_generation": bool(
            training_targets.get("explore_for_generation")
            or derived_labels.get("transition_path")
            or derived_labels.get("coverage_gap")
            or region in {"transition_edge", "uncertain_hole", "coverage_gap_region"}
        ),
        "stability_score": round(stability, 4),
        "confidence": round(confidence, 4),
        "sample_weight": round(max(0.1, _safe_float(trajectory_fields.get("sample_weight"), confidence)), 4),
        "diversity_score": metrics.get("diversity_score"),
        "proxy_score": metrics.get("proxy_score"),
        "md_preflight_rejected": bool(labels.get("md_preflight_rejected", False)),
        "dry_run_baseline": bool(structure.get("dry_run_baseline", False)),
        "mesoscopic_region": region,
        "mesoscopic_state_id": trajectory_fields.get("mesoscopic_state_id") or conformation_item.get("state_id"),
        "state_occupancy": state_occupancy,
        "delta_g_proxy": delta_g_proxy,
        "transition_proxy": transition_proxy,
        "stable_basin": bool(derived_labels.get("stable_basin")),
        "near_fel_minimum": bool(derived_labels.get("near_fel_minimum")),
        "transition_path": bool(derived_labels.get("transition_path")),
        "high_uncertainty": bool(derived_labels.get("high_uncertainty")),
        "coverage_gap": bool(derived_labels.get("coverage_gap")),
        "precision_risk_state": precision_risk,
    }


def _with_adapter_training_targets(records: list[dict], settings: dict) -> list[dict]:
    """Attach normalized adapter training targets to dataset records.

    Args:
        records: Dataset records before train/validation split.
        settings: Run settings controlling optional loss weights.

    Returns:
        Records with `adapter_training_target` attached.
    """

    return [
        {
            **record,
            "adapter_training_target": _adapter_training_target(record, settings),
        }
        for record in records
    ]


def _adapter_training_target(record: dict, settings: dict) -> dict:
    """Build one normalized adapter training target.

    Args:
        record: Dataset record with weak target and optional MD labels.
        settings: Run settings controlling loss-weight bounds.

    Returns:
        Target dictionary for external Boltz adapter training commands.
    """

    weak_target = record.get("weak_target", {}) if isinstance(record.get("weak_target"), dict) else {}
    derived_labels = record.get("derived_labels", {}) if isinstance(record.get("derived_labels"), dict) else {}
    mesoscopic_region = str(record.get("mesoscopic_region") or weak_target.get("mesoscopic_region") or derived_labels.get("mesoscopic_region") or "")
    state_occupancy = _safe_float(record.get("state_occupancy"), _safe_float(weak_target.get("state_occupancy"), 0.0))
    delta_g_proxy = _safe_float(record.get("delta_g_proxy"), _safe_float(weak_target.get("delta_g_proxy"), 0.0))
    transition_proxy = _safe_float(record.get("transition_proxy"), _safe_float(weak_target.get("transition_proxy"), 0.0))
    precision_risk = bool(record.get("precision_risk_state") or weak_target.get("precision_risk_state"))
    low_support = bool(record.get("low_support_state") or weak_target.get("low_support_state"))
    prefer = bool(
        weak_target.get("prefer_for_generation")
        or mesoscopic_region == "stable_basin_core"
        or (state_occupancy >= 0.5 and delta_g_proxy <= 0.25 and not precision_risk)
    )
    avoid = bool(
        weak_target.get("avoid_for_generation")
        or weak_target.get("md_preflight_rejected")
        or mesoscopic_region == "high_risk_edge"
        or precision_risk
    )
    explore = bool(
        weak_target.get("explore_for_generation")
        or derived_labels.get("transition_path")
        or derived_labels.get("coverage_gap")
        or mesoscopic_region in {"transition_edge", "uncertain_hole", "coverage_gap_region"}
        or transition_proxy >= 0.45
    )
    confidence = _safe_float(weak_target.get("confidence"), 0.25)
    sample_weight = _safe_float(record.get("sample_weight"), _safe_float(weak_target.get("sample_weight"), confidence))
    sample_weight = max(0.0, min(float(settings.get("adapter_max_sample_weight", 2.0)), sample_weight))
    target_role = _target_role(prefer, avoid, explore, record.get("weak_label_source"))
    loss_weight = _loss_weight(sample_weight, confidence, target_role, settings)
    return {
        "schema_version": ADAPTER_TARGET_SCHEMA_VERSION,
        "target_role": target_role,
        "prefer_for_generation": prefer,
        "avoid_for_generation": avoid,
        "explore_for_generation": explore,
        "stability_score": _safe_float(weak_target.get("stability_score"), 0.0),
        "confidence": round(confidence, 4),
        "sample_weight": round(sample_weight, 4),
        "loss_weight": loss_weight,
        "label_source": record.get("weak_label_source"),
        "label_role": record.get("label_role") or weak_target.get("label_role") or target_role,
        "value_class": record.get("value_class") or weak_target.get("value_class"),
        "positive_negative_label": _positive_negative_label(target_role),
        "classification_target": {
            "positive": target_role in {"positive", "weak_positive"},
            "negative": target_role == "negative",
            "explore": target_role == "explore",
        },
        "regression_targets": {
            "stability_score": _safe_float(weak_target.get("stability_score"), 0.0),
            "confidence": round(confidence, 4),
        },
        "anti_forgetting": {
            "use_as_anchor": target_role == "weak_positive" and record.get("weak_label_source") == "boltz_proxy_and_diversity",
            "anchor_weight": round(float(settings.get("adapter_anchor_weight", 0.1)), 4),
        },
        "physical_flags": {
            "stable_basin": bool(weak_target.get("stable_basin") or derived_labels.get("stable_basin")),
            "near_fel_minimum": bool(weak_target.get("near_fel_minimum") or derived_labels.get("near_fel_minimum")),
            "transition_path": bool(weak_target.get("transition_path") or derived_labels.get("transition_path")),
            "high_uncertainty": bool(weak_target.get("high_uncertainty") or derived_labels.get("high_uncertainty")),
            "coverage_gap": bool(weak_target.get("coverage_gap") or derived_labels.get("coverage_gap")),
            "mesoscopic_region": mesoscopic_region,
            "mesoscopic_state_id": record.get("mesoscopic_state_id") or record.get("conformation_state_id") or weak_target.get("mesoscopic_state_id"),
            "state_occupancy": state_occupancy,
            "delta_g_proxy": delta_g_proxy,
            "transition_proxy": transition_proxy,
            "precision_risk_state": precision_risk,
            "low_support_state": low_support,
        },
    }


def _target_role(prefer: bool, avoid: bool, explore: bool, label_source: str | None) -> str:
    """Resolve one training target role from target booleans.

    Args:
        prefer: Whether the record should be preferred.
        avoid: Whether the record should be treated as negative.
        explore: Whether the record should encourage exploration.
        label_source: Source label family.

    Returns:
        One of `positive`, `negative`, `explore`, `weak_positive`, or `ignore`.
    """

    if avoid:
        return "negative"
    if explore and not prefer:
        return "explore"
    if prefer and label_source == "boltz_proxy_and_diversity":
        return "weak_positive"
    if prefer:
        return "positive"
    if explore:
        return "explore"
    return "ignore"


def _loss_weight(sample_weight: float, confidence: float, target_role: str, settings: dict) -> float:
    """Compute a bounded adapter loss weight.

    Args:
        sample_weight: Source physical sample weight.
        confidence: Label confidence.
        target_role: Normalized target role.
        settings: Run settings with optional bounds.

    Returns:
        Rounded loss weight.
    """

    minimum = float(settings.get("adapter_min_loss_weight", 0.05))
    maximum = float(settings.get("adapter_max_loss_weight", 2.0))
    role_multiplier = {
        "positive": 1.0,
        "negative": 1.0,
        "explore": 0.75,
        "weak_positive": 0.35,
        "ignore": 0.0,
    }.get(target_role, 0.0)
    if role_multiplier <= 0.0:
        return 0.0
    weight = max(minimum, sample_weight * max(0.1, confidence) * role_multiplier)
    return round(min(maximum, weight), 4)


def _positive_negative_label(target_role: str) -> int | None:
    """Return a binary label only when the target is positive or negative.

    Args:
        target_role: Normalized target role.

    Returns:
        `1` for positive targets, `0` for negative targets, otherwise None.
    """

    if target_role in {"positive", "weak_positive"}:
        return 1
    if target_role == "negative":
        return 0
    return None


def _adapter_training_contract(records: list[dict]) -> dict:
    """Build the dataset-side adapter training contract.

    Args:
        records: Dataset records with adapter targets.

    Returns:
        Serializable dataset contract.
    """

    return {
        "schema_version": ADAPTER_DATASET_CONTRACT_VERSION,
        "record_target_field": "adapter_training_target",
        "target_schema_version": ADAPTER_TARGET_SCHEMA_VERSION,
        "required_record_fields": [
            "candidate_id",
            "problem_id",
            "sequence",
            "cif_path",
            "adapter_training_target",
        ],
        "target_roles": sorted({record.get("adapter_training_target", {}).get("target_role", "ignore") for record in records}),
        "sample_weight_field": "adapter_training_target.sample_weight",
        "loss_weight_field": "adapter_training_target.loss_weight",
        "positive_negative_field": "adapter_training_target.positive_negative_label",
        "classification_target_field": "adapter_training_target.classification_target",
        "semantics": {
            "positive": "MD/FEL-supported or high-confidence stable candidates should be reinforced.",
            "negative": "Unstable, drifted, rejected, or high-risk candidates should be down-weighted or avoided.",
            "explore": "Transition, uncertainty, or coverage-gap candidates can guide diversity without being treated as stable positives.",
            "weak_positive": "Proxy-only Boltz candidates may act as low-weight anchors to reduce catastrophic forgetting.",
            "ignore": "Records without actionable signal have zero loss weight.",
        },
    }


def _trajectory_label_summary(records: list[dict], run_dir: Path, iteration: int) -> dict:
    """Summarize true trajectory-label provenance in the dataset manifest.

    Args:
        records: Dataset records after bounding.
        run_dir: Active run directory.
        iteration: Current iteration.

    Returns:
        Dataset-level provenance summary for trajectory-derived labels.
    """

    true_records = [record for record in records if record.get("weak_label_source") == "true_trajectory_analysis"]
    trajectory_records = [record for record in records if record.get("trajectory_label")]
    path = preferred_physical_label_path(run_dir, iteration)
    return {
        "schema_version": "dataset-trajectory-label-summary-v1",
        "preferred_physical_label_path": _relative_to_run(run_dir, path),
        "true_trajectory_record_count": len(true_records),
        "trajectory_labeled_record_count": len(trajectory_records),
        "true_trajectory_candidate_ids": sorted(str(record.get("candidate_id")) for record in true_records),
        "trajectory_label_sources": _count_by(records, "weak_label_source"),
        "provenance_note": (
            "Records with weak_label_source=true_trajectory_analysis are derived from "
            "trajectory_state_labels merged into preferred physical labels."
        ),
    }


def _relative_to_run(run_dir: Path, path: Path) -> str:
    """Render a path relative to the run directory when possible.

    Args:
        run_dir: Active run directory.
        path: Path to render.

    Returns:
        Run-relative path string when possible.
    """

    try:
        return str(path.relative_to(run_dir))
    except ValueError:
        return str(path)


def _adapter_target_summary(records: list[dict]) -> dict:
    """Summarize adapter target roles and weighted counts.

    Args:
        records: Dataset records with adapter targets.

    Returns:
        Summary by target role.
    """

    counts: dict[str, int] = {}
    weighted_counts: dict[str, float] = {}
    for record in records:
        target = record.get("adapter_training_target", {})
        role = str(target.get("target_role", "ignore"))
        counts[role] = counts.get(role, 0) + 1
        weighted_counts[role] = round(weighted_counts.get(role, 0.0) + float(target.get("loss_weight", 0.0) or 0.0), 4)
    return {
        "target_role_counts": counts,
        "target_role_weighted_counts": weighted_counts,
        "positive_count": counts.get("positive", 0) + counts.get("weak_positive", 0),
        "negative_count": counts.get("negative", 0),
        "explore_count": counts.get("explore", 0),
        "actionable_count": sum(count for role, count in counts.items() if role != "ignore"),
    }


def _sample_weight_summary(records: list[dict]) -> dict:
    """Summarize adapter sample weights and loss weights.

    Args:
        records: Dataset records with adapter targets.

    Returns:
        Summary statistics for sample and loss weights.
    """

    sample_weights = [float(record.get("adapter_training_target", {}).get("sample_weight", 0.0) or 0.0) for record in records]
    loss_weights = [float(record.get("adapter_training_target", {}).get("loss_weight", 0.0) or 0.0) for record in records]
    return {
        "sample_weight_min": round(min(sample_weights), 4) if sample_weights else None,
        "sample_weight_max": round(max(sample_weights), 4) if sample_weights else None,
        "sample_weight_mean": round(sum(sample_weights) / len(sample_weights), 4) if sample_weights else None,
        "loss_weight_min": round(min(loss_weights), 4) if loss_weights else None,
        "loss_weight_max": round(max(loss_weights), 4) if loss_weights else None,
        "loss_weight_mean": round(sum(loss_weights) / len(loss_weights), 4) if loss_weights else None,
        "zero_loss_weight_count": sum(1 for weight in loss_weights if weight <= 0.0),
    }


def _label_role_summary(records: list[dict]) -> dict:
    """Summarize source label roles and adapter target roles.

    Args:
        records: Dataset records with label roles.

    Returns:
        Label role summary.
    """

    return {
        "source_label_role_counts": _count_by(records, "label_role"),
        "adapter_target_role_counts": _adapter_target_summary(records).get("target_role_counts", {}),
        "value_class_counts": _count_by(records, "value_class"),
        "label_source_counts": _count_by(records, "weak_label_source"),
    }


def _safe_float(value: object, default: float) -> float:
    """Convert a value to float with a fallback.

    Args:
        value: Candidate numeric value.
        default: Fallback value.

    Returns:
        Float value.
    """

    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _first_non_null(*values):
    """Return the first non-None value.

    Args:
        values: Candidate values.

    Returns:
        First non-None value or None.
    """

    for value in values:
        if value is not None:
            return value
    return None


def _bounded_records(records: list[dict], settings: dict) -> list[dict]:
    """Limit dataset size deterministically for workstation safety."""

    limit = int(settings.get("training_max_items", 64))
    return records[: max(1, limit)]


def _split_records(records: list[dict], settings: dict) -> tuple[list[dict], list[dict]]:
    """Split records into train and validation manifests."""

    seed = int(settings.get("seed", 1000))
    validation_fraction = max(0.0, min(0.5, float(settings.get("validation_fraction", 0.2))))
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, []
    validation_count = max(1, int(round(len(shuffled) * validation_fraction)))
    validation = shuffled[:validation_count]
    train = shuffled[validation_count:] or shuffled[:1]
    return train, validation


def _count_by(records: list[dict], key: str) -> dict:
    """Count records by one key.

    Args:
        records: Dataset records.
        key: Key to count.

    Returns:
        Count dictionary.
    """

    counts: dict[str, int] = {}
    for record in records:
        value = str(record.get(key))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _derived_label_counts(records: list[dict]) -> dict:
    """Count true derived labels in historical MD records.

    Args:
        records: Dataset records with `derived_labels`.

    Returns:
        Count dictionary by derived label name.
    """

    counts: dict[str, int] = {}
    for record in records:
        for key, value in (record.get("derived_labels") or {}).items():
            if key == "label_schema":
                continue
            if value is True:
                counts[key] = counts.get(key, 0) + 1
    return counts


# End of file: builds weak-label and MD-label datasets for Boltz adaptation.
