from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess

from project_tool.runtime.core.progress import ProgressReporter, run_with_progress
from project_tool.runtime.core.run_context import RunContext
from project_tool.evaluation.trajectory_label_merge import (
    effective_label_source,
    load_preferred_physical_labels,
    merged_trajectory_fields,
)
from project_tool.training.local_training_contracts import inspect_local_training_metrics, validate_local_v_phi_model
from project_tool.training.rerank_policy import build_fallback_policy_from_labels
from project_tool.training.v_phi_local_trainer import train_local_v_phi_model


V_PHI_SCHEMA_VERSION = "v-phi-artifacts-v1"
V_PHI_LOCAL_METRICS_SCHEMA_VERSION = "v-phi-local-training-metrics-v1"


def build_v_phi_artifacts(run_dir: Path, iteration: int, settings: dict) -> dict:
    """Build V_phi training-data and status artifacts from MD/physical labels.

    Args:
        run_dir: Active run directory.
        iteration: Current iteration.
        settings: Run settings controlling V_phi enablement.

    Returns:
        Serializable V_phi manifest with status and generated artifact paths.
    """

    enabled = bool(settings.get("enable_v_phi", False))
    if bool(settings.get("md_traj_review_mode")):
        labels = _load_labels(run_dir / "artifacts" / "training" / f"iter_{iteration:03d}" / "historical_md_training_labels.jsonl")
    else:
        labels = load_preferred_physical_labels(run_dir, iteration)
    conformation = _read_json(run_dir / "artifacts" / "conformation" / f"iter_{iteration:03d}" / "conformation_evidence.json", {})
    output_dir = run_dir / "artifacts" / "v_phi" / f"iter_{iteration:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = _build_training_examples(labels, conformation)
    data_path = output_dir / "v_phi_training_data.jsonl"
    data_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples), encoding="utf-8")
    policy = build_fallback_policy_from_labels(
        iteration=iteration,
        labels=labels,
        source_manifest_path=_policy_source_manifest_path(iteration, settings),
        review_mode=bool(settings.get("md_traj_review_mode")),
        min_actionable_weight=float(settings.get("rerank_policy_min_sample_weight", 0.1)),
    )
    policy_path = output_dir / "rerank_policy.json"
    policy_path.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8")
    train_command = settings.get("v_phi_train_command")
    previous_model_path = _configured_model_path(settings)
    default_model_path = output_dir / "v_phi_model.json"
    output_model_resolution = _resolve_output_model_path(
        settings=settings,
        run_dir=run_dir,
        iteration=iteration,
        default_model_path=default_model_path,
    )
    model_path = output_model_resolution["path"]
    command_manifest = _run_training_command(run_dir, output_dir, data_path, model_path, train_command, enabled, examples)
    model_exists = bool(model_path and model_path.exists() and model_path.stat().st_size > 0)
    model_usable = bool(command_manifest.get("model_usable"))
    model_sha256 = command_manifest.get("model_sha256") if model_usable else None
    status = _status(enabled, examples, model_path, command_manifest)
    hook_status = _generation_hook_status(settings, model_path, model_usable, model_sha256)
    manifest = {
        "schema_version": V_PHI_SCHEMA_VERSION,
        "iteration": iteration,
        "enabled": enabled,
        "status": status,
        "training_example_count": len(examples),
        "training_data_path": str(data_path.relative_to(run_dir)),
        "model_path": str(model_path) if model_path else None,
        "previous_model_path": str(previous_model_path) if previous_model_path else None,
        "previous_model_validation": validate_local_v_phi_model(previous_model_path) if previous_model_path else validate_local_v_phi_model(None),
        "output_model_resolution": _serializable_output_model_resolution(output_model_resolution, run_dir),
        "model_exists": model_exists,
        "model_usable": model_usable,
        "model_sha256": model_sha256,
        "feature_names": _feature_names(),
        "label_source": {
            "physical_label_count": len(labels),
            "label_source_counts": _count_by(labels, "label_source"),
            "true_trajectory_label_count": sum(1 for label in labels if effective_label_source(label) == "true_trajectory_analysis"),
            "conformation_candidate_count": len(conformation.get("candidates", [])),
            "conformation_evidence_path": conformation.get("evidence_path"),
        },
        "training_command": command_manifest,
        "training_metrics_path": command_manifest.get("metrics_path"),
        "model_validation": command_manifest.get("model_validation"),
        "metrics_validation": command_manifest.get("metrics_validation"),
        "generation_hook": {
            "boltz_use_potentials": bool(settings.get("boltz_use_potentials", False)),
            "v_phi_model_path": str(model_path) if model_path else None,
            "v_phi_model_sha256": model_sha256,
            "status": hook_status,
            "supported_backend_execution": _v_phi_direct_backend_supported(settings, hook_status),
            "boltz_potential_args": settings.get("boltz_potential_args"),
            "backend_contract": _v_phi_generation_contract(settings, hook_status),
        },
        "rerank_policy": {
            "policy_path": str(policy_path.relative_to(run_dir)),
            "policy_status": policy.get("status"),
            "policy_rule_count": len(policy.get("rules", [])),
            "policy_validation": policy.get("validation", {}),
            "unavailable_reason": policy.get("unavailable_reason"),
        },
        "notes": _notes(enabled, examples, model_path, command_manifest, hook_status, output_model_resolution),
    }
    manifest_path = output_dir / "v_phi_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = output_dir / "v_phi_report.md"
    report_path.write_text(render_v_phi_report(manifest), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path.relative_to(run_dir))
    manifest["report_path"] = str(report_path.relative_to(run_dir))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def render_v_phi_report(manifest: dict) -> str:
    """Render a V_phi status report.

    Args:
        manifest: V_phi manifest payload.

    Returns:
        Markdown report.
    """

    lines = [
        f"# V_phi Workflow Policy Report Iteration {manifest.get('iteration')}",
        "",
        f"- Enabled: `{manifest.get('enabled')}`",
        f"- Status: `{manifest.get('status')}`",
        f"- Training examples: {manifest.get('training_example_count')}",
        f"- Training data: `{manifest.get('training_data_path')}`",
        f"- Model path: `{manifest.get('model_path')}`",
        f"- Model exists: `{manifest.get('model_exists')}`",
        f"- Model usable: `{manifest.get('model_usable')}`",
        f"- Model sha256: `{manifest.get('model_sha256')}`",
        f"- Training metrics: `{manifest.get('training_metrics_path')}`",
        f"- Model validation: `{(manifest.get('model_validation') or {}).get('valid')}`",
        f"- Metrics validation: `{(manifest.get('metrics_validation') or {}).get('valid')}`",
        f"- Boltz potentials requested: `{manifest.get('generation_hook', {}).get('boltz_use_potentials')}`",
        f"- Generation hook status: `{manifest.get('generation_hook', {}).get('status')}`",
        f"- Custom V_phi consumed by Boltz: `{(manifest.get('generation_hook', {}).get('backend_contract') or {}).get('custom_v_phi_model_file_consumed_by_boltz')}`",
        f"- Rerank policy status: `{manifest.get('rerank_policy', {}).get('policy_status')}`",
        f"- Rerank policy rules: `{manifest.get('rerank_policy', {}).get('policy_rule_count')}`",
        f"- Rerank policy path: `{manifest.get('rerank_policy', {}).get('policy_path')}`",
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {item}" for item in manifest.get("notes", []))
    lines.append("")
    return "\n".join(lines)


def latest_trained_v_phi(run_dir: Path) -> dict | None:
    """Return the latest trained V_phi manifest when present.

    Args:
        run_dir: Active run directory.

    Returns:
        Latest manifest dictionary or None.
    """

    manifests = sorted((run_dir / "artifacts" / "v_phi").glob("iter_*/v_phi_manifest.json"))
    for path in reversed(manifests):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") == "trained_and_available":
            return payload
    return None


def _load_labels(path: Path) -> list[dict]:
    """Load physical labels from JSONL.

    Args:
        path: Physical label JSONL path.

    Returns:
        List of label dictionaries.
    """

    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _build_training_examples(labels: list[dict], conformation: dict) -> list[dict]:
    """Build V_phi examples from MD labels and conformation evidence.

    Args:
        labels: Physical label records.
        conformation: Conformation evidence payload.

    Returns:
        Training examples keyed by candidate and MD job.
    """

    conformation_by_candidate = conformation.get("by_candidate", {})
    if not labels and conformation_by_candidate:
        return [_conformation_to_example(item) for item in conformation_by_candidate.values()]
    return [_label_to_example(label, conformation_by_candidate.get(str(label.get("candidate_id")), {})) for label in labels]


def _label_to_example(label: dict, conformation_item: dict | None = None) -> dict:
    """Convert one physical label into a V_phi training example.

    Args:
        label: Physical label dictionary.
        conformation_item: Optional conformation evidence for the candidate.

    Returns:
        Compact training-example payload.
    """

    conformation_item = conformation_item or {}
    if label.get("schema_version") == "historical-md-training-label-v1":
        return _historical_label_to_example(label, conformation_item)
    trajectory_fields = merged_trajectory_fields(label)
    if trajectory_fields:
        return _trajectory_merged_label_to_example(label, conformation_item, trajectory_fields)
    labels = label.get("labels", {})
    quality = label.get("quality", {})
    stable = bool(labels.get("stable_after_relaxation"))
    confidence = float(quality.get("confidence", 0.0) or 0.0)
    mesoscopic_state_id = label.get("mesoscopic_state_id") or conformation_item.get("state_id")
    mesoscopic_region = label.get("mesoscopic_region") or conformation_item.get("manifold_region")
    state_occupancy_value = label.get("state_occupancy") if label.get("state_occupancy") is not None else conformation_item.get("state_occupancy")
    delta_g_value = label.get("delta_g_proxy") if label.get("delta_g_proxy") is not None else conformation_item.get("delta_g_proxy")
    transition_value = label.get("transition_proxy") if label.get("transition_proxy") is not None else conformation_item.get("transition_proxy")
    state_occupancy = float(state_occupancy_value or 0.0)
    delta_g_proxy = float(delta_g_value or 0.0)
    transition_proxy = float(transition_value or 0.0)
    precision_risk = bool(label.get("precision_risk_state") or conformation_item.get("precision_risk_state", False))
    low_support = bool(label.get("low_support_state") or conformation_item.get("low_support_state", False))
    projection = label.get("manifold_projection") or conformation_item.get("manifold_projection", {})
    target_bias = -confidence if stable else confidence
    if precision_risk:
        target_bias = abs(target_bias) + 0.25
    if mesoscopic_region == "stable_basin_core":
        target_bias = min(target_bias, -0.25)
    if mesoscopic_region in {"transition_edge", "uncertain_hole"}:
        target_bias = max(target_bias, 0.05)
    return {
        "candidate_id": label.get("candidate_id"),
        "md_job_id": label.get("md_job_id"),
        "iteration": label.get("iteration"),
        "structure_path": conformation_item.get("structure_path") or label.get("structure_path"),
        "target_bias": round(target_bias, 4),
        "stable_after_relaxation": stable,
        "confidence": round(confidence, 4),
        "potential_energy_status": labels.get("potential_energy_status"),
        "potential_energy_trend": labels.get("potential_energy_trend"),
        "trajectory_rmsd_final_nm": labels.get("trajectory_rmsd_final_nm"),
        "trajectory_rg_final_nm": labels.get("trajectory_rg_final_nm"),
        "state_id": conformation_item.get("state_id"),
        "delta_g_proxy": conformation_item.get("delta_g_proxy"),
        "state_occupancy": conformation_item.get("state_occupancy"),
        "precision_risk_state": precision_risk,
        "low_support_state": low_support,
        "mesoscopic_state_id": mesoscopic_state_id,
        "mesoscopic_region": mesoscopic_region,
        "transition_proxy": transition_proxy,
        "manifold_projection_pc1": float(projection.get("pc1", 0.0) or 0.0),
        "manifold_projection_pc2": float(projection.get("pc2", 0.0) or 0.0),
        "feature_profile": label.get("feature_profile", {}),
        "feature_vector": label.get("feature_vector", []),
    }


def _trajectory_merged_label_to_example(label: dict, conformation_item: dict, trajectory_fields: dict) -> dict:
    """Convert a trajectory-merged physical label into a V_phi example.

    Args:
        label: Merged physical-label record.
        conformation_item: Optional conformation evidence for the candidate.
        trajectory_fields: Normalized trajectory-derived fields.

    Returns:
        Compact training-example payload.
    """

    raw_labels = label.get("labels", {}) if isinstance(label.get("labels"), dict) else {}
    quality = label.get("quality", {}) if isinstance(label.get("quality"), dict) else {}
    derived_labels = trajectory_fields.get("derived_labels", {})
    training_targets = trajectory_fields.get("training_targets", {})
    trajectory_label = trajectory_fields.get("trajectory_label", {})
    confidence = max(
        _safe_float(quality.get("confidence"), 0.0),
        _safe_float(trajectory_label.get("confidence"), 0.0),
    )
    stable = bool(raw_labels.get("stable_after_relaxation") or derived_labels.get("stable_basin") or derived_labels.get("near_fel_minimum"))
    mesoscopic_state_id = trajectory_fields.get("mesoscopic_state_id") or conformation_item.get("state_id")
    mesoscopic_region = trajectory_fields.get("mesoscopic_region") or conformation_item.get("manifold_region")
    state_occupancy = _first_non_null(trajectory_fields.get("state_occupancy"), conformation_item.get("state_occupancy"), 0.0)
    delta_g_proxy = _first_non_null(trajectory_fields.get("delta_g_proxy"), conformation_item.get("delta_g_proxy"), 0.0)
    transition_proxy = _first_non_null(trajectory_fields.get("transition_proxy"), conformation_item.get("transition_proxy"), 0.0)
    precision_risk = bool(_first_non_null(trajectory_fields.get("precision_risk_state"), conformation_item.get("precision_risk_state", False)))
    low_support = bool(_first_non_null(trajectory_fields.get("low_support_state"), conformation_item.get("low_support_state", False)))
    projection = trajectory_fields.get("manifold_projection") or conformation_item.get("manifold_projection", {})
    if training_targets.get("avoid_for_generation") or derived_labels.get("unstable_or_drifted") or precision_risk:
        target_bias = 0.65
    elif derived_labels.get("near_fel_minimum"):
        target_bias = -0.55
    elif derived_labels.get("stable_basin") or training_targets.get("prefer_for_generation"):
        target_bias = -0.35
    elif derived_labels.get("transition_path") or training_targets.get("explore_for_generation"):
        target_bias = -0.05
    else:
        target_bias = -confidence if stable else confidence
    if derived_labels.get("high_uncertainty") or low_support or mesoscopic_region in {"transition_edge", "uncertain_hole"}:
        target_bias = max(target_bias, 0.15)
    return {
        "candidate_id": label.get("candidate_id"),
        "md_job_id": label.get("md_job_id"),
        "iteration": label.get("iteration"),
        "structure_path": conformation_item.get("structure_path") or label.get("structure_path"),
        "target_bias": round(target_bias, 4),
        "stable_after_relaxation": stable,
        "confidence": round(confidence, 4),
        "potential_energy_status": raw_labels.get("potential_energy_status"),
        "potential_energy_trend": raw_labels.get("potential_energy_trend"),
        "trajectory_rmsd_final_nm": raw_labels.get("trajectory_rmsd_final_nm"),
        "trajectory_rg_final_nm": raw_labels.get("trajectory_rg_final_nm"),
        "state_id": conformation_item.get("state_id"),
        "delta_g_proxy": delta_g_proxy,
        "state_occupancy": state_occupancy,
        "precision_risk_state": precision_risk,
        "low_support_state": low_support,
        "mesoscopic_state_id": mesoscopic_state_id,
        "mesoscopic_region": mesoscopic_region,
        "transition_proxy": transition_proxy,
        "manifold_projection_pc1": float(projection.get("pc1", 0.0) or 0.0),
        "manifold_projection_pc2": float(projection.get("pc2", 0.0) or 0.0),
        "feature_profile": trajectory_fields.get("feature_profile", {}),
        "feature_vector": trajectory_fields.get("feature_vector", []),
        "label_source": effective_label_source(label),
        "sample_weight": trajectory_fields.get("sample_weight"),
        "label_role": trajectory_fields.get("label_role"),
        "value_class": trajectory_fields.get("value_class"),
        "derived_labels": derived_labels,
        "training_targets": training_targets,
        "trajectory_label": trajectory_label,
    }


def _historical_label_to_example(label: dict, conformation_item: dict) -> dict:
    """Convert one historical MD label into a V_phi training example.

    Args:
        label: Historical MD training label from trajectory review mode.
        conformation_item: Optional conformation evidence for the candidate.

    Returns:
        Compact training-example payload.
    """

    stable = bool(label.get("stable_after_relaxation"))
    confidence = float(label.get("confidence") or 0.0)
    value_class = str(label.get("value_class") or "medium_value")
    derived_labels = label.get("derived_labels") or {}
    training_targets = label.get("training_targets") or {}
    mesoscopic_state_id = label.get("mesoscopic_state_id") or conformation_item.get("state_id")
    mesoscopic_region = label.get("mesoscopic_region") or conformation_item.get("manifold_region")
    state_occupancy_value = label.get("state_occupancy") if label.get("state_occupancy") is not None else conformation_item.get("state_occupancy")
    delta_g_value = label.get("delta_g_proxy") if label.get("delta_g_proxy") is not None else conformation_item.get("delta_g_proxy")
    transition_value = label.get("transition_proxy") if label.get("transition_proxy") is not None else conformation_item.get("transition_proxy")
    state_occupancy = float(state_occupancy_value or 0.0)
    delta_g_proxy = float(delta_g_value or 0.0)
    transition_proxy = float(transition_value or 0.0)
    precision_risk = bool(label.get("precision_risk_state") or conformation_item.get("precision_risk_state", False))
    low_support = bool(label.get("low_support_state") or conformation_item.get("low_support_state", False))
    projection = label.get("manifold_projection") or conformation_item.get("manifold_projection", {})
    if derived_labels.get("near_fel_minimum"):
        target_bias = -0.55
    elif derived_labels.get("stable_basin") or (stable and value_class in {"high_value", "medium_value"}):
        target_bias = -0.35
    elif derived_labels.get("transition_path") or training_targets.get("explore_for_generation"):
        target_bias = -0.05
    else:
        target_bias = 0.45
    if value_class == "low_value" or derived_labels.get("unstable_or_drifted") or precision_risk or mesoscopic_region == "high_risk_edge":
        target_bias = 0.65
    if derived_labels.get("high_uncertainty") or low_support or mesoscopic_region in {"transition_edge", "uncertain_hole"}:
        target_bias = max(target_bias, 0.15)
    if mesoscopic_region == "stable_basin_core":
        target_bias = min(target_bias, -0.4)
    return {
        "candidate_id": label.get("candidate_id"),
        "md_job_id": label.get("md_job_id"),
        "iteration": label.get("source_iteration"),
        "structure_path": conformation_item.get("structure_path") or label.get("structure_path"),
        "target_bias": round(target_bias, 4),
        "stable_after_relaxation": stable,
        "confidence": round(confidence, 4),
        "potential_energy_status": label.get("potential_energy_status"),
        "potential_energy_trend": label.get("physical_feature_summary", {}).get("potential_energy_trend"),
        "potential_energy_delta": label.get("potential_energy_delta"),
        "trajectory_rmsd_final_nm": label.get("trajectory_rmsd_final_nm"),
        "trajectory_rg_final_nm": label.get("trajectory_rg_final_nm"),
        "trajectory_rmsd_drift_nm": label.get("trajectory_rmsd_drift_nm"),
        "trajectory_rg_drift_nm": label.get("trajectory_rg_drift_nm"),
        "state_id": conformation_item.get("state_id"),
        "delta_g_proxy": delta_g_proxy,
        "state_occupancy": state_occupancy,
        "precision_risk_state": precision_risk,
        "low_support_state": low_support,
        "mesoscopic_state_id": mesoscopic_state_id,
        "mesoscopic_region": mesoscopic_region,
        "transition_proxy": transition_proxy,
        "manifold_projection_pc1": float(projection.get("pc1", 0.0) or 0.0),
        "manifold_projection_pc2": float(projection.get("pc2", 0.0) or 0.0),
        "feature_profile": label.get("feature_profile", {}),
        "feature_vector": label.get("feature_vector", []),
        "label_source": "historical_md_review",
        "value_class": value_class,
        "sample_weight": label.get("sample_weight"),
        "label_role": label.get("label_role"),
        "derived_labels": derived_labels,
        "fes_proxy": label.get("fes_proxy", {}),
        "replicate_context": label.get("replicate_context", {}),
    }


def _conformation_to_example(conformation_item: dict) -> dict:
    """Convert conformation evidence into a weak V_phi example.

    Args:
        conformation_item: Candidate conformation evidence.

    Returns:
        Weak training example.
    """

    precision_risk = bool(conformation_item.get("precision_risk_state", False))
    low_support = bool(conformation_item.get("low_support_state", False))
    delta_g = float(conformation_item.get("delta_g_proxy") or 0.0)
    target_bias = min(1.0, 0.2 + 0.1 * delta_g)
    if precision_risk:
        target_bias += 0.25
    if conformation_item.get("selection_role") == "state_representative" and not precision_risk:
        target_bias = -0.15
    return {
        "candidate_id": conformation_item.get("candidate_id"),
        "md_job_id": None,
        "iteration": conformation_item.get("iteration"),
        "structure_path": conformation_item.get("structure_path"),
        "target_bias": round(target_bias, 4),
        "stable_after_relaxation": False,
        "confidence": 0.15,
        "potential_energy_status": None,
        "potential_energy_trend": None,
        "trajectory_rmsd_final_nm": None,
        "trajectory_rg_final_nm": None,
        "state_id": conformation_item.get("state_id"),
        "delta_g_proxy": conformation_item.get("delta_g_proxy"),
        "state_occupancy": conformation_item.get("state_occupancy"),
        "precision_risk_state": precision_risk,
        "low_support_state": low_support,
        "mesoscopic_state_id": conformation_item.get("state_id"),
        "mesoscopic_region": conformation_item.get("manifold_region"),
        "transition_proxy": conformation_item.get("transition_proxy"),
        "manifold_projection_pc1": float(conformation_item.get("manifold_projection", {}).get("pc1", 0.0) or 0.0),
        "manifold_projection_pc2": float(conformation_item.get("manifold_projection", {}).get("pc2", 0.0) or 0.0),
        "feature_profile": conformation_item.get("feature_profile", {}),
        "feature_vector": conformation_item.get("feature_vector", []),
    }


def _configured_model_path(settings: dict) -> Path | None:
    """Resolve the prior configured V_phi model path.

    Args:
        settings: Run settings.

    Returns:
        Path or None. This path is treated as previous-model provenance, not
        as the current iteration's training output.
    """

    value = settings.get("v_phi_model_path")
    return Path(value).expanduser().resolve() if value else None


def _resolve_output_model_path(settings: dict, run_dir: Path, iteration: int, default_model_path: Path) -> dict:
    """Resolve the current iteration's V_phi output model path.

    Args:
        settings: Run settings.
        run_dir: Active run directory.
        iteration: Current iteration number.
        default_model_path: Iteration-owned default output model path.

    Returns:
        Resolution dictionary containing the selected path and ownership data.
    """

    value = settings.get("v_phi_output_model_path")
    if not value:
        return {
            "path": default_model_path,
            "path_source": "iteration_default",
            "requested_path": None,
            "ignored_requested_path": None,
            "ignored_reason": None,
            "iteration_owner": iteration,
        }
    requested_path = Path(str(value)).expanduser().resolve()
    requested_owner = _v_phi_iteration_owner(requested_path)
    if requested_owner is not None and requested_owner != iteration:
        return {
            "path": default_model_path,
            "path_source": "iteration_default_after_stale_output_override",
            "requested_path": requested_path,
            "ignored_requested_path": requested_path,
            "ignored_reason": (
                f"configured v_phi_output_model_path belongs to iter_{requested_owner:03d}, "
                f"not current iter_{iteration:03d}"
            ),
            "iteration_owner": iteration,
        }
    return {
        "path": requested_path,
        "path_source": "explicit_v_phi_output_model_path",
        "requested_path": requested_path,
        "ignored_requested_path": None,
        "ignored_reason": None,
        "iteration_owner": requested_owner,
    }


def _v_phi_iteration_owner(path: Path) -> int | None:
    """Extract the V_phi iteration owner encoded in an artifact path.

    Args:
        path: Candidate V_phi model or metrics path.

    Returns:
        Iteration number when the path contains `artifacts/v_phi/iter_NNN`,
        otherwise None for custom non-iteration paths.
    """

    parts = path.parts
    for index, part in enumerate(parts[:-1]):
        if part != "v_phi":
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


def _serializable_output_model_resolution(resolution: dict, run_dir: Path) -> dict:
    """Convert output-model path resolution data into manifest-safe strings.

    Args:
        resolution: Output path resolution dictionary.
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


def _status(enabled: bool, examples: list[dict], model_path: Path | None, command_manifest: dict) -> str:
    """Compute V_phi status label.

    Args:
        enabled: Whether V_phi is enabled.
        examples: Training examples.
        model_path: Optional model path.
        command_manifest: Training command status.

    Returns:
        Status string.
    """

    if not enabled:
        return "not_enabled"
    command_status = command_manifest.get("status")
    if command_status == "failed":
        return "training_blocked"
    if command_status == "skipped_no_examples":
        return "enabled_untrained_no_labels"
    if command_status == "succeeded" and command_manifest.get("model_usable"):
        return "trained_and_available"
    if examples:
        return "enabled_untrained_training_data_ready"
    return "enabled_untrained_no_labels"


def _notes(
    enabled: bool,
    examples: list[dict],
    model_path: Path | None,
    command_manifest: dict,
    hook_status: str,
    output_model_resolution: dict,
) -> list[str]:
    """Build explanatory V_phi notes.

    Args:
        enabled: Whether V_phi is enabled.
        examples: Training examples.
        model_path: Optional model path.
        command_manifest: Training command status.
        hook_status: Boltz generation hook status.
        output_model_resolution: Current output path ownership decision.

    Returns:
        List of notes.
    """

    notes = []
    if output_model_resolution.get("ignored_requested_path"):
        notes.append(
            "Ignored stale configured v_phi_output_model_path because it belongs to a different iteration; "
            "using the current iteration-owned output path instead."
        )
    if not enabled:
        notes.append("V_phi is not enabled; the workflow records schema-compatible data only when labels exist.")
        return notes
    if command_manifest.get("status") == "failed":
        blockers = ", ".join(command_manifest.get("blockers") or ["unknown blocker"])
        notes.append(f"V_phi training failed or produced unusable artifacts: {blockers}.")
        return notes
    if command_manifest.get("status") == "succeeded" and command_manifest.get("model_usable"):
        notes.append(f"A validated V_phi model artifact is available; generation hook status is {hook_status}.")
        return notes
    if examples:
        notes.append("MD/physical labels were converted into V_phi training examples, but no trained model artifact is configured yet.")
        return notes
    notes.append("V_phi is enabled, but no MD/physical labels exist for this iteration yet.")
    return notes


def _run_training_command(run_dir: Path, output_dir: Path, data_path: Path, model_path: Path, command: str | None, enabled: bool, examples: list[dict]) -> dict:
    """Run the V_phi training backend.

    Args:
        run_dir: Active run directory.
        output_dir: V_phi artifact directory.
        data_path: Training data JSONL.
        model_path: Contracted output model path.
        command: User-provided command prefix, or None for the repo-local trainer.
        enabled: Whether V_phi is enabled.
        examples: Training examples.

    Returns:
        Command manifest with status, logs, metrics, and validation where available.
    """

    metrics_path = model_path.with_name("v_phi_training_metrics.json")
    manifest = {
        "enabled": enabled,
        "command": command,
        "backend": "external_command" if command else "repo_local_v_phi_model",
        "status": "not_run",
        "output_model_path": str(model_path),
        "metrics_path": str(metrics_path.relative_to(run_dir)) if _is_relative_to(metrics_path, run_dir) else str(metrics_path),
        "contract": {
            "env": ["V_PHI_TRAINING_DATA", "V_PHI_OUTPUT_MODEL", "RUN_DIR"],
            "argv_appended": ["--training-data", "<training_data>", "--output-model", "<output_model>", "--output-metrics", "<metrics_json>"],
            "model_requirement": "The output model must exist, be non-empty, pass local schema validation, and match recorded sha256 after return code 0.",
            "metrics_requirement": "The metrics JSON must exist, parse as an object, use the expected local schema, and report status=succeeded.",
            "repo_local_fallback": "If no command is configured, train_local_v_phi_model() runs inside the workflow process.",
        },
        "stdout_log": str((output_dir / "v_phi_train_stdout.log").relative_to(run_dir)),
        "stderr_log": str((output_dir / "v_phi_train_stderr.log").relative_to(run_dir)),
        "blockers": [],
        "model_usable": False,
        "model_sha256": None,
        "model_validation": validate_local_v_phi_model(None),
        "metrics_validation": inspect_local_training_metrics(metrics_path, expected_schema_version=V_PHI_LOCAL_METRICS_SCHEMA_VERSION, required=False),
    }
    if not enabled:
        manifest["status"] = "skipped_disabled"
        return manifest
    if not examples:
        manifest["status"] = "skipped_no_examples"
        return manifest
    if not command:
        result = train_local_v_phi_model(
            training_data=data_path,
            output_model=model_path,
            output_metrics=metrics_path,
        )
        manifest["returncode"] = int(result.get("exit_code", 4))
        manifest["resolved_command"] = "repo_local_v_phi_model"
        manifest["local_training_result"] = {
            "status": result.get("status"),
            "model_path": result.get("model_path"),
            "model_sha256": result.get("model_sha256"),
            "metrics_path": result.get("metrics_path"),
            "train_count": result.get("train_count"),
            "validation_count": result.get("validation_count"),
        }
        manifest["model_validation"] = validate_local_v_phi_model(model_path, expected_sha256=result.get("model_sha256"))
        manifest["metrics_validation"] = inspect_local_training_metrics(
            metrics_path,
            expected_schema_version=V_PHI_LOCAL_METRICS_SCHEMA_VERSION,
            expected_status="succeeded",
            required=result.get("status") == "succeeded",
        )
        if result.get("status") == "succeeded" and manifest["model_validation"].get("valid") and manifest["metrics_validation"].get("valid"):
            manifest["status"] = "succeeded"
            manifest["model_usable"] = True
            manifest["model_sha256"] = manifest["model_validation"].get("sha256")
        else:
            manifest["status"] = "failed"
            manifest["blockers"].extend(result.get("blockers") or ["repo-local V_phi training failed"])
            if not manifest["model_validation"].get("valid"):
                manifest["blockers"].append(manifest["model_validation"].get("blocker") or "V_phi model validation failed")
            if result.get("status") == "succeeded" and not manifest["metrics_validation"].get("valid"):
                manifest["blockers"].append(manifest["metrics_validation"].get("blocker") or "V_phi training metrics validation failed")
        _cleanup_memory()
        return manifest
    command_cwd = _repo_root_from_run_dir(run_dir)
    env = os.environ.copy()
    env["RUN_DIR"] = str(run_dir)
    env["V_PHI_TRAINING_DATA"] = str(data_path)
    env["V_PHI_OUTPUT_MODEL"] = str(model_path)
    env["PYTHONUNBUFFERED"] = "1"
    resolved_command = f"{command} --training-data {data_path} --output-model {model_path} --output-metrics {metrics_path}"
    manifest["resolved_command"] = resolved_command
    manifest["command_cwd"] = str(command_cwd)
    try:
        reporter = ProgressReporter(_ctx_from_run_dir(run_dir), "VPhiPotentialAgent", int(output_dir.name.split("_")[-1]))
        returncode = run_with_progress(
            ["bash", "-lc", resolved_command],
            cwd=command_cwd,
            env=env,
            reporter=reporter,
            stage_step="v_phi_training",
            timeout=int(os.environ.get("V_PHI_TRAIN_TIMEOUT_SECONDS", "7200")),
            log_path=output_dir / "v_phi_train_stdout.log",
        )
        (output_dir / "v_phi_train_stderr.log").touch()
        manifest["returncode"] = returncode
        if returncode != 0:
            manifest["status"] = "failed"
            manifest["blockers"].append(f"training command exited with {returncode}")
        else:
            manifest["model_validation"] = validate_local_v_phi_model(model_path)
            manifest["metrics_validation"] = inspect_local_training_metrics(
                metrics_path,
                expected_schema_version=V_PHI_LOCAL_METRICS_SCHEMA_VERSION,
                expected_status="succeeded",
                required=True,
            )
            if manifest["model_validation"].get("valid") and manifest["metrics_validation"].get("valid"):
                manifest["status"] = "succeeded"
                manifest["model_usable"] = True
                manifest["model_sha256"] = manifest["model_validation"].get("sha256")
            else:
                manifest["status"] = "failed"
                if not manifest["model_validation"].get("valid"):
                    manifest["blockers"].append(manifest["model_validation"].get("blocker") or "V_phi model validation failed")
                if not manifest["metrics_validation"].get("valid"):
                    manifest["blockers"].append(manifest["metrics_validation"].get("blocker") or "V_phi training metrics validation failed")
    except subprocess.TimeoutExpired as exc:
        (output_dir / "v_phi_train_stdout.log").write_text(_tail_text(exc.stdout), encoding="utf-8")
        (output_dir / "v_phi_train_stderr.log").write_text(_tail_text(exc.stderr), encoding="utf-8")
        manifest["status"] = "failed"
        manifest["blockers"].append("training command timed out")
    except RuntimeError as exc:
        manifest["status"] = "failed"
        message = str(exc)
        if "timed out" in message:
            manifest["blockers"].append("training command timed out")
        else:
            manifest["blockers"].append(f"training command failed: {type(exc).__name__}: {exc}")
    except OSError as exc:
        manifest["status"] = "failed"
        manifest["blockers"].append(f"training command failed to start: {type(exc).__name__}: {exc}")
    finally:
        if manifest.get("status") == "succeeded" and not manifest.get("model_usable"):
            manifest["status"] = "failed"
            manifest["blockers"].append("V_phi training succeeded but model was not marked usable")
        manifest["blockers"] = list(dict.fromkeys(str(item) for item in manifest.get("blockers") or [] if item))
        _cleanup_memory()
    return manifest


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether `path` can be represented relative to `parent`.

    Args:
        path: Candidate path.
        parent: Candidate parent path.

    Returns:
        True when `path.relative_to(parent)` would succeed.
    """

    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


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


def _generation_hook_status(settings: dict, model_path: Path | None, model_usable: bool, model_sha256: str | None) -> str:
    """Classify whether V_phi can be used by Boltz generation.

    Args:
        settings: Run settings.
        model_path: V_phi model path.
        model_usable: Whether the model file passed validation for generation.
        model_sha256: Model sha256 when available.

    Returns:
        Hook status string.
    """

    if not bool(settings.get("boltz_use_potentials", False)):
        return "trained_workflow_side_only" if model_usable else "not_requested"
    if not model_usable or not model_sha256 or not model_path:
        return "enabled_untrained"
    if _v_phi_direct_backend_supported(settings, "trained_and_used"):
        return "trained_and_used"
    return "trained_workflow_side_only_builtin_potentials_requested"


def _v_phi_direct_backend_supported(settings: dict, hook_status: str) -> bool:
    """Return whether V_phi is directly consumed by the generation backend.

    Args:
        settings: Run settings.
        hook_status: Current V_phi hook status.

    Returns:
        True only when a non-standard backend explicitly declares direct custom
        V_phi model support and the hook status confirms direct use.
    """

    return bool(settings.get("boltz_custom_v_phi_potential_supported", False)) and hook_status == "trained_and_used"


def _v_phi_generation_contract(settings: dict, hook_status: str) -> dict:
    """Build a truthful generation contract for a V_phi manifest.

    Args:
        settings: Run settings.
        hook_status: Current V_phi hook status.

    Returns:
        Serializable contract separating standard Boltz builtin potentials from
        workflow-side V_phi effects.
    """

    direct_supported = _v_phi_direct_backend_supported(settings, hook_status)
    return {
        "standard_boltz_builtin_potentials_requested": bool(settings.get("boltz_use_potentials", False)),
        "standard_boltz_custom_v_phi_model_supported": bool(settings.get("boltz_custom_v_phi_potential_supported", False)),
        "custom_v_phi_model_file_consumed_by_boltz": direct_supported,
        "custom_v_phi_direct_status": hook_status,
        "workflow_side_effective_mechanisms": [
            "rerank_policy",
            "rejection_policy",
            "target_manifold_schedule_metadata",
            "learning_update_provenance",
        ],
        "truthfulness_note": (
            "The repo-local V_phi model is not a native external-potential plugin for the standard Boltz CLI; "
            "without an explicitly supported custom backend it can affect generation only through workflow-side policy paths."
        ),
    }


def _feature_names() -> list[str]:
    """Return V_phi training feature names.

    Returns:
        Feature-name list.
    """

    return [
        "stable_after_relaxation",
        "confidence",
        "potential_energy_status",
        "potential_energy_trend",
        "trajectory_rmsd_final_nm",
        "trajectory_rg_final_nm",
        "mesoscopic_state_id",
        "mesoscopic_region",
        "state_occupancy",
        "delta_g_proxy",
        "transition_proxy",
        "precision_risk_state",
        "low_support_state",
        "manifold_projection_pc1",
        "manifold_projection_pc2",
    ]


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON with fallback.

    Args:
        path: JSON path.
        default: Default payload.

    Returns:
        Parsed JSON or default.
    """

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: object, default: float) -> float:
    """Convert a value to float with a fallback.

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


def _count_by(records: list[dict], key: str) -> dict:
    """Count records by one field, resolving label-source aliases.

    Args:
        records: Physical-label records.
        key: Field name to count.

    Returns:
        Count dictionary.
    """

    counts: dict[str, int] = {}
    for record in records:
        if key == "label_source":
            value = effective_label_source(record, "md_physical_label")
        else:
            value = record.get(key)
        bucket = str(value)
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def _policy_source_manifest_path(iteration: int, settings: dict) -> str:
    """Return the source manifest path used by fallback rerank policy generation.

    Args:
        iteration: Active workflow iteration.
        settings: Run settings.

    Returns:
        Run-relative source manifest path or configured review manifest path.
    """

    if bool(settings.get("md_traj_review_mode")):
        return str(settings.get("historical_md_review_manifest") or f"artifacts/training/iter_{iteration:03d}/historical_md_training_labels.jsonl")
    return f"artifacts/physical_labels/iter_{iteration:03d}/physical_labels_merged.jsonl"


def _cleanup_memory() -> None:
    """Release Python and CUDA memory after V_phi training attempts."""

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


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


# End of file: records V_phi training-data and generation-hook status artifacts.
