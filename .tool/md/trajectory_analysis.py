from __future__ import annotations

import argparse
import importlib
import json
import math
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    _repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_repo_root / ".tool"))
    sys.path.insert(0, str(_repo_root))
    from agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded

    ensure_project_tool_loaded()
    ensure_project_agents_loaded()

from project_tool.md.trajectory_schema import (
    DETERMINISTIC_PROXY_FALLBACK,
    TRUE_TRAJECTORY_ANALYSIS,
    USABLE_FOR_TRAJECTORY_ANALYSIS,
    TRAJECTORY_STATE_LABEL_SCHEMA_VERSION,
    make_blocker,
)
from project_tool.runtime.core.progress import PROGRESS_HEARTBEAT_SECONDS, ProgressReporter
from project_tool.runtime.core.run_context import RunContext


TRAJECTORY_ANALYSIS_SCHEDULE_SCHEMA_VERSION = "trajectory-analysis-schedule-v1"
TRAJECTORY_FEATURE_MATRIX_SCHEMA_VERSION = "trajectory-feature-matrix-v1"
TRAJECTORY_PROJECTION_SCHEMA_VERSION = "trajectory-projection-v1"
TRAJECTORY_FES_SCHEMA_VERSION = "trajectory-fes-summary-v1"
TRAJECTORY_MSM_SCHEMA_VERSION = "trajectory-msm-summary-v1"
TRAJECTORY_ANALYSIS_EXECUTION_SCHEMA_VERSION = "trajectory-analysis-execution-v1"

ALLOWED_CONTROLLED_CODE_TARGETS = {
    ".tool/md/trajectory_analysis.py",
    ".tool/evaluation/trajectory_dynamics.py",
    ".tool/workflow/stages/trajectory_analysis_stage.py",
}

FORBIDDEN_WRITE_PREFIXES = (
    "ad_hoc_scripts/",
    "artifacts/trajectory_analysis/ad_hoc_scripts/",
    "production_artifact_mutation_during_tests",
)

TRAJECTORY_FEATURE_NAMES = [
    "ca_rmsd_to_first_nm",
    "ca_radius_of_gyration_nm",
    "ca_end_to_end_distance_nm",
    "ca_contact_mean_nm",
    "ca_contact_min_nm",
    "ca_contact_fraction_below_0_8nm",
    "ca_i_i4_compaction_proxy",
    "potential_energy_kj_mol",
    "rmsd_xvg_nm",
    "rg_xvg_nm",
]


def build_trajectory_analysis_schedule(
    run_dir: Path,
    iteration: int,
    manifest: dict[str, Any],
    decision_payload: dict[str, Any],
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an auditable trajectory-analysis scheduling interface.

    Inputs:
        run_dir: Active run directory used only for artifact path rendering.
        iteration: Active workflow iteration.
        manifest: Deterministic trajectory-analysis contract manifest.
        decision_payload: Agent decision payload or nested decision dictionary.
        settings: Optional run settings that may allow later execution.
    Outputs:
        Serializable schedule describing code-generation requests, command
        boundaries, heartbeat requirements, blockers, and expected artifacts.
    """

    settings = settings or {}
    decision = _extract_decision(decision_payload)
    command_items = _normalize_command_plan(decision.get("command_plan", []), run_dir)
    code_requests = _normalize_code_requests(decision.get("controlled_code_targets", []))
    fallback = manifest.get("fallback_policy", {})
    effective_source = fallback.get("effective_source")
    decision_status = str(decision.get("decision_status") or "fallback_to_proxy_only")
    schedule_status = _schedule_status(decision_status, effective_source, command_items, code_requests)
    auto_execute = _auto_execution_allowed(settings, schedule_status, command_items)
    artifact_contract = manifest.get("artifact_contract", {})
    output_dir = artifact_contract.get("output_dir", f"artifacts/trajectory_analysis/iter_{iteration:03d}")
    blockers = list(decision.get("blockers") or [])
    blockers.extend(_schedule_blockers(schedule_status, command_items, code_requests))
    return {
        "schema_version": TRAJECTORY_ANALYSIS_SCHEDULE_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "analysis_scope": "controlled_trajectory_analysis_scheduling",
        "schedule_status": schedule_status,
        "decision_status": decision_status,
        "effective_source": effective_source,
        "truthfulness_guard": {
            "true_analysis_requires_real_trajectory_frames": True,
            "proxy_fallback_must_not_be_labeled_true": True,
            "schedule_does_not_imply_execution": True,
        },
        "execution_policy": {
            "auto_execute_requested": bool(settings.get("trajectory_analysis_auto_execute", False)),
            "auto_execute_allowed": auto_execute,
            "default_auto_execute": False,
            "heartbeat_required": True,
            "heartbeat_seconds": _trajectory_heartbeat_seconds(settings),
            "status_artifacts": [
                "status.json",
                "logs/agent.log",
                "artifacts/progress/events.jsonl",
            ],
            "long_task_runner": "project_tool.runtime.core.progress.run_with_progress",
        },
        "controlled_code_generation": {
            "allowed_targets": sorted(ALLOWED_CONTROLLED_CODE_TARGETS),
            "requests": code_requests,
            "write_scope_rule": "Only repo-controlled code targets are allowed; do not create ad-hoc run-directory scripts.",
        },
        "command_schedule": {
            "commands": command_items,
            "runnable_command_count": sum(1 for item in command_items if item.get("allowed_to_execute")),
            "execution_mode": "auto_execute_with_heartbeat" if auto_execute else "plan_only_until_enabled",
            "requires_operator_or_future_stage": not auto_execute,
        },
        "expected_outputs": _expected_outputs(decision, artifact_contract),
        "output_dir": output_dir,
        "blockers": blockers,
        "source_paths": {
            "manifest": f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_manifest.json",
            "decision": f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_decision.json",
        },
        "next_phase_tasks": [
            "Phase 4B.4 frame-level feature extraction",
            "Phase 4B.5 tICA/PCA/UMAP low-dimensional dynamics",
            "Phase 4B.6 trajectory-derived FES/FEL labels",
            "Phase 4B.7 MSM/transition-state evidence",
            "Phase 4B.8 downstream true-label merge",
        ],
        "run_dir": str(run_dir),
    }


def validate_trajectory_analysis_schedule(schedule: dict[str, Any]) -> dict[str, Any]:
    """Validate the controlled trajectory-analysis schedule contract.

    Inputs:
        schedule: Schedule dictionary returned by build_trajectory_analysis_schedule().
    Outputs:
        Validation report with errors, warnings, and validity flag.
    """

    errors: list[str] = []
    warnings: list[str] = []
    if schedule.get("schema_version") != TRAJECTORY_ANALYSIS_SCHEDULE_SCHEMA_VERSION:
        errors.append("invalid_or_missing_schedule_schema_version")
    if not schedule.get("execution_policy", {}).get("heartbeat_required"):
        errors.append("missing_heartbeat_requirement")
    for request in schedule.get("controlled_code_generation", {}).get("requests", []):
        if not request.get("allowed"):
            warnings.append(f"disallowed_code_target:{request.get('target')}")
    for command in schedule.get("command_schedule", {}).get("commands", []):
        if command.get("allowed_to_execute") and not command.get("uses_heartbeat"):
            errors.append(f"command_without_heartbeat:{command.get('command_id')}")
        if command.get("writes_to_forbidden_location"):
            errors.append(f"command_writes_forbidden_location:{command.get('command_id')}")
    return {
        "schema_version": "trajectory-analysis-schedule-validation-v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "command_count": len(schedule.get("command_schedule", {}).get("commands", [])),
        "code_request_count": len(schedule.get("controlled_code_generation", {}).get("requests", [])),
    }


def render_trajectory_analysis_schedule_report(schedule: dict[str, Any]) -> str:
    """Render the controlled trajectory-analysis schedule as Markdown.

    Inputs:
        schedule: Schedule dictionary.
    Outputs:
        Markdown report text suitable for run artifacts and human review.
    """

    policy = schedule.get("execution_policy", {})
    command_schedule = schedule.get("command_schedule", {})
    lines = [
        f"# Trajectory Analysis Schedule Iteration {schedule.get('iteration')}",
        "",
        f"- Schema: `{schedule.get('schema_version')}`",
        f"- Schedule status: `{schedule.get('schedule_status')}`",
        f"- Decision status: `{schedule.get('decision_status')}`",
        f"- Effective source: `{schedule.get('effective_source')}`",
        f"- Auto execute allowed: `{policy.get('auto_execute_allowed')}`",
        f"- Heartbeat seconds: `{policy.get('heartbeat_seconds')}`",
        f"- Execution mode: `{command_schedule.get('execution_mode')}`",
        "",
        "## Controlled Code Requests",
        "",
    ]
    requests = schedule.get("controlled_code_generation", {}).get("requests", [])
    if requests:
        for request in requests:
            lines.append(f"- `{request.get('target')}` allowed=`{request.get('allowed')}` reason=`{request.get('reason')}`")
    else:
        lines.append("- None.")
    lines.extend(["", "## Command Schedule", ""])
    commands = command_schedule.get("commands", [])
    if commands:
        for command in commands:
            lines.append(
                f"- `{command.get('command_id')}` allowed=`{command.get('allowed_to_execute')}` "
                f"heartbeat=`{command.get('uses_heartbeat')}` command=`{command.get('raw_command')}`"
            )
    else:
        lines.append("- No commands scheduled.")
    lines.extend(["", "## Blockers", ""])
    blockers = schedule.get("blockers", [])
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def write_trajectory_analysis_schedule(run_dir: Path, schedule: dict[str, Any]) -> dict[str, str]:
    """Write schedule JSON and Markdown report into the run directory.

    Inputs:
        run_dir: Active run directory.
        schedule: Schedule dictionary.
    Outputs:
        Run-relative paths for schedule and report artifacts.
    """

    iteration = int(schedule.get("iteration", 0))
    output_dir = Path(str(schedule.get("output_dir") or f"artifacts/trajectory_analysis/iter_{iteration:03d}"))
    schedule_path = run_dir / output_dir / "trajectory_analysis_schedule.json"
    report_path = run_dir / output_dir / "trajectory_analysis_schedule.md"
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_path.write_text(json.dumps(schedule, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_trajectory_analysis_schedule_report(schedule), encoding="utf-8")
    return {
        "schedule": str(schedule_path.relative_to(run_dir)),
        "report": str(report_path.relative_to(run_dir)),
    }


def extract_frame_level_features(
    run_dir: Path,
    iteration: int,
    manifest: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    reporter: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Extract frame-level trajectory features into JSON and NPZ artifacts.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        manifest: Optional trajectory-analysis manifest. Loaded from run
            artifacts when omitted.
        settings: Optional run settings controlling stride and frame limits.
        reporter: Optional progress reporter for terminal/status heartbeat.
    Outputs:
        Feature matrix summary with artifact paths, per-job frame counts,
        feature names, missing-feature reasons, and truthfulness metadata.
    """

    settings = settings or {}
    manifest = manifest or _load_manifest(run_dir, iteration)
    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    _emit_progress(reporter, "feature_extraction", "started frame-level feature extraction", 0.0)
    started = time.monotonic()
    records: list[dict[str, Any]] = []
    matrix_rows: list[list[float]] = []
    row_metadata: list[dict[str, Any]] = []
    job_summaries: list[dict[str, Any]] = []
    global_missing_reasons: list[str] = []

    for job_index, job_record in enumerate(manifest.get("job_usability", []), start=1):
        job_summary, job_rows, job_row_metadata = _extract_one_job_features(
            run_dir,
            job_record,
            settings,
            reporter,
            job_index,
            len(manifest.get("job_usability", [])),
        )
        job_summaries.append(job_summary)
        matrix_rows.extend(job_rows)
        row_metadata.extend(job_row_metadata)
        records.extend(job_summary.get("representative_frames", []))
        global_missing_reasons.extend(job_summary.get("missing_feature_reasons", []))

    npz_path = output_dir / "trajectory_feature_matrix.npz"
    npz_status = _write_feature_npz(npz_path, matrix_rows, row_metadata, job_summaries)
    true_frame_count = sum(int(item.get("frame_count", 0) or 0) for item in job_summaries if item.get("feature_source") == TRUE_TRAJECTORY_ANALYSIS)
    status = "features_extracted" if true_frame_count > 0 else "no_true_frames_extracted"
    blockers = _feature_matrix_blockers(job_summaries, npz_status)
    payload = {
        "schema_version": TRAJECTORY_FEATURE_MATRIX_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "analysis_scope": "frame_level_feature_extraction",
        "feature_status": status,
        "label_source": TRUE_TRAJECTORY_ANALYSIS if true_frame_count > 0 else DETERMINISTIC_PROXY_FALLBACK,
        "must_not_mark_true_trajectory_analysis": true_frame_count == 0,
        "truthfulness_guard": {
            "true_analysis_requires_real_trajectory_frames": True,
            "frame_count_from_reader": true_frame_count,
            "proxy_fallback_must_not_be_labeled_true": true_frame_count == 0,
        },
        "feature_names": TRAJECTORY_FEATURE_NAMES,
        "feature_units": _feature_units(),
        "matrix_shape": [len(matrix_rows), len(TRAJECTORY_FEATURE_NAMES)],
        "job_count": len(job_summaries),
        "usable_job_count": sum(1 for item in job_summaries if item.get("usability_status") == USABLE_FOR_TRAJECTORY_ANALYSIS),
        "true_frame_count": true_frame_count,
        "time_grid": _global_time_grid(job_summaries),
        "jobs": job_summaries,
        "representative_frames": _select_global_representative_frames(records),
        "missing_feature_reasons": sorted(set(global_missing_reasons)),
        "blockers": blockers,
        "paths": {
            "feature_matrix_json": str((output_dir / "trajectory_feature_matrix.json").relative_to(run_dir)),
            "feature_matrix_npz": str(npz_path.relative_to(run_dir)) if npz_status.get("written") else None,
            "feature_report": str((output_dir / "trajectory_feature_matrix.md").relative_to(run_dir)),
        },
        "npz_status": npz_status,
        "settings": {
            "trajectory_analysis_stride": int(settings.get("trajectory_analysis_stride", 1) or 1),
            "trajectory_analysis_max_frames_per_job": int(settings.get("trajectory_analysis_max_frames_per_job", 2000) or 2000),
            "trajectory_analysis_contact_cutoff_nm": float(settings.get("trajectory_analysis_contact_cutoff_nm", 0.8) or 0.8),
        },
    }
    json_path = output_dir / "trajectory_feature_matrix.json"
    report_path = output_dir / "trajectory_feature_matrix.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_feature_matrix_report(payload), encoding="utf-8")
    _emit_progress(
        reporter,
        "feature_extraction",
        f"finished frame-level feature extraction status={status} true_frames={true_frame_count}",
        time.monotonic() - started,
        eta_status="not_applicable",
    )
    return payload


def validate_feature_matrix_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a frame-level feature matrix summary.

    Inputs:
        payload: Parsed `trajectory_feature_matrix.json` payload.
    Outputs:
        Validation report with schema errors, warnings, and summary counts.
    """

    errors: list[str] = []
    warnings: list[str] = []
    if payload.get("schema_version") != TRAJECTORY_FEATURE_MATRIX_SCHEMA_VERSION:
        errors.append("invalid_or_missing_feature_matrix_schema_version")
    if payload.get("feature_names") != TRAJECTORY_FEATURE_NAMES:
        errors.append("feature_name_contract_changed")
    matrix_shape = payload.get("matrix_shape", [])
    if len(matrix_shape) != 2 or int(matrix_shape[1] if len(matrix_shape) > 1 else -1) != len(TRAJECTORY_FEATURE_NAMES):
        errors.append("invalid_matrix_shape")
    if payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and int(payload.get("true_frame_count", 0) or 0) <= 0:
        errors.append("true_label_source_without_reader_frames")
    if int(payload.get("true_frame_count", 0) or 0) > 0 and not payload.get("npz_status", {}).get("written"):
        errors.append("true_frames_without_npz_artifact")
    if payload.get("label_source") == DETERMINISTIC_PROXY_FALLBACK and not payload.get("must_not_mark_true_trajectory_analysis", True):
        errors.append("proxy_fallback_can_be_mislabeled_true")
    for job in payload.get("jobs", []):
        if int(job.get("frame_count", 0) or 0) <= 0 and not job.get("missing_feature_reasons"):
            warnings.append(f"job_without_frames_or_reasons:{job.get('md_job_id')}")
    return {
        "schema_version": "trajectory-feature-matrix-validation-v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "row_count": int(matrix_shape[0]) if matrix_shape else 0,
        "feature_count": int(matrix_shape[1]) if len(matrix_shape) > 1 else 0,
        "true_frame_count": int(payload.get("true_frame_count", 0) or 0),
    }


def build_low_dimensional_projection(
    run_dir: Path,
    iteration: int,
    feature_payload: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    reporter: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Build a tICA/PCA/UMAP projection from trajectory feature artifacts.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        feature_payload: Optional parsed trajectory feature matrix payload.
            Loaded from run artifacts when omitted.
        settings: Optional run settings controlling projection method and lag.
        reporter: Optional progress reporter for terminal/status heartbeat.
    Outputs:
        Projection payload with method, quality, per-frame coordinates,
        blockers, truthfulness guard, and artifact paths.
    """

    settings = settings or {}
    manifest = _load_manifest(run_dir, iteration)
    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    _emit_progress(reporter, "projection", "started low-dimensional trajectory projection", 0.0)
    started = time.monotonic()
    feature_payload = feature_payload or _load_feature_matrix_payload(run_dir, iteration, manifest)
    matrix_payload = _load_feature_matrix_arrays(run_dir, feature_payload)
    blockers: list[dict[str, Any]] = list(matrix_payload.get("blockers", []))
    method_payload: dict[str, Any]
    if not _feature_payload_has_true_frames(feature_payload):
        method_payload = _fallback_projection_payload(
            "no_true_feature_frames",
            "Feature matrix has no true trajectory frames; projection cannot be labeled trajectory-derived.",
        )
    elif matrix_payload.get("status") != "loaded":
        reason = str(matrix_payload.get("status") or "feature_matrix_load_failed")
        method_payload = _fallback_projection_payload(reason, "Feature matrix arrays could not be loaded for projection.")
    else:
        method_payload = _compute_projection_from_matrix(matrix_payload, settings)
        blockers.extend(method_payload.get("blockers", []))

    method = str(method_payload.get("method") or "fallback")
    artifact_name = _projection_artifact_name(method)
    projection_path = output_dir / artifact_name
    rows = method_payload.get("projection_rows", [])
    label_source = TRUE_TRAJECTORY_ANALYSIS if method != "fallback" and rows else DETERMINISTIC_PROXY_FALLBACK
    payload = {
        "schema_version": TRAJECTORY_PROJECTION_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "analysis_scope": "trajectory_low_dimensional_dynamics",
        "projection_status": "projection_built" if label_source == TRUE_TRAJECTORY_ANALYSIS else "projection_fallback",
        "method": method,
        "label_source": label_source,
        "must_not_mark_true_tica": method != "tica",
        "must_not_mark_true_trajectory_analysis": label_source != TRUE_TRAJECTORY_ANALYSIS,
        "truthfulness_guard": {
            "true_projection_requires_true_feature_frames": True,
            "fallback_must_not_be_labeled_true_tica": method != "tica",
            "fallback_must_not_be_labeled_true_trajectory_analysis": label_source != TRUE_TRAJECTORY_ANALYSIS,
        },
        "backend": method_payload.get("backend"),
        "preferred_method": str(settings.get("trajectory_projection_method") or "auto"),
        "lag_time_frames": method_payload.get("lag_time_frames"),
        "lag_time_ps": method_payload.get("lag_time_ps"),
        "components": method_payload.get("components", []),
        "explained_variance_ratio": method_payload.get("explained_variance_ratio", []),
        "kinetic_score": method_payload.get("kinetic_score"),
        "projection_quality": method_payload.get("projection_quality", {}),
        "projection_rows": rows,
        "row_count": len(rows),
        "source_feature_matrix": feature_payload.get("paths", {}),
        "feature_names": feature_payload.get("feature_names", []),
        "feature_matrix_shape": feature_payload.get("matrix_shape", []),
        "blockers": blockers,
        "missing_projection_reasons": sorted(set(method_payload.get("missing_projection_reasons", []) + matrix_payload.get("missing_projection_reasons", []))),
        "paths": {
            "projection_json": str(projection_path.relative_to(run_dir)),
            "projection_report": str((output_dir / "trajectory_projection.md").relative_to(run_dir)),
        },
        "settings": {
            "trajectory_projection_method": str(settings.get("trajectory_projection_method") or "auto"),
            "trajectory_projection_components": int(settings.get("trajectory_projection_components", 2) or 2),
            "trajectory_tica_lag_frames": int(settings.get("trajectory_tica_lag_frames", 5) or 5),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    projection_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "trajectory_projection.md").write_text(render_projection_report(payload), encoding="utf-8")
    _emit_progress(
        reporter,
        "projection",
        f"finished low-dimensional projection method={method} rows={len(rows)}",
        time.monotonic() - started,
        eta_status="not_applicable",
    )
    return payload


def validate_projection_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a trajectory low-dimensional projection payload.

    Inputs:
        payload: Parsed projection artifact payload.
    Outputs:
        Validation report with schema errors, warnings, and summary counts.
    """

    errors: list[str] = []
    warnings: list[str] = []
    method = str(payload.get("method") or "")
    if payload.get("schema_version") != TRAJECTORY_PROJECTION_SCHEMA_VERSION:
        errors.append("invalid_or_missing_projection_schema_version")
    if method not in {"tica", "pca", "umap", "fallback"}:
        errors.append(f"invalid_projection_method:{method}")
    if method == "fallback" and payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS:
        errors.append("fallback_projection_labeled_true_trajectory_analysis")
    if method != "tica" and not payload.get("must_not_mark_true_tica", True):
        errors.append("non_tica_projection_can_be_mislabeled_true_tica")
    if method != "fallback" and int(payload.get("row_count", 0) or 0) <= 0:
        errors.append("non_fallback_projection_without_rows")
    if payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and payload.get("must_not_mark_true_trajectory_analysis"):
        errors.append("true_projection_marked_as_must_not_mark_true")
    if method == "tica" and not payload.get("lag_time_frames"):
        warnings.append("tica_projection_without_lag_time_frames")
    if method == "pca" and not payload.get("explained_variance_ratio"):
        warnings.append("pca_projection_without_explained_variance_ratio")
    return {
        "schema_version": "trajectory-projection-validation-v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "method": method,
        "row_count": int(payload.get("row_count", 0) or 0),
        "label_source": payload.get("label_source"),
    }


def render_projection_report(payload: dict[str, Any]) -> str:
    """Render a Markdown report for trajectory low-dimensional projection.

    Inputs:
        payload: Projection payload.
    Outputs:
        Markdown report text.
    """

    quality = payload.get("projection_quality", {})
    lines = [
        f"# Trajectory Projection Iteration {payload.get('iteration')}",
        "",
        f"- Schema: `{payload.get('schema_version')}`",
        f"- Projection status: `{payload.get('projection_status')}`",
        f"- Method: `{payload.get('method')}`",
        f"- Backend: `{payload.get('backend')}`",
        f"- Label source: `{payload.get('label_source')}`",
        f"- Row count: `{payload.get('row_count')}`",
        f"- Lag frames: `{payload.get('lag_time_frames')}`",
        f"- Kinetic score: `{payload.get('kinetic_score')}`",
        f"- Quality status: `{quality.get('quality_status')}`",
        "",
        "## Explained Variance Ratio",
        "",
    ]
    ratios = payload.get("explained_variance_ratio", [])
    lines.extend(f"- {round(float(value), 6)}" for value in ratios) if ratios else lines.append("- Not available.")
    lines.extend(["", "## Missing Projection Reasons", ""])
    reasons = payload.get("missing_projection_reasons", [])
    lines.extend(f"- {item}" for item in reasons) if reasons else lines.append("- None.")
    lines.extend(["", "## Blockers", ""])
    blockers = payload.get("blockers", [])
    if blockers:
        for blocker in blockers:
            if isinstance(blocker, dict):
                lines.append(f"- `{blocker.get('blocker_class')}`: {blocker.get('message')}")
            else:
                lines.append(f"- {blocker}")
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def render_feature_matrix_report(payload: dict[str, Any]) -> str:
    """Render a Markdown report for frame-level trajectory features.

    Inputs:
        payload: Feature matrix payload.
    Outputs:
        Markdown report text.
    """

    lines = [
        f"# Trajectory Feature Matrix Iteration {payload.get('iteration')}",
        "",
        f"- Schema: `{payload.get('schema_version')}`",
        f"- Feature status: `{payload.get('feature_status')}`",
        f"- Label source: `{payload.get('label_source')}`",
        f"- Matrix shape: `{payload.get('matrix_shape')}`",
        f"- True reader frame count: `{payload.get('true_frame_count')}`",
        f"- NPZ written: `{payload.get('npz_status', {}).get('written')}`",
        "",
        "## Feature Names",
        "",
    ]
    lines.extend(f"- `{name}`" for name in payload.get("feature_names", []))
    lines.extend(["", "## Jobs", ""])
    jobs = payload.get("jobs", [])
    if jobs:
        for job in jobs:
            lines.append(
                f"- `{job.get('md_job_id')}` source=`{job.get('feature_source')}` "
                f"frames=`{job.get('frame_count')}` status=`{job.get('feature_status')}`"
            )
    else:
        lines.append("- No trajectory jobs were present.")
    lines.extend(["", "## Missing Feature Reasons", ""])
    reasons = payload.get("missing_feature_reasons", [])
    lines.extend(f"- {item}" for item in reasons) if reasons else lines.append("- None.")
    lines.extend(["", "## Blockers", ""])
    blockers = payload.get("blockers", [])
    if blockers:
        for blocker in blockers:
            if isinstance(blocker, dict):
                lines.append(f"- `{blocker.get('blocker_class')}`: {blocker.get('message')}")
            else:
                lines.append(f"- {blocker}")
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def _load_manifest(run_dir: Path, iteration: int) -> dict[str, Any]:
    """Load the trajectory-analysis manifest for an iteration.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
    Outputs:
        Parsed manifest dictionary.
    """

    manifest_path = run_dir / "artifacts" / "trajectory_analysis" / f"iter_{iteration:03d}" / "trajectory_analysis_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _trajectory_output_dir(iteration: int, manifest: dict[str, Any]) -> Path:
    """Return the run-relative trajectory-analysis output directory.

    Inputs:
        iteration: Active workflow iteration.
        manifest: Trajectory-analysis manifest.
    Outputs:
        Run-relative output directory path.
    """

    return Path(str(manifest.get("artifact_contract", {}).get("output_dir") or f"artifacts/trajectory_analysis/iter_{iteration:03d}"))


def _extract_one_job_features(
    run_dir: Path,
    job_record: dict[str, Any],
    settings: dict[str, Any],
    reporter: ProgressReporter | None,
    job_index: int,
    job_count: int,
) -> tuple[dict[str, Any], list[list[float]], list[dict[str, Any]]]:
    """Extract feature rows for one trajectory-analysis job.

    Inputs:
        run_dir: Active run directory.
        job_record: Job usability record from the manifest.
        settings: Run settings controlling stride, frame caps, and cutoffs.
        reporter: Optional progress reporter.
        job_index: One-based job index for progress messages.
        job_count: Total job count for progress messages.
    Outputs:
        Job summary, feature rows, and per-row metadata.
    """

    started = time.monotonic()
    md_job_id = str(job_record.get("md_job_id") or "unknown")
    candidate_id = str(job_record.get("candidate_id") or "unknown")
    _emit_progress(reporter, "feature_extraction", f"processing trajectory job {job_index}/{job_count}: {md_job_id}", 0.0)
    base_summary = {
        "candidate_id": candidate_id,
        "md_job_id": md_job_id,
        "replicate_id": job_record.get("replicate_id"),
        "replicate_seed": job_record.get("replicate_seed"),
        "md_stage_id": job_record.get("md_stage_id"),
        "usability_status": job_record.get("usability_status"),
        "feature_status": "not_started",
        "feature_source": DETERMINISTIC_PROXY_FALLBACK,
        "frame_count": 0,
        "feature_names": TRAJECTORY_FEATURE_NAMES,
        "time_grid_ps": [],
        "time_grid_summary": {},
        "missing_feature_reasons": [],
        "representative_frames": [],
        "paths": _job_source_paths(job_record),
        "backend": None,
        "blockers": job_record.get("blockers", []),
    }
    if job_record.get("usability_status") != USABLE_FOR_TRAJECTORY_ANALYSIS:
        reasons = _blocker_reasons(job_record.get("blockers", [])) or [f"job_not_usable:{job_record.get('usability_status')}"]
        base_summary.update({"feature_status": "blocked", "missing_feature_reasons": reasons})
        return base_summary, [], []
    trajectory_path, topology_path, path_reasons = _resolve_required_trajectory_paths(run_dir, job_record)
    if trajectory_path is None or topology_path is None:
        base_summary.update({"feature_status": "blocked", "missing_feature_reasons": path_reasons})
        base_summary["blockers"] = list(base_summary["blockers"]) + [
            make_blocker("missing_trajectory", reason, details={"md_job_id": md_job_id}) for reason in path_reasons
        ]
        return base_summary, [], []

    frames = _read_trajectory_ca_frames(trajectory_path, topology_path, settings)
    if frames.get("status") != "read":
        reasons = list(frames.get("missing_feature_reasons", [])) or [str(frames.get("status") or "trajectory_reader_failed")]
        base_summary.update(
            {
                "feature_status": "blocked",
                "backend": frames.get("backend"),
                "missing_feature_reasons": reasons,
                "blockers": list(base_summary["blockers"]) + frames.get("blockers", []),
            }
        )
        return base_summary, [], []

    time_grid = [float(value) for value in frames.get("time_grid_ps", [])]
    ca_frames = frames.get("ca_frames_nm", [])
    analysis_dir = _analysis_dir_for_job(run_dir, job_record)
    auxiliary_series, auxiliary_reasons = _read_auxiliary_series(analysis_dir)
    missing_reasons = list(auxiliary_reasons)
    rows: list[list[float]] = []
    row_metadata: list[dict[str, Any]] = []
    first_coords = ca_frames[0] if ca_frames else []
    for frame_index, coords_nm in enumerate(ca_frames):
        time_ps = time_grid[frame_index] if frame_index < len(time_grid) else float(frame_index)
        feature_payload = _compute_frame_features(coords_nm, first_coords, time_ps, auxiliary_series, settings)
        rows.append(feature_payload["values"])
        row_metadata.append(
            {
                "candidate_id": candidate_id,
                "md_job_id": md_job_id,
                "replicate_id": job_record.get("replicate_id"),
                "frame_index": frame_index,
                "time_ps": round(time_ps, 6),
                "feature_source": TRUE_TRAJECTORY_ANALYSIS,
            }
        )
        missing_reasons.extend(feature_payload.get("missing_feature_reasons", []))

    representative_frames = _representative_frames_for_job(candidate_id, md_job_id, job_record, rows, time_grid)
    summary = dict(base_summary)
    summary.update(
        {
            "feature_status": "features_extracted" if rows else "no_frames_after_filtering",
            "feature_source": TRUE_TRAJECTORY_ANALYSIS if rows else DETERMINISTIC_PROXY_FALLBACK,
            "frame_count": len(rows),
            "backend": frames.get("backend"),
            "topology_atom_count": frames.get("topology_atom_count"),
            "selected_atom_count": frames.get("selected_atom_count"),
            "time_grid_ps": [round(value, 6) for value in time_grid[: len(rows)]],
            "time_grid_summary": _time_grid_summary(time_grid[: len(rows)]),
            "missing_feature_reasons": sorted(set(missing_reasons)),
            "representative_frames": representative_frames,
            "reader_metadata": frames.get("reader_metadata", {}),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    )
    _emit_progress(
        reporter,
        "feature_extraction",
        f"finished trajectory job {job_index}/{job_count}: {md_job_id} frames={len(rows)}",
        time.monotonic() - started,
        eta_status="unknown",
    )
    return summary, rows, row_metadata


def _read_trajectory_ca_frames(trajectory_path: Path, topology_path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Read CA coordinates from a trajectory using MDAnalysis or mdtraj.

    Inputs:
        trajectory_path: Production trajectory path.
        topology_path: GROMACS TPR/topology path.
        settings: Run settings with backend preference, stride, and frame cap.
    Outputs:
        Reader payload with CA coordinates in nm and time grid in ps, or
        blocker metadata when no backend can read the inputs.
    """

    backend_preference = str(settings.get("trajectory_analysis_backend") or "auto")
    backend_order = _reader_backend_order(backend_preference)
    blockers: list[dict[str, Any]] = []
    for backend in backend_order:
        if backend == "MDAnalysis":
            if importlib.util.find_spec("MDAnalysis") is None:
                blockers.append(
                    make_blocker(
                        "dependency_blocked",
                        "MDAnalysis is not importable for trajectory frame reading.",
                        details={"backend": "MDAnalysis"},
                    )
                )
                continue
            payload = _read_with_mdanalysis(trajectory_path, topology_path, settings)
        elif backend == "mdtraj":
            if importlib.util.find_spec("mdtraj") is None:
                blockers.append(
                    make_blocker(
                        "dependency_blocked",
                        "mdtraj is not importable for trajectory frame reading.",
                        details={"backend": "mdtraj"},
                    )
                )
                continue
            payload = _read_with_mdtraj(trajectory_path, topology_path, settings)
        else:
            continue
        if payload.get("status") == "read":
            return payload
        blockers.extend(payload.get("blockers", []))
    return {
        "status": "blocked",
        "backend": None,
        "ca_frames_nm": [],
        "time_grid_ps": [],
        "missing_feature_reasons": sorted(set(_blocker_reasons(blockers) or ["no_trajectory_reader_backend_succeeded"])),
        "blockers": blockers
        or [
            make_blocker(
                "dependency_blocked",
                "No trajectory reader backend succeeded; install MDAnalysis or mdtraj and verify topology support.",
                details={"requested_backend": backend_preference},
            )
        ],
    }


def _read_with_mdanalysis(trajectory_path: Path, topology_path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Read trajectory CA coordinates with MDAnalysis.

    Inputs:
        trajectory_path: Production trajectory path.
        topology_path: GROMACS TPR/topology path.
        settings: Run settings with stride and maximum frame count.
    Outputs:
        Reader payload containing CA frames in nm or blockers.
    """

    try:
        mdanalysis_module = importlib.import_module("MDAnalysis")
        universe = mdanalysis_module.Universe(str(topology_path), str(trajectory_path))
        ca_atoms = universe.select_atoms(str(settings.get("trajectory_analysis_atom_selection") or "name CA"))
        if len(ca_atoms) == 0:
            return _reader_blocked("MDAnalysis", "no_selected_ca_atoms", "No atoms matched the CA selection for MDAnalysis.")
        stride = max(1, int(settings.get("trajectory_analysis_stride", 1) or 1))
        max_frames = max(1, int(settings.get("trajectory_analysis_max_frames_per_job", 2000) or 2000))
        ca_frames_nm: list[list[list[float]]] = []
        time_grid_ps: list[float] = []
        selected_count = 0
        for raw_frame_index, timestep in enumerate(universe.trajectory):
            if raw_frame_index % stride != 0:
                continue
            ca_frames_nm.append(_coords_to_nested_list(ca_atoms.positions, scale=0.1))
            time_grid_ps.append(float(getattr(timestep, "time", selected_count)))
            selected_count += 1
            if selected_count >= max_frames:
                break
        if not ca_frames_nm:
            return _reader_blocked("MDAnalysis", "no_frames_read", "MDAnalysis opened the trajectory but yielded no frames after stride/filtering.")
        return {
            "status": "read",
            "backend": "MDAnalysis",
            "ca_frames_nm": ca_frames_nm,
            "time_grid_ps": time_grid_ps,
            "selected_atom_count": len(ca_atoms),
            "topology_atom_count": len(universe.atoms),
            "reader_metadata": {
                "trajectory_path": str(trajectory_path),
                "topology_path": str(topology_path),
                "stride": stride,
                "max_frames": max_frames,
            },
        }
    except Exception as exc:
        return _reader_blocked(
            "MDAnalysis",
            "reader_exception",
            f"MDAnalysis failed to read trajectory frames: {type(exc).__name__}: {exc}",
        )


def _read_with_mdtraj(trajectory_path: Path, topology_path: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Read trajectory CA coordinates with mdtraj.

    Inputs:
        trajectory_path: Production trajectory path.
        topology_path: GROMACS TPR/topology path.
        settings: Run settings with stride and maximum frame count.
    Outputs:
        Reader payload containing CA frames in nm or blockers.
    """

    try:
        mdtraj_module = importlib.import_module("mdtraj")
        stride = max(1, int(settings.get("trajectory_analysis_stride", 1) or 1))
        max_frames = max(1, int(settings.get("trajectory_analysis_max_frames_per_job", 2000) or 2000))
        chunk_size = max(1, int(settings.get("trajectory_analysis_chunk_size", 100) or 100))
        ca_frames_nm: list[list[list[float]]] = []
        time_grid_ps: list[float] = []
        selected_atom_count = 0
        topology_atom_count = 0
        for chunk in mdtraj_module.iterload(str(trajectory_path), top=str(topology_path), chunk=chunk_size, stride=stride):
            ca_indices = chunk.topology.select(str(settings.get("trajectory_analysis_mdtraj_selection") or "name CA"))
            selected_atom_count = int(len(ca_indices))
            topology_atom_count = int(chunk.n_atoms)
            if selected_atom_count == 0:
                return _reader_blocked("mdtraj", "no_selected_ca_atoms", "No atoms matched the CA selection for mdtraj.")
            for local_frame_index in range(int(chunk.n_frames)):
                ca_frames_nm.append(chunk.xyz[local_frame_index, ca_indices, :].tolist())
                if getattr(chunk, "time", None) is not None and len(chunk.time) > local_frame_index:
                    time_grid_ps.append(float(chunk.time[local_frame_index]))
                else:
                    time_grid_ps.append(float(len(time_grid_ps)))
                if len(ca_frames_nm) >= max_frames:
                    break
            if len(ca_frames_nm) >= max_frames:
                break
        if not ca_frames_nm:
            return _reader_blocked("mdtraj", "no_frames_read", "mdtraj opened the trajectory but yielded no frames after stride/filtering.")
        return {
            "status": "read",
            "backend": "mdtraj",
            "ca_frames_nm": ca_frames_nm,
            "time_grid_ps": time_grid_ps,
            "selected_atom_count": selected_atom_count,
            "topology_atom_count": topology_atom_count,
            "reader_metadata": {
                "trajectory_path": str(trajectory_path),
                "topology_path": str(topology_path),
                "stride": stride,
                "max_frames": max_frames,
                "chunk_size": chunk_size,
            },
        }
    except Exception as exc:
        return _reader_blocked("mdtraj", "reader_exception", f"mdtraj failed to read trajectory frames: {type(exc).__name__}: {exc}")


def _compute_frame_features(
    coords_nm: list[list[float]],
    first_coords_nm: list[list[float]],
    time_ps: float,
    auxiliary_series: dict[str, list[tuple[float, float]]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Compute one frame's feature vector from CA coordinates and summaries.

    Inputs:
        coords_nm: CA coordinates for the current frame in nm.
        first_coords_nm: CA coordinates for the first frame in nm.
        time_ps: Current frame time in ps.
        auxiliary_series: Optional xvg-derived energy/RMSD/Rg series.
        settings: Feature settings including contact cutoff.
    Outputs:
        Feature values and missing-feature reasons for this frame.
    """

    missing_reasons: list[str] = []
    contact_cutoff = float(settings.get("trajectory_analysis_contact_cutoff_nm", 0.8) or 0.8)
    values = [
        _rmsd_nm(coords_nm, first_coords_nm),
        _radius_of_gyration(coords_nm),
        _end_to_end_distance(coords_nm),
        *_contact_features(coords_nm, contact_cutoff),
        _i_i4_compaction_proxy(coords_nm),
    ]
    for feature_key, missing_reason in [
        ("potential_energy_kj_mol", "missing_potential_energy_xvg"),
        ("rmsd_xvg_nm", "missing_rmsd_xvg"),
        ("rg_xvg_nm", "missing_gyrate_xvg"),
    ]:
        value = _nearest_series_value(auxiliary_series.get(feature_key, []), time_ps)
        if math.isnan(value):
            missing_reasons.append(missing_reason)
        values.append(value)
    return {
        "values": [_finite_or_nan(value) for value in values],
        "missing_feature_reasons": missing_reasons,
    }


def _write_feature_npz(path: Path, matrix_rows: list[list[float]], row_metadata: list[dict[str, Any]], job_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Write trajectory feature matrix arrays in NPZ format.

    Inputs:
        path: Destination NPZ path.
        matrix_rows: Feature matrix rows.
        row_metadata: Per-row metadata dictionaries.
        job_summaries: Per-job summaries for provenance.
    Outputs:
        NPZ write status with blocker details when numpy is unavailable.
    """

    if importlib.util.find_spec("numpy") is None:
        return {
            "written": False,
            "reason": "numpy_not_available",
            "blocker": make_blocker("dependency_blocked", "numpy is required to write trajectory_feature_matrix.npz."),
        }
    numpy_module = importlib.import_module("numpy")
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = numpy_module.array(matrix_rows, dtype=float)
    if matrix.size == 0:
        matrix = numpy_module.empty((0, len(TRAJECTORY_FEATURE_NAMES)), dtype=float)
    metadata_json = numpy_module.array([json.dumps(row_metadata, ensure_ascii=False)], dtype=object)
    job_summary_json = numpy_module.array([json.dumps(job_summaries, ensure_ascii=False)], dtype=object)
    feature_names = numpy_module.array(TRAJECTORY_FEATURE_NAMES, dtype=object)
    numpy_module.savez_compressed(path, X=matrix, feature_names=feature_names, row_metadata_json=metadata_json, job_summary_json=job_summary_json)
    return {"written": True, "path": str(path), "row_count": int(matrix.shape[0]), "feature_count": int(matrix.shape[1])}


def _load_feature_matrix_payload(run_dir: Path, iteration: int, manifest: dict[str, Any]) -> dict[str, Any]:
    """Load the frame-level feature matrix payload for projection.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        manifest: Trajectory-analysis manifest used to locate artifacts.
    Outputs:
        Parsed feature matrix payload.
    """

    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    feature_path = output_dir / "trajectory_feature_matrix.json"
    return json.loads(feature_path.read_text(encoding="utf-8"))


def _feature_payload_has_true_frames(feature_payload: dict[str, Any]) -> bool:
    """Return whether feature payload contains true trajectory frame rows.

    Inputs:
        feature_payload: Parsed feature matrix payload.
    Outputs:
        True when the payload has true trajectory frames and is not fallback.
    """

    return (
        feature_payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS
        and int(feature_payload.get("true_frame_count", 0) or 0) > 0
        and not feature_payload.get("must_not_mark_true_trajectory_analysis", False)
    )


def _load_feature_matrix_arrays(run_dir: Path, feature_payload: dict[str, Any]) -> dict[str, Any]:
    """Load feature matrix arrays and metadata from NPZ artifacts.

    Inputs:
        run_dir: Active run directory.
        feature_payload: Parsed feature matrix payload.
    Outputs:
        Matrix payload with rows, metadata, feature names, or blockers.
    """

    if importlib.util.find_spec("numpy") is None:
        return {
            "status": "dependency_blocked",
            "blockers": [make_blocker("dependency_blocked", "numpy is required to load trajectory_feature_matrix.npz.")],
            "missing_projection_reasons": ["numpy_not_available"],
        }
    npz_value = feature_payload.get("paths", {}).get("feature_matrix_npz")
    if not npz_value:
        return {
            "status": "missing_feature_matrix_npz",
            "blockers": [make_blocker("missing_trajectory", "trajectory_feature_matrix.npz path is missing from feature payload.")],
            "missing_projection_reasons": ["missing_feature_matrix_npz"],
        }
    npz_path = Path(str(npz_value))
    if not npz_path.is_absolute():
        npz_path = run_dir / npz_path
    if not npz_path.exists():
        return {
            "status": "missing_feature_matrix_npz",
            "blockers": [make_blocker("missing_trajectory", "trajectory_feature_matrix.npz does not exist.", details={"path": str(npz_path)})],
            "missing_projection_reasons": ["missing_feature_matrix_npz"],
        }
    try:
        numpy_module = importlib.import_module("numpy")
        with numpy_module.load(npz_path, allow_pickle=True) as loaded:
            matrix = loaded["X"].astype(float)
            feature_names = [str(item) for item in loaded["feature_names"].tolist()]
            metadata_raw = loaded["row_metadata_json"].tolist()[0]
            row_metadata = json.loads(str(metadata_raw))
        return {
            "status": "loaded",
            "numpy": numpy_module,
            "matrix": matrix,
            "feature_names": feature_names,
            "row_metadata": row_metadata,
            "missing_projection_reasons": [],
            "blockers": [],
        }
    except Exception as exc:
        return {
            "status": "feature_matrix_load_failed",
            "blockers": [
                make_blocker(
                    "insufficient_sampling",
                    f"Failed to load trajectory_feature_matrix.npz: {type(exc).__name__}: {exc}",
                    details={"path": str(npz_path)},
                )
            ],
            "missing_projection_reasons": ["feature_matrix_load_failed"],
        }


def _compute_projection_from_matrix(matrix_payload: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Compute a trajectory projection from loaded feature matrix arrays.

    Inputs:
        matrix_payload: Loaded matrix payload from _load_feature_matrix_arrays().
        settings: Run settings controlling method, components, and lag.
    Outputs:
        Projection method payload or fallback payload.
    """

    numpy_module = matrix_payload["numpy"]
    matrix = matrix_payload["matrix"]
    row_metadata = matrix_payload.get("row_metadata", [])
    components = max(1, int(settings.get("trajectory_projection_components", 2) or 2))
    clean_payload = _prepare_projection_matrix(numpy_module, matrix)
    if clean_payload.get("status") != "ready":
        return _fallback_projection_payload(
            str(clean_payload.get("status")),
            "Feature matrix has insufficient finite variance for projection.",
            details=clean_payload,
        )
    preferred_method = str(settings.get("trajectory_projection_method") or "auto").lower()
    method_order = _projection_method_order(preferred_method)
    blockers: list[dict[str, Any]] = []
    for method in method_order:
        if method == "tica":
            projection = _try_tica_projection(numpy_module, clean_payload["matrix"], row_metadata, settings, components)
        elif method == "umap":
            projection = _try_umap_projection(numpy_module, clean_payload["matrix"], row_metadata, settings, components)
        elif method == "pca":
            projection = _try_pca_projection(numpy_module, clean_payload["matrix"], row_metadata, settings, components)
        else:
            continue
        blockers.extend(projection.get("blockers", []))
        if projection.get("status") == "projected":
            projection["blockers"] = blockers
            projection["preprocessing"] = clean_payload.get("preprocessing", {})
            return projection
    fallback = _fallback_projection_payload(
        "no_projection_backend_succeeded",
        "No tICA/PCA/UMAP backend produced a projection.",
        blockers=blockers,
    )
    return fallback


def _prepare_projection_matrix(numpy_module: Any, matrix: Any) -> dict[str, Any]:
    """Clean feature matrix columns before projection.

    Inputs:
        numpy_module: Imported numpy module.
        matrix: Raw feature matrix.
    Outputs:
        Clean matrix payload with finite imputation and variance filtering.
    """

    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        return {"status": "insufficient_rows_or_features", "row_count": int(matrix.shape[0]) if matrix.ndim == 2 else 0}
    values = matrix.astype(float)
    finite_mask = numpy_module.isfinite(values)
    column_means = numpy_module.zeros(values.shape[1], dtype=float)
    for column_index in range(values.shape[1]):
        finite_values = values[finite_mask[:, column_index], column_index]
        column_means[column_index] = float(numpy_module.mean(finite_values)) if finite_values.size else 0.0
        values[~finite_mask[:, column_index], column_index] = column_means[column_index]
    variances = numpy_module.var(values, axis=0)
    variable_mask = variances > 1e-12
    if int(numpy_module.sum(variable_mask)) < 1:
        return {"status": "insufficient_finite_variance", "row_count": int(values.shape[0]), "variable_feature_count": 0}
    cleaned = values[:, variable_mask]
    centered = cleaned - numpy_module.mean(cleaned, axis=0)
    scale = numpy_module.std(centered, axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = centered / scale
    return {
        "status": "ready",
        "matrix": standardized,
        "preprocessing": {
            "raw_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "projected_feature_count": int(standardized.shape[1]),
            "dropped_constant_feature_count": int(values.shape[1] - standardized.shape[1]),
            "imputed_nonfinite_value_count": int(numpy_module.size(finite_mask) - numpy_module.sum(finite_mask)),
        },
    }


def _projection_method_order(preferred_method: str) -> list[str]:
    """Return projection method order from settings.

    Inputs:
        preferred_method: `auto`, `tica`, `pca`, or `umap`.
    Outputs:
        Ordered method names.
    """

    if preferred_method == "tica":
        return ["tica", "pca"]
    if preferred_method == "pca":
        return ["pca"]
    if preferred_method == "umap":
        return ["umap", "pca"]
    return ["tica", "pca", "umap"]


def _try_tica_projection(
    numpy_module: Any,
    matrix: Any,
    row_metadata: list[dict[str, Any]],
    settings: dict[str, Any],
    components: int,
) -> dict[str, Any]:
    """Try a tICA projection using deeptime or pyemma.

    Inputs:
        numpy_module: Imported numpy module.
        matrix: Preprocessed feature matrix.
        row_metadata: Per-frame metadata.
        settings: Projection settings.
        components: Requested component count.
    Outputs:
        Projected payload or dependency/sampling blocker.
    """

    lag_frames = max(1, int(settings.get("trajectory_tica_lag_frames", 5) or 5))
    if matrix.shape[0] <= lag_frames + 1:
        return {
            "status": "blocked",
            "blockers": [
                make_blocker(
                    "insufficient_sampling",
                    "tICA requires more feature frames than lag time plus one.",
                    details={"row_count": int(matrix.shape[0]), "lag_frames": lag_frames},
                )
            ],
            "missing_projection_reasons": ["tica_insufficient_sampling"],
        }
    max_components = max(1, min(int(components), int(matrix.shape[1]), int(matrix.shape[0] - lag_frames - 1)))
    if importlib.util.find_spec("deeptime") is not None:
        return _run_deeptime_tica(numpy_module, matrix, row_metadata, settings, lag_frames, max_components)
    if importlib.util.find_spec("pyemma") is not None:
        return _run_pyemma_tica(numpy_module, matrix, row_metadata, settings, lag_frames, max_components)
    return {
        "status": "dependency_blocked",
        "blockers": [
            make_blocker(
                "dependency_blocked",
                "deeptime or pyemma is required for true tICA; falling back to PCA when available.",
                details={"method": "tica"},
            )
        ],
        "missing_projection_reasons": ["tica_dependency_unavailable"],
    }


def _run_deeptime_tica(
    numpy_module: Any,
    matrix: Any,
    row_metadata: list[dict[str, Any]],
    settings: dict[str, Any],
    lag_frames: int,
    components: int,
) -> dict[str, Any]:
    """Run tICA through deeptime.

    Inputs:
        numpy_module: Imported numpy module.
        matrix: Preprocessed feature matrix.
        row_metadata: Per-frame metadata.
        settings: Projection settings.
        lag_frames: tICA lag in frames.
        components: Component count.
    Outputs:
        tICA projection payload or blocker.
    """

    try:
        tica_module = importlib.import_module("deeptime.decomposition")
        estimator = tica_module.TICA(lagtime=lag_frames, dim=components)
        model = estimator.fit(matrix).fetch_model()
        projection = model.transform(matrix)
        eigenvalues = [float(value) for value in numpy_module.asarray(getattr(model, "singular_values", []))[:components]]
        return _projection_success_payload(
            numpy_module,
            "tica",
            "deeptime",
            projection,
            row_metadata,
            settings,
            lag_frames=lag_frames,
            kinetic_score=_kinetic_score_from_values(eigenvalues),
            components_payload=_component_payload("tica", eigenvalues),
        )
    except Exception as exc:
        return {
            "status": "blocked",
            "blockers": [make_blocker("dependency_blocked", f"deeptime tICA failed: {type(exc).__name__}: {exc}")],
            "missing_projection_reasons": ["deeptime_tica_failed"],
        }


def _run_pyemma_tica(
    numpy_module: Any,
    matrix: Any,
    row_metadata: list[dict[str, Any]],
    settings: dict[str, Any],
    lag_frames: int,
    components: int,
) -> dict[str, Any]:
    """Run tICA through pyemma.

    Inputs:
        numpy_module: Imported numpy module.
        matrix: Preprocessed feature matrix.
        row_metadata: Per-frame metadata.
        settings: Projection settings.
        lag_frames: tICA lag in frames.
        components: Component count.
    Outputs:
        tICA projection payload or blocker.
    """

    try:
        coordinates_module = importlib.import_module("pyemma.coordinates")
        estimator = coordinates_module.tica(data=matrix, lag=lag_frames, dim=components)
        projection = estimator.get_output()[0]
        eigenvalues = [float(value) for value in numpy_module.asarray(getattr(estimator, "eigenvalues", []))[:components]]
        return _projection_success_payload(
            numpy_module,
            "tica",
            "pyemma",
            projection,
            row_metadata,
            settings,
            lag_frames=lag_frames,
            kinetic_score=_kinetic_score_from_values(eigenvalues),
            components_payload=_component_payload("tica", eigenvalues),
        )
    except Exception as exc:
        return {
            "status": "blocked",
            "blockers": [make_blocker("dependency_blocked", f"pyemma tICA failed: {type(exc).__name__}: {exc}")],
            "missing_projection_reasons": ["pyemma_tica_failed"],
        }


def _try_pca_projection(
    numpy_module: Any,
    matrix: Any,
    row_metadata: list[dict[str, Any]],
    settings: dict[str, Any],
    components: int,
) -> dict[str, Any]:
    """Compute a PCA projection with numpy SVD.

    Inputs:
        numpy_module: Imported numpy module.
        matrix: Preprocessed feature matrix.
        row_metadata: Per-frame metadata.
        settings: Projection settings.
        components: Requested component count.
    Outputs:
        PCA projection payload or blocker.
    """

    try:
        max_components = max(1, min(int(components), int(matrix.shape[0] - 1), int(matrix.shape[1])))
        _, singular_values, vt = numpy_module.linalg.svd(matrix, full_matrices=False)
        projection = matrix @ vt[:max_components].T
        variances = singular_values**2
        total_variance = float(numpy_module.sum(variances)) if variances.size else 0.0
        explained = [
            float(value / total_variance) if total_variance > 0 else 0.0
            for value in variances[:max_components]
        ]
        return _projection_success_payload(
            numpy_module,
            "pca",
            "numpy_svd",
            projection,
            row_metadata,
            settings,
            lag_frames=None,
            kinetic_score=None,
            components_payload=_component_payload("pca", explained),
            explained_variance_ratio=explained,
        )
    except Exception as exc:
        return {
            "status": "blocked",
            "blockers": [make_blocker("dependency_blocked", f"numpy PCA projection failed: {type(exc).__name__}: {exc}")],
            "missing_projection_reasons": ["pca_failed"],
        }


def _try_umap_projection(
    numpy_module: Any,
    matrix: Any,
    row_metadata: list[dict[str, Any]],
    settings: dict[str, Any],
    components: int,
) -> dict[str, Any]:
    """Try a UMAP projection when umap-learn is available.

    Inputs:
        numpy_module: Imported numpy module.
        matrix: Preprocessed feature matrix.
        row_metadata: Per-frame metadata.
        settings: Projection settings.
        components: Requested component count.
    Outputs:
        UMAP projection payload or dependency blocker.
    """

    if importlib.util.find_spec("umap") is None:
        return {
            "status": "dependency_blocked",
            "blockers": [make_blocker("dependency_blocked", "umap-learn is not importable for UMAP projection.")],
            "missing_projection_reasons": ["umap_dependency_unavailable"],
        }
    try:
        umap_module = importlib.import_module("umap")
        max_components = max(1, min(int(components), int(matrix.shape[1]), int(matrix.shape[0] - 1)))
        neighbors = max(2, min(int(settings.get("trajectory_umap_neighbors", 15) or 15), int(matrix.shape[0] - 1)))
        reducer = umap_module.UMAP(n_components=max_components, n_neighbors=neighbors, random_state=int(settings.get("trajectory_umap_random_state", 17) or 17))
        projection = reducer.fit_transform(matrix)
        return _projection_success_payload(
            numpy_module,
            "umap",
            "umap-learn",
            projection,
            row_metadata,
            settings,
            lag_frames=None,
            kinetic_score=None,
            components_payload=[],
        )
    except Exception as exc:
        return {
            "status": "blocked",
            "blockers": [make_blocker("dependency_blocked", f"UMAP projection failed: {type(exc).__name__}: {exc}")],
            "missing_projection_reasons": ["umap_failed"],
        }


def _projection_success_payload(
    numpy_module: Any,
    method: str,
    backend: str,
    projection: Any,
    row_metadata: list[dict[str, Any]],
    settings: dict[str, Any],
    lag_frames: int | None,
    kinetic_score: float | None,
    components_payload: list[dict[str, Any]],
    explained_variance_ratio: list[float] | None = None,
) -> dict[str, Any]:
    """Build a successful projection payload from coordinates.

    Inputs:
        numpy_module: Imported numpy module.
        method: Projection method.
        backend: Backend implementation name.
        projection: Projection coordinate matrix.
        row_metadata: Per-frame metadata.
        settings: Projection settings.
        lag_frames: tICA lag in frames when applicable.
        kinetic_score: Optional kinetic score.
        components_payload: Component metadata.
        explained_variance_ratio: PCA variance ratio when applicable.
    Outputs:
        Method-specific payload for the public projection artifact.
    """

    coordinates = numpy_module.asarray(projection, dtype=float)
    if coordinates.ndim == 1:
        coordinates = coordinates.reshape((-1, 1))
    rows = _projection_rows(coordinates, row_metadata)
    time_step_ps = _median_projection_time_step(row_metadata)
    lag_time_ps = round(time_step_ps * lag_frames, 6) if lag_frames is not None and time_step_ps is not None else None
    return {
        "status": "projected",
        "method": method,
        "backend": backend,
        "projection_rows": rows,
        "lag_time_frames": lag_frames,
        "lag_time_ps": lag_time_ps,
        "kinetic_score": kinetic_score,
        "components": components_payload,
        "explained_variance_ratio": explained_variance_ratio or [],
        "projection_quality": _projection_quality(numpy_module, coordinates, row_metadata, method),
        "missing_projection_reasons": [],
        "blockers": [],
    }


def _projection_rows(coordinates: Any, row_metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build per-frame projection rows.

    Inputs:
        coordinates: Projection coordinate matrix.
        row_metadata: Per-frame metadata from feature extraction.
    Outputs:
        JSON-serializable projection rows linked to frame metadata.
    """

    rows: list[dict[str, Any]] = []
    for row_index, values in enumerate(coordinates.tolist()):
        metadata = row_metadata[row_index] if row_index < len(row_metadata) and isinstance(row_metadata[row_index], dict) else {}
        rows.append(
            {
                "row_index": row_index,
                "candidate_id": metadata.get("candidate_id"),
                "md_job_id": metadata.get("md_job_id"),
                "replicate_id": metadata.get("replicate_id"),
                "frame_index": metadata.get("frame_index"),
                "time_ps": metadata.get("time_ps"),
                "coordinates": [round(float(value), 8) for value in values],
                "feature_source": metadata.get("feature_source", TRUE_TRAJECTORY_ANALYSIS),
            }
        )
    return rows


def _projection_quality(numpy_module: Any, coordinates: Any, row_metadata: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """Summarize projection quality and sampling support.

    Inputs:
        numpy_module: Imported numpy module.
        coordinates: Projection coordinate matrix.
        row_metadata: Per-frame metadata.
        method: Projection method.
    Outputs:
        Quality summary used by downstream FES/MSM stages.
    """

    finite = bool(numpy_module.all(numpy_module.isfinite(coordinates)))
    row_count = int(coordinates.shape[0])
    job_count = len({str(item.get("md_job_id")) for item in row_metadata if isinstance(item, dict) and item.get("md_job_id")})
    candidate_count = len({str(item.get("candidate_id")) for item in row_metadata if isinstance(item, dict) and item.get("candidate_id")})
    spreads = numpy_module.std(coordinates, axis=0).tolist() if row_count else []
    quality_status = "usable_for_fes"
    if not finite:
        quality_status = "invalid_nonfinite_coordinates"
    elif row_count < 3:
        quality_status = "insufficient_rows_for_fes"
    elif method == "tica" and row_count < 10:
        quality_status = "low_sampling_for_tica"
    return {
        "quality_status": quality_status,
        "finite_coordinates": finite,
        "row_count": row_count,
        "component_count": int(coordinates.shape[1]) if coordinates.ndim == 2 else 0,
        "md_job_count": job_count,
        "candidate_count": candidate_count,
        "component_std": [round(float(value), 8) for value in spreads],
    }


def _component_payload(method: str, values: list[float]) -> list[dict[str, Any]]:
    """Build component metadata for tICA or PCA.

    Inputs:
        method: Projection method.
        values: Eigenvalues or explained-variance ratios.
    Outputs:
        Component metadata records.
    """

    value_key = "kinetic_eigenvalue" if method == "tica" else "explained_variance_ratio"
    return [
        {
            "component_index": index,
            value_key: round(float(value), 8),
        }
        for index, value in enumerate(values)
    ]


def _kinetic_score_from_values(values: list[float]) -> float | None:
    """Compute a compact kinetic score from tICA eigenvalues.

    Inputs:
        values: tICA eigenvalue-like values.
    Outputs:
        Mean absolute finite value or None when unavailable.
    """

    finite_values = [abs(float(value)) for value in values if math.isfinite(float(value))]
    if not finite_values:
        return None
    return round(sum(finite_values) / len(finite_values), 8)


def _median_projection_time_step(row_metadata: list[dict[str, Any]]) -> float | None:
    """Estimate median frame interval from projection row metadata.

    Inputs:
        row_metadata: Per-frame metadata.
    Outputs:
        Median positive time step in ps, or None when unavailable.
    """

    times_by_job: dict[str, list[float]] = {}
    for item in row_metadata:
        if not isinstance(item, dict) or item.get("time_ps") is None:
            continue
        times_by_job.setdefault(str(item.get("md_job_id") or "unknown"), []).append(float(item["time_ps"]))
    steps: list[float] = []
    for times in times_by_job.values():
        ordered = sorted(times)
        steps.extend(ordered[index + 1] - ordered[index] for index in range(len(ordered) - 1) if ordered[index + 1] > ordered[index])
    if not steps:
        return None
    steps = sorted(steps)
    return float(steps[len(steps) // 2])


def _fallback_projection_payload(
    reason: str,
    message: str,
    details: dict[str, Any] | None = None,
    blockers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a safe fallback projection payload.

    Inputs:
        reason: Machine-readable fallback reason.
        message: Human-readable blocker message.
        details: Optional structured details.
        blockers: Optional pre-existing blockers.
    Outputs:
        Method payload that cannot be labeled true tICA or trajectory evidence.
    """

    fallback_blockers = list(blockers or [])
    fallback_blockers.append(make_blocker("insufficient_sampling", message, details=details or {"reason": reason}))
    return {
        "status": "fallback",
        "method": "fallback",
        "backend": None,
        "projection_rows": [],
        "lag_time_frames": None,
        "lag_time_ps": None,
        "kinetic_score": None,
        "components": [],
        "explained_variance_ratio": [],
        "projection_quality": {"quality_status": "fallback_not_true_projection", "row_count": 0},
        "missing_projection_reasons": [reason],
        "blockers": fallback_blockers,
    }


def _projection_artifact_name(method: str) -> str:
    """Return the projection artifact filename for a method.

    Inputs:
        method: Projection method.
    Outputs:
        Projection artifact filename.
    """

    if method == "tica":
        return "tica_projection.json"
    if method == "umap":
        return "umap_projection.json"
    return "pca_projection.json"


def build_trajectory_fes_summary(
    run_dir: Path,
    iteration: int,
    feature_payload: dict[str, Any] | None = None,
    projection_payload: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    reporter: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Build a trajectory-derived FES/FEL summary from projection artifacts.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        feature_payload: Optional parsed trajectory feature matrix payload.
        projection_payload: Optional parsed projection payload.
        settings: Optional run settings controlling binning and temperature.
        reporter: Optional progress reporter for terminal/status heartbeat.
    Outputs:
        FES summary with basin assignments, support metrics, blockers,
        truthfulness guard, and artifact paths.
    """

    settings = settings or {}
    manifest = _load_manifest(run_dir, iteration)
    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    _emit_progress(reporter, "fes", "started trajectory-derived FES derivation", 0.0)
    started = time.monotonic()
    feature_payload = feature_payload or _load_feature_matrix_payload(run_dir, iteration, manifest)
    projection_payload = projection_payload or _load_projection_payload(run_dir, iteration, manifest)
    matrix_payload = _load_feature_matrix_arrays(run_dir, feature_payload)
    blockers: list[dict[str, Any]] = list(projection_payload.get("blockers", []))
    blockers.extend(matrix_payload.get("blockers", []))
    method_payload: dict[str, Any]
    if not _projection_payload_has_true_trajectory_rows(projection_payload):
        method_payload = _fes_fallback_payload(
            "projection_not_true_or_missing_rows",
            "Projection payload does not contain true trajectory rows with basin-supporting occupancy.",
            blockers=blockers,
        )
    elif matrix_payload.get("status") != "loaded":
        reason = str(matrix_payload.get("status") or "feature_matrix_load_failed")
        method_payload = _fes_fallback_payload(reason, "Feature matrix arrays could not be loaded for FES derivation.", blockers=blockers)
    else:
        method_payload = _compute_density_based_fes(
            matrix_payload,
            projection_payload,
            settings,
        )
        blockers.extend(method_payload.get("blockers", []))
    method = str(method_payload.get("method") or "fallback")
    report_name = "trajectory_fes.md"
    summary_path = output_dir / "fes_summary.json"
    report_path = output_dir / report_name
    label_source = TRUE_TRAJECTORY_ANALYSIS if method != "fallback" and method_payload.get("basin_count", 0) > 0 else DETERMINISTIC_PROXY_FALLBACK
    payload = {
        "schema_version": TRAJECTORY_FES_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "analysis_scope": "trajectory_density_based_fes",
        "fes_status": "fes_derived" if label_source == TRUE_TRAJECTORY_ANALYSIS else "fes_fallback",
        "method": method,
        "label_source": label_source,
        "must_not_mark_true_fes": label_source != TRUE_TRAJECTORY_ANALYSIS,
        "must_not_mark_true_trajectory_analysis": label_source != TRUE_TRAJECTORY_ANALYSIS,
        "truthfulness_guard": {
            "true_fes_requires_true_projection_rows": True,
            "fallback_must_not_be_labeled_true_fes": label_source != TRUE_TRAJECTORY_ANALYSIS,
            "projection_source_method": projection_payload.get("method"),
        },
        "temperature_k": method_payload.get("temperature_k"),
        "kT_kj_mol": method_payload.get("kT_kj_mol"),
        "projection_source": {
            "method": projection_payload.get("method"),
            "label_source": projection_payload.get("label_source"),
            "projection_row_count": int(projection_payload.get("row_count", 0) or 0),
            "paths": projection_payload.get("paths", {}),
        },
        "energy_source": method_payload.get("energy_source", {}),
        "grid": method_payload.get("grid", {}),
        "sampling_support": method_payload.get("sampling_support", {}),
        "barrier_proxy_kj_mol": method_payload.get("barrier_proxy_kj_mol"),
        "basin_count": method_payload.get("basin_count", 0),
        "near_minimum_basin_ids": method_payload.get("near_minimum_basin_ids", []),
        "near_minimum_frame_indices": method_payload.get("near_minimum_frame_indices", []),
        "basins": method_payload.get("basins", []),
        "basin_assignments": method_payload.get("basin_assignments", []),
        "missing_fes_reasons": sorted(set(blocker_reason for blocker_reason in method_payload.get("missing_fes_reasons", []) + _blocker_reasons(blockers))),
        "blockers": blockers,
        "paths": {
            "fes_summary_json": str(summary_path.relative_to(run_dir)),
            "fes_report": str(report_path.relative_to(run_dir)),
        },
        "settings": {
            "trajectory_fes_bins": int(settings.get("trajectory_fes_bins", 0) or 0),
            "trajectory_fes_temperature_k": float(settings.get("trajectory_fes_temperature_k", 300.0) or 300.0),
            "trajectory_fes_near_minimum_threshold_kj_mol": float(settings.get("trajectory_fes_near_minimum_threshold_kj_mol", 1.0) or 1.0),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_fes_summary_report(payload), encoding="utf-8")
    _emit_progress(
        reporter,
        "fes",
        f"finished trajectory-derived FES derivation method={method} basins={payload.get('basin_count', 0)}",
        time.monotonic() - started,
        eta_status="not_applicable",
    )
    return payload


def validate_fes_summary_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a trajectory-derived FES summary payload.

    Inputs:
        payload: Parsed FES summary payload.
    Outputs:
        Validation report with schema errors, warnings, and summary counts.
    """

    errors: list[str] = []
    warnings: list[str] = []
    method = str(payload.get("method") or "")
    if payload.get("schema_version") != TRAJECTORY_FES_SCHEMA_VERSION:
        errors.append("invalid_or_missing_fes_schema_version")
    if method not in {"density_occupancy", "fallback"}:
        errors.append(f"invalid_fes_method:{method}")
    if payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and method == "fallback":
        errors.append("fallback_fes_labeled_true_trajectory_analysis")
    if payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and int(payload.get("basin_count", 0) or 0) <= 0:
        errors.append("true_fes_without_basins")
    if len(payload.get("basin_assignments", [])) != int(payload.get("projection_source", {}).get("projection_row_count", 0) or 0):
        warnings.append("basin_assignment_count_does_not_match_projection_rows")
    if payload.get("method") == "density_occupancy" and not payload.get("sampling_support", {}).get("occupied_basin_count"):
        errors.append("fes_density_method_without_occupied_basins")
    if payload.get("label_source") == DETERMINISTIC_PROXY_FALLBACK and not payload.get("must_not_mark_true_fes", True):
        errors.append("proxy_fes_can_be_mislabeled_true")
    return {
        "schema_version": "trajectory-fes-summary-validation-v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "method": method,
        "basin_count": int(payload.get("basin_count", 0) or 0),
        "label_source": payload.get("label_source"),
    }


def render_fes_summary_report(payload: dict[str, Any]) -> str:
    """Render a Markdown report for trajectory-derived FES/FEL labels.

    Inputs:
        payload: FES summary payload.
    Outputs:
        Markdown report text.
    """

    support = payload.get("sampling_support", {})
    lines = [
        f"# Trajectory FES Summary Iteration {payload.get('iteration')}",
        "",
        f"- Schema: `{payload.get('schema_version')}`",
        f"- FES status: `{payload.get('fes_status')}`",
        f"- Method: `{payload.get('method')}`",
        f"- Label source: `{payload.get('label_source')}`",
        f"- Temperature K: `{payload.get('temperature_k')}`",
        f"- kT kJ/mol: `{payload.get('kT_kj_mol')}`",
        f"- Basin count: `{payload.get('basin_count')}`",
        f"- Barrier proxy kJ/mol: `{payload.get('barrier_proxy_kj_mol')}`",
        f"- Occupied basins: `{support.get('occupied_basin_count')}`",
        f"- Largest basin support: `{support.get('largest_basin_fraction')}`",
        "",
        "## Near Minimum Basins",
        "",
    ]
    near_minimum = payload.get("near_minimum_basin_ids", [])
    lines.extend(f"- `{item}`" for item in near_minimum) if near_minimum else lines.append("- None.")
    lines.extend(["", "## Basins", ""])
    basins = payload.get("basins", [])
    if basins:
        for basin in basins:
            lines.append(
                f"- `{basin.get('basin_id')}` support=`{basin.get('occupancy_fraction')}` "
                f"free_energy=`{basin.get('free_energy_kj_mol')}` near_minimum=`{basin.get('near_minimum')}`"
            )
    else:
        lines.append("- No basins were derived.")
    lines.extend(["", "## Missing FES Reasons", ""])
    reasons = payload.get("missing_fes_reasons", [])
    lines.extend(f"- {item}" for item in reasons) if reasons else lines.append("- None.")
    lines.extend(["", "## Blockers", ""])
    blockers = payload.get("blockers", [])
    if blockers:
        for blocker in blockers:
            if isinstance(blocker, dict):
                lines.append(f"- `{blocker.get('blocker_class')}`: {blocker.get('message')}")
            else:
                lines.append(f"- {blocker}")
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def build_trajectory_msm_summary(
    run_dir: Path,
    iteration: int,
    feature_payload: dict[str, Any] | None = None,
    projection_payload: dict[str, Any] | None = None,
    fes_payload: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    reporter: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Build a trajectory-derived MSM and state-label summary.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        feature_payload: Optional parsed trajectory feature matrix payload.
        projection_payload: Optional parsed projection payload.
        fes_payload: Optional parsed FES payload.
        settings: Optional run settings controlling MSM lag and thresholds.
        reporter: Optional progress reporter for terminal/status heartbeat.
    Outputs:
        MSM summary with transition counts, state occupancy, transition
        candidates, state-label artifacts, blockers, and artifact paths.
    """

    settings = settings or {}
    manifest = _load_manifest(run_dir, iteration)
    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "msm_summary.json"
    report_path = output_dir / "trajectory_msm.md"
    state_labels_path = output_dir / "trajectory_state_labels.jsonl"
    _emit_progress(reporter, "msm", "started trajectory-derived MSM derivation", 0.0)
    started = time.monotonic()
    feature_payload = feature_payload or _load_feature_matrix_payload(run_dir, iteration, manifest)
    projection_payload = projection_payload or _load_projection_payload(run_dir, iteration, manifest)
    fes_payload = fes_payload or _load_fes_summary_payload(run_dir, iteration, manifest)
    matrix_payload = _load_feature_matrix_arrays(run_dir, feature_payload)

    blockers: list[dict[str, Any]] = list(projection_payload.get("blockers", []))
    blockers.extend(fes_payload.get("blockers", []))
    blockers.extend(matrix_payload.get("blockers", []))

    state_label_records: list[dict[str, Any]] = []
    method_payload: dict[str, Any]
    true_state_source_available = _projection_payload_has_true_trajectory_rows(projection_payload) and _fes_summary_has_true_trajectory_rows(fes_payload)
    if not true_state_source_available:
        method_payload = _msm_fallback_payload(
            "missing_true_projection_or_fes_rows",
            "MSM derivation requires true trajectory projection rows and FES basin assignments.",
            blockers=blockers,
        )
    elif matrix_payload.get("status") != "loaded":
        reason = str(matrix_payload.get("status") or "feature_matrix_load_failed")
        method_payload = _msm_fallback_payload(
            reason,
            "Feature matrix arrays could not be loaded for MSM derivation.",
            blockers=blockers,
        )
    else:
        method_payload = _compute_transition_msm(
            matrix_payload,
            projection_payload,
            fes_payload,
            settings,
            {
                "feature_matrix_json": feature_payload.get("paths", {}).get("feature_matrix_json"),
                "feature_matrix_npz": feature_payload.get("paths", {}).get("feature_matrix_npz"),
                "projection_json": projection_payload.get("paths", {}).get("projection_json"),
                "projection_report": projection_payload.get("paths", {}).get("projection_report"),
                "fes_summary_json": fes_payload.get("paths", {}).get("fes_summary_json"),
                "fes_report": fes_payload.get("paths", {}).get("fes_report"),
                "msm_summary_json": str(summary_path.relative_to(run_dir)),
                "msm_report": str(report_path.relative_to(run_dir)),
                "state_labels_jsonl": str(state_labels_path.relative_to(run_dir)),
            },
        )
        blockers.extend(method_payload.get("blockers", []))
        state_label_records = method_payload.pop("state_label_records", [])
    if not state_label_records and true_state_source_available and matrix_payload.get("status") == "loaded":
        state_label_records = _build_state_label_records(
            matrix_payload,
            projection_payload,
            fes_payload,
            method_payload,
            settings,
            {
                "feature_matrix_json": feature_payload.get("paths", {}).get("feature_matrix_json"),
                "feature_matrix_npz": feature_payload.get("paths", {}).get("feature_matrix_npz"),
                "projection_json": projection_payload.get("paths", {}).get("projection_json"),
                "projection_report": projection_payload.get("paths", {}).get("projection_report"),
                "fes_summary_json": fes_payload.get("paths", {}).get("fes_summary_json"),
                "fes_report": fes_payload.get("paths", {}).get("fes_report"),
                "msm_summary_json": str(summary_path.relative_to(run_dir)),
                "msm_report": str(report_path.relative_to(run_dir)),
                "state_labels_jsonl": str(state_labels_path.relative_to(run_dir)),
            },
        )

    method = str(method_payload.get("method") or "fallback")
    msm_status = str(method_payload.get("msm_status") or "msm_fallback")
    label_source = TRUE_TRAJECTORY_ANALYSIS if true_state_source_available and state_label_records else DETERMINISTIC_PROXY_FALLBACK
    payload = {
        "schema_version": TRAJECTORY_MSM_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "analysis_scope": "trajectory_lagged_transition_msm",
        "msm_status": msm_status,
        "method": method,
        "label_source": label_source,
        "must_not_mark_true_msm": msm_status != "msm_derived",
        "must_not_mark_true_trajectory_analysis": label_source != TRUE_TRAJECTORY_ANALYSIS,
        "truthfulness_guard": {
            "true_msm_requires_true_state_sequences": True,
            "fallback_must_not_be_labeled_true_msm": msm_status != "msm_derived",
            "insufficient_sampling_requires_blocker": msm_status == "msm_insufficient_sampling",
            "projection_source_method": projection_payload.get("method"),
            "fes_source_method": fes_payload.get("method"),
        },
        "lag_frames": method_payload.get("lag_frames"),
        "lag_time_ps": method_payload.get("lag_time_ps"),
        "state_source": {
            "projection_method": projection_payload.get("method"),
            "projection_label_source": projection_payload.get("label_source"),
            "fes_method": fes_payload.get("method"),
            "fes_label_source": fes_payload.get("label_source"),
        },
        "state_order": method_payload.get("state_order", []),
        "state_occupancy": method_payload.get("state_occupancy", []),
        "transition_count_matrix": method_payload.get("transition_count_matrix", []),
        "transition_probability_matrix": method_payload.get("transition_probability_matrix", []),
        "transition_counts": method_payload.get("transition_counts", []),
        "transition_candidates": method_payload.get("transition_candidates", []),
        "transition_count": int(method_payload.get("transition_count", 0) or 0),
        "interstate_transition_count": int(method_payload.get("interstate_transition_count", 0) or 0),
        "state_count": int(method_payload.get("state_count", 0) or 0),
        "occupied_state_count": int(method_payload.get("occupied_state_count", 0) or 0),
        "sequence_count": int(method_payload.get("sequence_count", 0) or 0),
        "state_label_count": int(len(state_label_records)),
        "implied_timescale_proxy_ps": method_payload.get("implied_timescale_proxy_ps"),
        "transition_support": method_payload.get("transition_support", {}),
        "quality": method_payload.get("quality", {}),
        "blockers": blockers,
        "missing_msm_reasons": sorted(set(method_payload.get("missing_msm_reasons", []) + _blocker_reasons(blockers))),
        "paths": {
            "msm_summary_json": str(summary_path.relative_to(run_dir)),
            "msm_report": str(report_path.relative_to(run_dir)),
            "state_labels_jsonl": str(state_labels_path.relative_to(run_dir)),
        },
        "settings": {
            "trajectory_msm_lag_frames": int(settings.get("trajectory_msm_lag_frames", 0) or 0),
            "trajectory_msm_min_state_count": int(settings.get("trajectory_msm_min_state_count", 2) or 2),
            "trajectory_msm_min_transition_count": int(settings.get("trajectory_msm_min_transition_count", 1) or 1),
            "trajectory_msm_min_interstate_transition_count": int(settings.get("trajectory_msm_min_interstate_transition_count", 1) or 1),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_msm_summary_report(payload), encoding="utf-8")
    _write_jsonl(state_labels_path, state_label_records)
    _emit_progress(
        reporter,
        "msm",
        f"finished trajectory-derived MSM derivation status={msm_status} states={payload.get('state_count', 0)} transitions={payload.get('transition_count', 0)}",
        time.monotonic() - started,
        eta_status="not_applicable" if msm_status == "msm_derived" else "unknown",
    )
    return payload


def validate_msm_summary_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a trajectory-derived MSM summary payload.

    Inputs:
        payload: Parsed MSM summary payload.
    Outputs:
        Validation report with schema errors, warnings, and summary counts.
    """

    errors: list[str] = []
    warnings: list[str] = []
    method = str(payload.get("method") or "")
    msm_status = str(payload.get("msm_status") or "")
    if payload.get("schema_version") != TRAJECTORY_MSM_SCHEMA_VERSION:
        errors.append("invalid_or_missing_msm_schema_version")
    if method not in {"lagged_transition_counts", "fallback"}:
        errors.append(f"invalid_msm_method:{method}")
    if msm_status not in {"msm_derived", "msm_insufficient_sampling", "msm_fallback"}:
        errors.append(f"invalid_msm_status:{msm_status}")
    if payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and method == "fallback" and msm_status == "msm_fallback":
        errors.append("fallback_msm_labeled_true_trajectory_analysis")
    if msm_status == "msm_derived":
        if int(payload.get("state_count", 0) or 0) < 2:
            errors.append("derived_msm_without_multiple_states")
        if int(payload.get("interstate_transition_count", 0) or 0) <= 0:
            errors.append("derived_msm_without_interstate_transitions")
    if msm_status == "msm_insufficient_sampling" and not payload.get("blockers"):
        errors.append("insufficient_msm_without_blocker")
    if payload.get("label_source") == DETERMINISTIC_PROXY_FALLBACK and not payload.get("must_not_mark_true_msm", True):
        errors.append("proxy_msm_can_be_mislabeled_true")
    if len(payload.get("state_order", [])) != int(payload.get("occupied_state_count", 0) or 0):
        warnings.append("state_order_count_does_not_match_occupied_state_count")
    if len(payload.get("state_label_records", [])) and int(payload.get("state_label_count", 0) or 0) != len(payload.get("state_label_records", [])):
        warnings.append("state_label_record_count_mismatch")
    return {
        "schema_version": "trajectory-msm-summary-validation-v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "method": method,
        "msm_status": msm_status,
        "state_count": int(payload.get("state_count", 0) or 0),
        "transition_count": int(payload.get("transition_count", 0) or 0),
        "label_source": payload.get("label_source"),
    }


def execute_trajectory_analysis_schedule(
    run_dir: Path,
    iteration: int,
    manifest: dict[str, Any],
    schedule: dict[str, Any],
    settings: dict[str, Any] | None = None,
    reporter: ProgressReporter | None = None,
) -> dict[str, Any]:
    """Execute the controlled trajectory-analysis substeps for a workflow stage.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        manifest: Trajectory-analysis contract manifest.
        schedule: Schedule generated by build_trajectory_analysis_schedule().
        settings: Optional run settings for feature/projection/FES/MSM behavior.
        reporter: Optional progress reporter for terminal/status heartbeat.
    Outputs:
        Execution summary payload with per-step validation and artifact paths.
    """

    settings = settings or {}
    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    execution_allowed = bool(schedule.get("execution_policy", {}).get("auto_execute_allowed"))
    started = time.monotonic()
    _emit_progress(
        reporter,
        "trajectory_execution",
        f"auto execution allowed={execution_allowed}",
        0.0,
        eta_status="unknown" if execution_allowed else "not_applicable",
    )
    if not execution_allowed:
        payload = _trajectory_execution_payload(
            iteration,
            "not_executed",
            schedule,
            [],
            started,
            "schedule_auto_execute_not_allowed",
        )
        _write_trajectory_execution_payload(run_dir, iteration, manifest, payload)
        return payload

    feature_payload: dict[str, Any] | None = None
    projection_payload: dict[str, Any] | None = None
    fes_payload: dict[str, Any] | None = None
    step_records: list[dict[str, Any]] = []
    failed_reason: str | None = None
    step_specs = [
        ("extract-features", "feature_status", extract_frame_level_features, validate_feature_matrix_payload),
        ("project-dynamics", "projection_status", build_low_dimensional_projection, validate_projection_payload),
        ("derive-fes", "fes_status", build_trajectory_fes_summary, validate_fes_summary_payload),
        ("derive-msm", "msm_status", build_trajectory_msm_summary, validate_msm_summary_payload),
    ]
    for step_index, (mode, status_key, runner, validator) in enumerate(step_specs, start=1):
        _emit_progress(
            reporter,
            f"trajectory_{mode}",
            f"starting {mode} ({step_index}/{len(step_specs)})",
            time.monotonic() - started,
            eta_status="unknown",
        )
        with _InProcessHeartbeat(
            reporter,
            f"trajectory_{mode}",
            f"running {mode} ({step_index}/{len(step_specs)})",
            settings,
            started,
            details={"mode": mode, "step_index": step_index, "step_count": len(step_specs)},
        ):
            if mode == "extract-features":
                step_payload = runner(run_dir, iteration, manifest, settings, reporter)
                feature_payload = step_payload
            elif mode == "project-dynamics":
                step_payload = runner(run_dir, iteration, feature_payload, settings, reporter)
                projection_payload = step_payload
            elif mode == "derive-fes":
                step_payload = runner(run_dir, iteration, feature_payload, projection_payload, settings, reporter)
                fes_payload = step_payload
            else:
                step_payload = runner(run_dir, iteration, feature_payload, projection_payload, fes_payload, settings, reporter)
        validation = validator(step_payload)
        record = {
            "mode": mode,
            "status": step_payload.get(status_key),
            "label_source": step_payload.get("label_source"),
            "validation": validation,
            "paths": _collect_payload_paths(step_payload),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        step_records.append(record)
        if not validation.get("valid"):
            failed_reason = f"{mode}_validation_failed"
            _emit_progress(
                reporter,
                f"trajectory_{mode}",
                f"stopping trajectory analysis because {failed_reason}",
                time.monotonic() - started,
                eta_status="not_applicable",
            )
            break

    execution_status = _trajectory_execution_status(step_records, failed_reason)
    payload = _trajectory_execution_payload(iteration, execution_status, schedule, step_records, started, failed_reason)
    _write_trajectory_execution_payload(run_dir, iteration, manifest, payload)
    _emit_progress(
        reporter,
        "trajectory_execution",
        f"finished trajectory-analysis execution status={execution_status}",
        time.monotonic() - started,
        eta_status="not_applicable",
    )
    return payload


def _trajectory_execution_payload(
    iteration: int,
    execution_status: str,
    schedule: dict[str, Any],
    step_records: list[dict[str, Any]],
    started: float,
    failed_reason: str | None,
) -> dict[str, Any]:
    """Build a trajectory-analysis execution summary payload.

    Inputs:
        iteration: Active workflow iteration.
        execution_status: Final execution status string.
        schedule: Schedule used as the execution gate.
        step_records: Per-step execution and validation records.
        started: Monotonic start time for elapsed reporting.
        failed_reason: Optional machine-readable blocker.
    Outputs:
        Serializable execution summary payload.
    """

    label_sources = [str(record.get("label_source")) for record in step_records if record.get("label_source")]
    output_paths = sorted({path for record in step_records for path in record.get("paths", [])})
    return {
        "schema_version": TRAJECTORY_ANALYSIS_EXECUTION_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "execution_status": execution_status,
        "schedule_status": schedule.get("schedule_status"),
        "decision_status": schedule.get("decision_status"),
        "auto_execute_allowed": bool(schedule.get("execution_policy", {}).get("auto_execute_allowed")),
        "failed_reason": failed_reason,
        "step_count": len(step_records),
        "steps": step_records,
        "label_sources": sorted(set(label_sources)),
        "true_trajectory_step_count": sum(1 for source in label_sources if source == TRUE_TRAJECTORY_ANALYSIS),
        "truthfulness_guard": {
            "proxy_fallback_must_not_be_labeled_true": True,
            "execution_summary_does_not_imply_true_labels": TRUE_TRAJECTORY_ANALYSIS not in label_sources,
        },
        "paths": {
            "execution_summary_json": f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_execution.json",
            "execution_report": f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_execution.md",
            "outputs": output_paths,
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }


def _trajectory_execution_status(step_records: list[dict[str, Any]], failed_reason: str | None) -> str:
    """Classify trajectory-analysis execution status.

    Inputs:
        step_records: Per-step execution and validation records.
        failed_reason: Optional validation failure reason.
    Outputs:
        Machine-readable execution status.
    """

    if failed_reason:
        return "execution_failed"
    if len(step_records) < 4:
        return "execution_incomplete"
    if all(record.get("label_source") == TRUE_TRAJECTORY_ANALYSIS for record in step_records):
        return "executed_true_analysis"
    if any(record.get("label_source") == TRUE_TRAJECTORY_ANALYSIS for record in step_records):
        return "executed_partial_true_analysis"
    return "executed_proxy_fallback"


def _write_trajectory_execution_payload(
    run_dir: Path,
    iteration: int,
    manifest: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    """Write trajectory-analysis execution JSON and Markdown artifacts.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        manifest: Trajectory-analysis manifest used to locate output dir.
        payload: Execution summary payload.
    Outputs:
        None.
    """

    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "trajectory_analysis_execution.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "trajectory_analysis_execution.md").write_text(render_trajectory_execution_report(payload), encoding="utf-8")


def render_trajectory_execution_report(payload: dict[str, Any]) -> str:
    """Render a trajectory-analysis execution summary report.

    Inputs:
        payload: Execution summary payload.
    Outputs:
        Markdown report text.
    """

    lines = [
        f"# Trajectory Analysis Execution Iteration {payload.get('iteration')}",
        "",
        f"- Schema: `{payload.get('schema_version')}`",
        f"- Execution status: `{payload.get('execution_status')}`",
        f"- Schedule status: `{payload.get('schedule_status')}`",
        f"- Decision status: `{payload.get('decision_status')}`",
        f"- Auto execute allowed: `{payload.get('auto_execute_allowed')}`",
        f"- True trajectory step count: `{payload.get('true_trajectory_step_count')}`",
        f"- Failed reason: `{payload.get('failed_reason')}`",
        "",
        "## Steps",
        "",
    ]
    steps = payload.get("steps", [])
    if steps:
        for step in steps:
            lines.append(
                f"- `{step.get('mode')}` status=`{step.get('status')}` "
                f"label_source=`{step.get('label_source')}` valid=`{step.get('validation', {}).get('valid')}`"
            )
    else:
        lines.append("- No execution steps ran.")
    lines.extend(["", "## Output Paths", ""])
    outputs = payload.get("paths", {}).get("outputs", [])
    lines.extend(f"- `{path}`" for path in outputs) if outputs else lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def _collect_payload_paths(payload: dict[str, Any]) -> list[str]:
    """Collect run-relative artifact paths from a stage payload.

    Inputs:
        payload: Feature/projection/FES/MSM payload containing a `paths` map.
    Outputs:
        Sorted list of string artifact paths.
    """

    collected: list[str] = []
    for value in payload.get("paths", {}).values():
        if isinstance(value, str) and value:
            collected.append(value)
        elif isinstance(value, list):
            collected.extend(str(item) for item in value if item)
    return sorted(set(collected))


def render_msm_summary_report(payload: dict[str, Any]) -> str:
    """Render a Markdown report for trajectory-derived MSM evidence.

    Inputs:
        payload: MSM summary payload.
    Outputs:
        Markdown report text.
    """

    support = payload.get("transition_support", {})
    lines = [
        f"# Trajectory MSM Summary Iteration {payload.get('iteration')}",
        "",
        f"- Schema: `{payload.get('schema_version')}`",
        f"- MSM status: `{payload.get('msm_status')}`",
        f"- Method: `{payload.get('method')}`",
        f"- Label source: `{payload.get('label_source')}`",
        f"- Lag frames: `{payload.get('lag_frames')}`",
        f"- Lag time ps: `{payload.get('lag_time_ps')}`",
        f"- State count: `{payload.get('state_count')}`",
        f"- Transition count: `{payload.get('transition_count')}`",
        f"- Interstate transition count: `{payload.get('interstate_transition_count')}`",
        f"- Implied timescale proxy ps: `{payload.get('implied_timescale_proxy_ps')}`",
        f"- Confidence: `{payload.get('quality', {}).get('confidence')}`",
        "",
        "## State Occupancy",
        "",
    ]
    state_occupancy = payload.get("state_occupancy", [])
    if state_occupancy:
        for state in state_occupancy:
            lines.append(
                f"- `{state.get('state_id')}` occupancy=`{state.get('occupancy_fraction')}` "
                f"frame_count=`{state.get('frame_count')}` near_minimum=`{state.get('near_minimum')}`"
            )
    else:
        lines.append("- No state occupancy was derived.")
    lines.extend(["", "## Transition Candidates", ""])
    transition_candidates = payload.get("transition_candidates", [])
    if transition_candidates:
        for candidate in transition_candidates:
            lines.append(
                f"- `{candidate.get('from_state_id')}` -> `{candidate.get('to_state_id')}` "
                f"count=`{candidate.get('count')}` support=`{candidate.get('support_fraction')}` "
                f"jobs=`{candidate.get('job_support_count')}`"
            )
    else:
        lines.append("- No interstate transition candidates were identified.")
    lines.extend(["", "## Transition Support", ""])
    lines.append(f"- Total transitions: `{support.get('transition_count')}`")
    lines.append(f"- Transition density: `{support.get('transition_density')}`")
    lines.append(f"- Multi-job state fraction: `{support.get('multi_job_state_fraction')}`")
    lines.append(f"- Multi-job transition fraction: `{support.get('multi_job_transition_fraction')}`")
    lines.extend(["", "## Missing MSM Reasons", ""])
    reasons = payload.get("missing_msm_reasons", [])
    lines.extend(f"- {item}" for item in reasons) if reasons else lines.append("- None.")
    lines.extend(["", "## Blockers", ""])
    blockers = payload.get("blockers", [])
    if blockers:
        for blocker in blockers:
            if isinstance(blocker, dict):
                lines.append(f"- `{blocker.get('blocker_class')}`: {blocker.get('message')}")
            else:
                lines.append(f"- {blocker}")
    else:
        lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


def _load_projection_payload(run_dir: Path, iteration: int, manifest: dict[str, Any]) -> dict[str, Any]:
    """Load the projection payload for an iteration from on-disk artifacts.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        manifest: Trajectory-analysis manifest used to locate artifacts.
    Outputs:
        Parsed projection payload or a blocker-style placeholder payload.
    """

    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    for candidate_name in ("tica_projection.json", "pca_projection.json", "umap_projection.json"):
        candidate_path = output_dir / candidate_name
        if candidate_path.exists():
            return json.loads(candidate_path.read_text(encoding="utf-8"))
    return {
        "status": "missing_projection",
        "method": "fallback",
        "label_source": DETERMINISTIC_PROXY_FALLBACK,
        "projection_rows": [],
        "row_count": 0,
        "blockers": [
            make_blocker(
                "missing_trajectory",
                "No trajectory projection artifact was available for FES derivation.",
                details={"output_dir": str(output_dir)},
            )
        ],
        "missing_projection_reasons": ["missing_projection_artifact"],
        "paths": {},
    }


def _load_fes_summary_payload(run_dir: Path, iteration: int, manifest: dict[str, Any]) -> dict[str, Any]:
    """Load the FES summary payload for an iteration.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        manifest: Trajectory-analysis manifest used to locate artifacts.
    Outputs:
        Parsed FES payload or a blocker-style placeholder payload.
    """

    output_dir = run_dir / _trajectory_output_dir(iteration, manifest)
    candidate_path = output_dir / "fes_summary.json"
    if candidate_path.exists():
        return json.loads(candidate_path.read_text(encoding="utf-8"))
    return {
        "status": "missing_fes_summary",
        "method": "fallback",
        "label_source": DETERMINISTIC_PROXY_FALLBACK,
        "basin_count": 0,
        "near_minimum_basin_ids": [],
        "near_minimum_frame_indices": [],
        "basins": [],
        "basin_assignments": [],
        "sampling_support": {},
        "blockers": [
            make_blocker(
                "missing_trajectory",
                "No trajectory FES summary was available for MSM derivation.",
                details={"output_dir": str(output_dir)},
            )
        ],
        "missing_fes_reasons": ["missing_fes_summary_artifact"],
        "paths": {},
    }


def _projection_payload_has_true_trajectory_rows(projection_payload: dict[str, Any]) -> bool:
    """Check whether a projection payload contains true trajectory rows.

    Inputs:
        projection_payload: Parsed projection payload.
    Outputs:
        True when the payload has a true trajectory source and rows.
    """

    return (
        projection_payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS
        and str(projection_payload.get("method") or "") != "fallback"
        and int(projection_payload.get("row_count", 0) or 0) > 0
        and len(projection_payload.get("projection_rows", [])) > 0
    )


def _fes_summary_has_true_trajectory_rows(fes_payload: dict[str, Any]) -> bool:
    """Check whether an FES summary contains true trajectory-derived basins.

    Inputs:
        fes_payload: Parsed FES payload.
    Outputs:
        True when the payload has true trajectory source and basin assignments.
    """

    return (
        fes_payload.get("label_source") == TRUE_TRAJECTORY_ANALYSIS
        and str(fes_payload.get("method") or "") != "fallback"
        and int(fes_payload.get("basin_count", 0) or 0) > 0
        and len(fes_payload.get("basin_assignments", [])) > 0
    )


def _compute_transition_msm(
    matrix_payload: dict[str, Any],
    projection_payload: dict[str, Any],
    fes_payload: dict[str, Any],
    settings: dict[str, Any],
    artifact_paths: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a lagged-transition MSM from true state assignments.

    Inputs:
        matrix_payload: Loaded feature-matrix arrays and metadata.
        projection_payload: Parsed projection payload with frame rows.
        fes_payload: Parsed FES payload with basin assignments.
        settings: Run settings controlling MSM lag and sampling thresholds.
    Outputs:
        MSM payload with state occupancy, transitions, and state-label records.
    """

    numpy_module = matrix_payload["numpy"]
    projection_rows = list(projection_payload.get("projection_rows", []))
    basin_assignments = list(fes_payload.get("basin_assignments", []))
    if len(projection_rows) != len(basin_assignments):
        return _msm_fallback_payload(
            "basin_assignment_mismatch",
            "Projection rows and FES basin assignments do not align for MSM derivation.",
            details={"projection_rows": len(projection_rows), "basin_assignments": len(basin_assignments)},
        )

    lag_frames = max(1, int(settings.get("trajectory_msm_lag_frames") or projection_payload.get("lag_time_frames") or 1))
    time_step_ps = _median_projection_time_step(matrix_payload.get("row_metadata", [])) or 0.0
    lag_time_ps = round(time_step_ps * lag_frames, 6) if time_step_ps > 0 else projection_payload.get("lag_time_ps")
    state_records = list(fes_payload.get("basins", []))
    state_order = [str(record.get("basin_id")) for record in state_records if record.get("basin_id")]
    matrix_size = len(state_order)
    transition_count_matrix = numpy_module.zeros((matrix_size, matrix_size), dtype=float)
    transition_job_support: dict[tuple[str, str], set[str]] = {}
    transition_candidate_support: dict[tuple[str, str], set[str]] = {}
    state_job_support: dict[str, set[str]] = {state_id: set() for state_id in state_order}
    state_candidate_support: dict[str, set[str]] = {state_id: set() for state_id in state_order}
    sequence_rows_by_job: dict[str, list[tuple[int, dict[str, Any], dict[str, Any]]]] = {}
    for row_index, (row, assignment) in enumerate(zip(projection_rows, basin_assignments)):
        sequence_rows_by_job.setdefault(str(row.get("md_job_id") or "unknown"), []).append((row_index, row, assignment))
    for job_rows in sequence_rows_by_job.values():
        job_rows.sort(
            key=lambda item: (
                float(item[1].get("time_ps", item[0]) or item[0]),
                int(item[1].get("frame_index", item[0]) or item[0]),
            )
        )

    sequence_count = 0
    total_possible_transitions = 0
    total_transitions = 0
    interstate_transition_count = 0
    for job_id, job_rows in sequence_rows_by_job.items():
        state_sequence: list[str] = []
        if len(job_rows) <= lag_frames:
            continue
        sequence_count += 1
        for _, row, assignment in job_rows:
            state_id = str(assignment.get("basin_id") or "")
            if state_id not in state_job_support:
                continue
            state_sequence.append(state_id)
            state_job_support[state_id].add(job_id)
            state_candidate_support[state_id].add(str(row.get("candidate_id") or "unknown"))
        if len(state_sequence) <= lag_frames:
            continue
        total_possible_transitions += max(0, len(state_sequence) - lag_frames)
        for transition_index in range(len(state_sequence) - lag_frames):
            from_state = state_sequence[transition_index]
            to_state = state_sequence[transition_index + lag_frames]
            if from_state not in state_order or to_state not in state_order:
                continue
            transition_count_matrix[state_order.index(from_state), state_order.index(to_state)] += 1.0
            total_transitions += 1
            transition_job_support.setdefault((from_state, to_state), set()).add(job_id)
            transition_candidate_support.setdefault((from_state, to_state), set()).add(
                str(job_rows[min(transition_index + lag_frames, len(job_rows) - 1)][1].get("candidate_id") or "unknown")
            )
            if from_state != to_state:
                interstate_transition_count += 1

    transition_counts = _transition_count_records(
        state_order,
        transition_count_matrix,
        transition_job_support,
        transition_candidate_support,
        total_transitions,
    )
    transition_probability_matrix = _normalize_transition_matrix(numpy_module, transition_count_matrix)
    transition_candidates = [
        item
        for item in sorted(
            transition_counts,
            key=lambda record: (-int(record["count"]), str(record["from_state_id"]), str(record["to_state_id"])),
        )
        if item["from_state_id"] != item["to_state_id"] and int(item["count"]) > 0
    ]
    transition_support = _transition_support_summary(
        state_order,
        state_records,
        transition_count_matrix,
        total_possible_transitions,
        total_transitions,
        interstate_transition_count,
        sequence_count,
        state_job_support,
        transition_job_support,
    )
    min_state_count = int(settings.get("trajectory_msm_min_state_count", 2) or 2)
    min_interstate_transition_count = int(settings.get("trajectory_msm_min_interstate_transition_count", 1) or 1)
    msm_status = "msm_derived" if matrix_size >= min_state_count and interstate_transition_count >= min_interstate_transition_count else "msm_insufficient_sampling"
    missing_msm_reasons = []
    blockers: list[dict[str, Any]] = []
    if msm_status != "msm_derived":
        if matrix_size < min_state_count:
            missing_msm_reasons.append("insufficient_occupied_state_count")
        if interstate_transition_count < min_interstate_transition_count:
            missing_msm_reasons.append("insufficient_transition_count")
        blockers.append(
            make_blocker(
                "insufficient_sampling",
                "MSM derivation requires multiple occupied states and at least one interstate transition.",
                details={
                    "occupied_state_count": matrix_size,
                    "interstate_transition_count": interstate_transition_count,
                    "minimum_state_count": min_state_count,
                    "minimum_interstate_transition_count": min_interstate_transition_count,
                },
            )
        )
    quality = {
        "confidence": _msm_confidence(transition_support, interstate_transition_count, max(1, matrix_size), sequence_count),
        "sampling_support": round(
            min(
                1.0,
                transition_support["transition_density"] * 3.0
                + transition_support["multi_job_transition_fraction"] * 0.4
                + transition_support["multi_job_state_fraction"] * 0.3,
            ),
            4,
        ),
        "replicate_agreement": _replicate_agreement_fraction(state_job_support, sequence_count),
        "limitations": [] if msm_status == "msm_derived" else ["MSM was limited by state-count or transition-count support."],
        "blockers": blockers,
    }
    msm_payload = {
        "status": "ready",
        "msm_status": msm_status,
        "method": "lagged_transition_counts",
        "lag_frames": lag_frames,
        "lag_time_ps": lag_time_ps,
        "state_order": state_order,
        "state_occupancy": _state_occupancy_records(state_records, len(projection_rows)),
        "transition_counts": transition_counts,
        "transition_candidates": transition_candidates[:10] if msm_status == "msm_derived" else [],
        "transition_count_matrix": transition_count_matrix.tolist(),
        "transition_probability_matrix": transition_probability_matrix.tolist(),
        "transition_count": total_transitions,
        "interstate_transition_count": interstate_transition_count,
        "state_count": matrix_size,
        "occupied_state_count": matrix_size,
        "sequence_count": sequence_count,
        "implied_timescale_proxy_ps": _implied_timescale_proxy_ps(numpy_module, transition_probability_matrix, lag_time_ps) if msm_status == "msm_derived" else None,
        "transition_support": transition_support,
        "quality": quality,
        "missing_msm_reasons": missing_msm_reasons,
        "blockers": blockers,
    }
    msm_payload["state_label_records"] = _build_state_label_records(
        matrix_payload,
        projection_payload,
        fes_payload,
        msm_payload,
        settings,
        artifact_paths or {},
    )
    return msm_payload


def _msm_fallback_payload(
    reason: str,
    message: str,
    details: dict[str, Any] | None = None,
    blockers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a safe fallback MSM payload.

    Inputs:
        reason: Machine-readable fallback reason.
        message: Human-readable blocker message.
        details: Optional structured details.
        blockers: Optional pre-existing blockers.
    Outputs:
        MSM payload that cannot be mislabeled as true trajectory-derived MSM.
    """

    fallback_blockers = list(blockers or [])
    fallback_blockers.append(make_blocker("insufficient_sampling", message, details=details or {"reason": reason}))
    return {
        "status": "fallback",
        "msm_status": "msm_fallback",
        "method": "fallback",
        "lag_frames": None,
        "lag_time_ps": None,
        "state_order": [],
        "state_occupancy": [],
        "transition_counts": [],
        "transition_candidates": [],
        "transition_count_matrix": [],
        "transition_probability_matrix": [],
        "transition_count": 0,
        "interstate_transition_count": 0,
        "state_count": 0,
        "occupied_state_count": 0,
        "sequence_count": 0,
        "implied_timescale_proxy_ps": None,
        "transition_support": {
            "frame_count": 0,
            "sequence_count": 0,
            "state_count": 0,
            "transition_count": 0,
            "interstate_transition_count": 0,
            "transition_density": 0.0,
            "multi_job_state_fraction": 0.0,
            "multi_job_transition_fraction": 0.0,
            "largest_state_fraction": 0.0,
            "smallest_state_fraction": 0.0,
        },
        "quality": {
            "confidence": 0.0,
            "sampling_support": 0.0,
            "replicate_agreement": 0.0,
            "limitations": ["MSM fallback was used instead of a true lagged transition model."],
            "blockers": fallback_blockers,
        },
        "state_label_records": [],
        "missing_msm_reasons": [reason],
        "blockers": fallback_blockers,
    }


def _build_state_label_records(
    matrix_payload: dict[str, Any],
    projection_payload: dict[str, Any],
    fes_payload: dict[str, Any],
    msm_payload: dict[str, Any],
    settings: dict[str, Any],
    artifact_paths: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build per-frame state-label records from trajectory-derived evidence.

    Inputs:
        matrix_payload: Loaded feature-matrix arrays and metadata.
        projection_payload: Parsed projection payload with frame rows.
        fes_payload: Parsed FES payload with basin assignments.
        msm_payload: Parsed MSM summary metadata.
        settings: Run settings controlling confidence thresholds.
    Outputs:
        JSON-serializable state-label records.
    """

    artifact_paths = artifact_paths or {}
    numpy_module = matrix_payload["numpy"]
    feature_matrix = matrix_payload["matrix"]
    feature_names = list(matrix_payload.get("feature_names", []))
    row_metadata = list(matrix_payload.get("row_metadata", []))
    projection_rows = list(projection_payload.get("projection_rows", []))
    basin_assignments = list(fes_payload.get("basin_assignments", []))
    if len(projection_rows) != len(basin_assignments):
        return []

    state_lookup = {str(record.get("basin_id")): dict(record) for record in fes_payload.get("basins", []) if record.get("basin_id")}
    state_to_job_ids: dict[str, set[str]] = {state_id: set() for state_id in state_lookup}
    state_to_candidate_ids: dict[str, set[str]] = {state_id: set() for state_id in state_lookup}
    for row_index, row in enumerate(projection_rows):
        state_id = str(basin_assignments[row_index].get("basin_id") or "")
        if state_id not in state_lookup:
            continue
        state_to_job_ids.setdefault(state_id, set()).add(str(row.get("md_job_id") or "unknown"))
        state_to_candidate_ids.setdefault(state_id, set()).add(str(row.get("candidate_id") or "unknown"))

    transition_candidates = msm_payload.get("transition_candidates", [])
    transition_state_ids: set[str] = set()
    transition_support_count_by_state: dict[str, int] = {state_id: 0 for state_id in state_lookup}
    for candidate in transition_candidates:
        from_state = str(candidate.get("from_state_id") or "")
        to_state = str(candidate.get("to_state_id") or "")
        if from_state in state_lookup:
            transition_state_ids.add(from_state)
            transition_support_count_by_state[from_state] = transition_support_count_by_state.get(from_state, 0) + int(candidate.get("count", 0) or 0)
        if to_state in state_lookup:
            transition_state_ids.add(to_state)
            transition_support_count_by_state[to_state] = transition_support_count_by_state.get(to_state, 0) + int(candidate.get("count", 0) or 0)

    state_frame_counts = {str(state.get("basin_id")): int(state.get("frame_count", 0) or 0) for state in fes_payload.get("basins", []) if state.get("basin_id")}
    frame_count = len(projection_rows)
    records: list[dict[str, Any]] = []
    for row_index, row in enumerate(projection_rows):
        assignment = basin_assignments[row_index]
        state_id = str(assignment.get("basin_id") or "unknown_state")
        state_summary = state_lookup.get(state_id, {})
        row_metadata_item = row_metadata[row_index] if row_index < len(row_metadata) and isinstance(row_metadata[row_index], dict) else {}
        feature_vector = feature_matrix[row_index].tolist() if row_index < getattr(feature_matrix, "shape", (0, 0))[0] else []
        feature_map = {
            feature_name: _safe_float(feature_vector[index]) if index < len(feature_vector) else None
            for index, feature_name in enumerate(feature_names)
        }
        state_job_ids = sorted(state_to_job_ids.get(state_id, set()))
        state_candidate_ids = sorted(state_to_candidate_ids.get(state_id, set()))
        support_fraction = float(state_summary.get("occupancy_fraction", 0.0) or 0.0)
        job_support_fraction = len(state_job_ids) / max(1, len(state_lookup))
        candidate_support_fraction = len(state_candidate_ids) / max(1, len({str(item.get("candidate_id") or "unknown") for item in projection_rows}))
        transition_support_fraction = transition_support_count_by_state.get(state_id, 0) / max(1, int(msm_payload.get("transition_count", 0) or 0))
        confidence = min(1.0, 0.35 + support_fraction * 0.4 + min(1.0, transition_support_fraction) * 0.2 + job_support_fraction * 0.05)
        high_uncertainty = bool(
            msm_payload.get("msm_status") != "msm_derived"
            or support_fraction < float(settings.get("trajectory_state_low_support_fraction", 0.15) or 0.15)
            or job_support_fraction < 0.25
        )
        transition_label = state_id in transition_state_ids and msm_payload.get("msm_status") == "msm_derived"
        near_minimum = bool(state_summary.get("near_minimum"))
        stable_basin = bool(near_minimum and not transition_label and not high_uncertainty)
        unstable = bool(not stable_basin and not transition_label and not near_minimum)
        if msm_payload.get("msm_status") != "msm_derived":
            unstable = bool(not near_minimum and support_fraction < float(settings.get("trajectory_state_low_support_fraction", 0.15) or 0.15))
        derived_labels = {
            "stable_basin": stable_basin,
            "unstable": unstable,
            "transition": transition_label,
            "near_fel_minimum": near_minimum,
            "high_uncertainty": high_uncertainty,
            "insufficient_sampling": msm_payload.get("msm_status") != "msm_derived",
        }
        quality = {
            "confidence": round(float(confidence), 4),
            "sampling_support": round(float(support_fraction), 4),
            "replicate_agreement": round(_state_replicate_agreement(state_job_ids, state_candidate_ids), 4),
            "limitations": list(msm_payload.get("quality", {}).get("limitations", [])),
            "blockers": list(msm_payload.get("quality", {}).get("blockers", [])) or list(msm_payload.get("blockers", [])),
        }
        records.append(
            {
                "schema_version": TRAJECTORY_STATE_LABEL_SCHEMA_VERSION,
                "iteration": int(projection_payload.get("iteration", 0) or 0),
                "candidate_id": row.get("candidate_id"),
                "md_job_id": row.get("md_job_id"),
                "replicate_id": row.get("replicate_id"),
                "frame_index": row.get("frame_index"),
                "time_ps": row.get("time_ps"),
                "label_source": msm_payload.get("label_source", TRUE_TRAJECTORY_ANALYSIS if msm_payload.get("msm_status") != "msm_fallback" else DETERMINISTIC_PROXY_FALLBACK),
                "state_id": state_id,
                "frame_support": {
                    "frame_index": row.get("frame_index"),
                    "time_ps": row.get("time_ps"),
                    "frame_count": frame_count,
                    "state_frame_count": state_frame_counts.get(state_id, 0),
                    "state_occupancy_fraction": round(float(state_summary.get("occupancy_fraction", 0.0) or 0.0), 6),
                    "job_state_count": len(state_job_ids),
                    "job_candidate_count": len(state_candidate_ids),
                    "transition_support_count": transition_support_count_by_state.get(state_id, 0),
                    "transition_support_fraction": round(float(transition_support_fraction), 6),
                },
                "trajectory_features": {
                    "feature_names": feature_names,
                    "feature_vector": [round(float(value), 8) if value is not None else None for value in feature_vector],
                    "feature_map": {name: (_safe_float(value) if value is not None else None) for name, value in feature_map.items()},
                    "row_metadata": row_metadata_item,
                },
                "projection": {
                    "method": projection_payload.get("method"),
                    "backend": projection_payload.get("backend"),
                    "row_index": row.get("row_index"),
                    "coordinates": row.get("coordinates", []),
                    "lag_time_frames": projection_payload.get("lag_time_frames"),
                    "lag_time_ps": projection_payload.get("lag_time_ps"),
                    "quality": projection_payload.get("projection_quality", {}),
                },
                "fes": {
                    "method": fes_payload.get("method"),
                    "basin_id": state_id,
                    "occupancy_fraction": state_summary.get("occupancy_fraction"),
                    "free_energy_kj_mol": state_summary.get("free_energy_kj_mol"),
                    "near_minimum": bool(state_summary.get("near_minimum")),
                    "barrier_proxy_kj_mol": fes_payload.get("barrier_proxy_kj_mol"),
                    "sampling_support": fes_payload.get("sampling_support", {}),
                },
                "msm": {
                    "status": msm_payload.get("msm_status"),
                    "method": msm_payload.get("method"),
                    "lag_frames": msm_payload.get("lag_frames"),
                    "lag_time_ps": msm_payload.get("lag_time_ps"),
                    "state_count": msm_payload.get("state_count"),
                    "transition_count": msm_payload.get("transition_count"),
                    "interstate_transition_count": msm_payload.get("interstate_transition_count"),
                    "transition_candidates": msm_payload.get("transition_candidates", []),
                    "transition_support": msm_payload.get("transition_support", {}),
                    "transition_path_candidate": transition_label,
                },
                "derived_labels": derived_labels,
                "quality": quality,
                "paths": {
                    "feature_matrix_json": artifact_paths.get("feature_matrix_json") or projection_payload.get("paths", {}).get("feature_matrix_json"),
                    "feature_matrix_npz": artifact_paths.get("feature_matrix_npz") or feature_payload_path(matrix_payload, projection_payload),
                    "projection": artifact_paths.get("projection_json") or projection_payload.get("paths", {}).get("projection_json"),
                    "fes_summary": artifact_paths.get("fes_summary_json") or fes_payload.get("paths", {}).get("fes_summary_json"),
                    "msm_summary": artifact_paths.get("msm_summary_json") or msm_payload.get("paths", {}).get("msm_summary_json"),
                },
            }
        )
    return records


def _state_occupancy_records(state_records: list[dict[str, Any]], total_frames: int) -> list[dict[str, Any]]:
    """Convert FES basin records into a compact occupancy summary.

    Inputs:
        state_records: Basin records from the FES summary.
        total_frames: Total projection frame count.
    Outputs:
        Ordered occupancy summary records.
    """

    occupancy_records = []
    for state in state_records:
        occupancy = float(state.get("occupancy_fraction", 0.0) or 0.0)
        occupancy_records.append(
            {
                "state_id": state.get("basin_id"),
                "frame_count": int(state.get("frame_count", 0) or 0),
                "occupancy_fraction": round(occupancy, 6),
                "free_energy_kj_mol": state.get("free_energy_kj_mol"),
                "near_minimum": bool(state.get("near_minimum")),
                "representative_frame_index": state.get("representative_frame_index"),
                "total_frames": total_frames,
            }
        )
    return occupancy_records


def _transition_count_records(
    state_order: list[str],
    transition_count_matrix: Any,
    transition_job_support: dict[tuple[str, str], set[str]],
    transition_candidate_support: dict[tuple[str, str], set[str]],
    total_transitions: int,
) -> list[dict[str, Any]]:
    """Convert a transition matrix into flat transition count records."""

    records: list[dict[str, Any]] = []
    for from_index, from_state in enumerate(state_order):
        for to_index, to_state in enumerate(state_order):
            count = int(transition_count_matrix[from_index, to_index])
            support_fraction = round(count / max(1, total_transitions), 6)
            records.append(
                {
                    "from_state_id": from_state,
                    "to_state_id": to_state,
                    "count": count,
                    "support_fraction": support_fraction,
                    "job_support_count": len(transition_job_support.get((from_state, to_state), set())),
                    "supporting_jobs": sorted(transition_job_support.get((from_state, to_state), set())),
                    "candidate_support_count": len(transition_candidate_support.get((from_state, to_state), set())),
                    "supporting_candidates": sorted(transition_candidate_support.get((from_state, to_state), set())),
                    "is_self_transition": from_state == to_state,
                }
            )
    return records


def _normalize_transition_matrix(numpy_module: Any, transition_count_matrix: Any) -> Any:
    """Normalize transition counts into a row-stochastic matrix."""

    if transition_count_matrix.size == 0:
        return numpy_module.asarray(transition_count_matrix, dtype=float)
    probabilities = numpy_module.zeros_like(transition_count_matrix, dtype=float)
    for row_index in range(transition_count_matrix.shape[0]):
        row = transition_count_matrix[row_index]
        row_sum = float(numpy_module.sum(row))
        if row_sum > 0:
            probabilities[row_index] = row / row_sum
    return probabilities


def _implied_timescale_proxy_ps(numpy_module: Any, transition_probability_matrix: Any, lag_time_ps: float | None) -> float | None:
    """Estimate an implied-timescale proxy from the transition matrix."""

    if transition_probability_matrix.size == 0 or transition_probability_matrix.shape[0] < 2:
        return None
    try:
        eigenvalues = numpy_module.linalg.eigvals(transition_probability_matrix)
    except Exception:
        return None
    real_values = sorted((float(value.real) for value in eigenvalues if math.isfinite(float(value.real))), reverse=True)
    if len(real_values) < 2:
        return None
    lambda2 = real_values[1]
    if lambda2 <= 0 or lambda2 >= 1:
        return None
    if lag_time_ps is None or lag_time_ps <= 0:
        return round(-1.0 / math.log(lambda2), 6)
    return round(-float(lag_time_ps) / math.log(lambda2), 6)


def _transition_support_summary(
    state_order: list[str],
    state_records: list[dict[str, Any]],
    transition_count_matrix: Any,
    total_possible_transitions: int,
    total_transitions: int,
    interstate_transition_count: int,
    sequence_count: int,
    state_job_support: dict[str, set[str]],
    transition_job_support: dict[tuple[str, str], set[str]],
) -> dict[str, Any]:
    """Summarize MSM sampling support and replicate coverage."""

    occupied_state_count = len(state_order)
    multi_job_state_count = sum(1 for state_id in state_order if len(state_job_support.get(state_id, set())) > 1)
    multi_job_transition_count = sum(1 for support in transition_job_support.values() if len(support) > 1)
    largest_state_fraction = max((float(state.get("occupancy_fraction", 0.0) or 0.0) for state in state_records), default=0.0)
    smallest_state_fraction = min((float(state.get("occupancy_fraction", 0.0) or 0.0) for state in state_records), default=0.0)
    transition_density = round(total_transitions / max(1, total_possible_transitions), 6)
    return {
        "frame_count": int(sum(int(state.get("frame_count", 0) or 0) for state in state_records)),
        "sequence_count": sequence_count,
        "state_count": occupied_state_count,
        "transition_count": total_transitions,
        "interstate_transition_count": interstate_transition_count,
        "transition_density": transition_density,
        "multi_job_state_fraction": round(multi_job_state_count / max(1, occupied_state_count), 6),
        "multi_job_transition_fraction": round(multi_job_transition_count / max(1, int(numpy_module_sum(transition_count_matrix))), 6) if occupied_state_count else 0.0,
        "largest_state_fraction": round(largest_state_fraction, 6),
        "smallest_state_fraction": round(smallest_state_fraction, 6),
    }


def numpy_module_sum(matrix: Any) -> float:
    """Compute a float sum without assuming NumPy is globally imported."""

    try:
        return float(matrix.sum())
    except Exception:
        return 0.0


def _replicate_agreement_fraction(state_job_support: dict[str, set[str]], sequence_count: int) -> float:
    """Compute a coarse replicate-agreement fraction for MSM states."""

    if not state_job_support:
        return 0.0
    if sequence_count <= 1:
        return 1.0 if any(state_job_support.values()) else 0.0
    multi_job_state_count = sum(1 for jobs in state_job_support.values() if len(jobs) > 1)
    return round(multi_job_state_count / max(1, len(state_job_support)), 6)


def _msm_confidence(transition_support: dict[str, Any], interstate_transition_count: int, state_count: int, sequence_count: int) -> float:
    """Compute a compact confidence score for the MSM summary."""

    support = float(transition_support.get("transition_density", 0.0) or 0.0)
    job_fraction = float(transition_support.get("multi_job_transition_fraction", 0.0) or 0.0)
    state_fraction = float(transition_support.get("multi_job_state_fraction", 0.0) or 0.0)
    transition_signal = min(1.0, interstate_transition_count / max(1, state_count - 1))
    sequence_signal = min(1.0, sequence_count / max(1, state_count))
    return round(min(1.0, support * 0.35 + job_fraction * 0.2 + state_fraction * 0.2 + transition_signal * 0.15 + sequence_signal * 0.1), 4)


def _safe_float(value: Any) -> float | None:
    """Convert a value to float when possible."""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _state_replicate_agreement(job_ids: list[str], candidate_ids: list[str]) -> float:
    """Estimate a coarse replicate-agreement score for one state label."""

    unique_jobs = len(set(job_ids))
    unique_candidates = len(set(candidate_ids))
    if unique_jobs == 0 and unique_candidates == 0:
        return 0.0
    if unique_jobs <= 1:
        return 0.25 if unique_candidates <= 1 else 0.5
    return min(1.0, 0.5 + 0.25 * min(unique_jobs, 4) / 4 + 0.25 * min(unique_candidates, 8) / 8)


def feature_payload_path(matrix_payload: dict[str, Any], projection_payload: dict[str, Any]) -> str | None:
    """Return the feature-matrix NPZ path for state-label provenance."""

    npz_path = projection_payload.get("paths", {}).get("feature_matrix_npz")
    if npz_path:
        return str(npz_path)
    return None


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write JSON Lines records to a file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    if content:
        content += "\n"
    path.write_text(content, encoding="utf-8")


def _compute_density_based_fes(
    matrix_payload: dict[str, Any],
    projection_payload: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Compute density-based FES summaries from low-dimensional projection rows.

    Inputs:
        matrix_payload: Loaded feature-matrix arrays and metadata.
        projection_payload: Parsed projection payload with frame rows.
        settings: Run settings controlling bins and near-minimum thresholds.
    Outputs:
        FES payload with basins, frame assignments, and support metrics.
    """

    numpy_module = matrix_payload["numpy"]
    projection_rows = projection_payload.get("projection_rows", [])
    coordinate_payload = _projection_row_matrix(numpy_module, projection_rows)
    if coordinate_payload.get("status") != "ready":
        return _fes_fallback_payload(
            str(coordinate_payload.get("status") or "projection_coordinate_load_failed"),
            "Projection coordinates could not be loaded for FES derivation.",
            blockers=coordinate_payload.get("blockers", []),
            reasons=coordinate_payload.get("missing_fes_reasons", []),
        )
    coordinates = coordinate_payload["coordinates"]
    if coordinates.shape[0] < 3 or coordinates.shape[1] < 1:
        return _fes_fallback_payload(
            "insufficient_projection_rows",
            "At least three projection rows are required for density-based FES derivation.",
            details={"row_count": int(coordinates.shape[0]), "component_count": int(coordinates.shape[1])},
        )
    finite_mask = numpy_module.isfinite(coordinates)
    if not bool(numpy_module.all(finite_mask)):
        return _fes_fallback_payload(
            "nonfinite_projection_coordinates",
            "Projection coordinates contain non-finite values and cannot support FES derivation.",
        )
    dims = max(1, min(2, int(coordinates.shape[1])))
    coordinates = coordinates[:, :dims]
    temperature_k = float(settings.get("trajectory_fes_temperature_k", 300.0) or 300.0)
    kT_kj_mol = round(0.00831446261815324 * temperature_k, 8)
    frame_count = int(coordinates.shape[0])
    bins = int(settings.get("trajectory_fes_bins", max(3, int(round(math.sqrt(frame_count))))) or max(3, int(round(math.sqrt(frame_count)))))
    bins = max(3, min(bins, 20))
    near_minimum_threshold = float(settings.get("trajectory_fes_near_minimum_threshold_kj_mol", 1.0) or 1.0)
    near_minimum_support_fraction = float(settings.get("trajectory_fes_near_minimum_support_fraction", 0.15) or 0.15)
    energy_values, energy_source = _extract_projection_energy_values(matrix_payload, len(projection_rows))
    bin_payload = _assign_density_bins(numpy_module, coordinates, bins)
    if bin_payload.get("status") != "ready":
        return _fes_fallback_payload(
            str(bin_payload.get("status") or "fes_bin_assignment_failed"),
            "Density bin assignment failed for the projection coordinates.",
            blockers=bin_payload.get("blockers", []),
            reasons=bin_payload.get("missing_fes_reasons", []),
        )
    basin_map = bin_payload["basin_map"]
    grid = bin_payload["grid"]
    basin_order = sorted(basin_map.items(), key=lambda item: (-item[1]["frame_count"], item[0]))
    max_count = max(record["frame_count"] for _, record in basin_order) if basin_order else 0
    if max_count <= 0:
        return _fes_fallback_payload("no_occupied_bins", "No occupied density bins were derived from the projection coordinates.")
    frame_assignments: list[dict[str, Any]] = []
    basins: list[dict[str, Any]] = []
    basin_id_by_key: dict[Any, str] = {}
    finite_free_energies: list[float] = []
    for basin_index, (basin_key, record) in enumerate(basin_order, start=1):
        basin_id = f"basin_{basin_index:03d}"
        basin_id_by_key[basin_key] = basin_id
        free_energy = 0.0 if record["frame_count"] == max_count else round(-kT_kj_mol * math.log(record["frame_count"] / max_count), 6)
        finite_free_energies.append(free_energy)
        frame_indices = record["frame_indices"]
        coordinates_in_basin = numpy_module.asarray(record["coordinates"], dtype=float)
        centroid = numpy_module.mean(coordinates_in_basin, axis=0)
        representative_frame_local_index = int(
            min(
                range(len(frame_indices)),
                key=lambda local_index: float(numpy_module.sum((coordinates_in_basin[local_index] - centroid) ** 2)),
            )
        )
        representative_frame_index = int(frame_indices[representative_frame_local_index])
        mean_energy = None
        if energy_values:
            basin_energy_values = [value for value in (energy_values[index] for index in frame_indices) if value is not None and math.isfinite(float(value))]
            mean_energy = round(sum(float(value) for value in basin_energy_values) / len(basin_energy_values), 6) if basin_energy_values else None
        basin_record = {
            "basin_id": basin_id,
            "bin_index": list(basin_key) if isinstance(basin_key, tuple) else [int(basin_key)],
            "frame_indices": [int(index) for index in frame_indices],
            "frame_count": int(record["frame_count"]),
            "occupancy_fraction": round(record["frame_count"] / frame_count, 6),
            "free_energy_kj_mol": free_energy,
            "mean_projection": [round(float(value), 6) for value in numpy_module.asarray(centroid, dtype=float).tolist()],
            "mean_energy_kj_mol": mean_energy,
            "representative_frame_index": representative_frame_index,
            "near_minimum": False,
        }
        basins.append(basin_record)
    min_free_energy = min(finite_free_energies) if finite_free_energies else 0.0
    barrier_proxy = round(max(finite_free_energies) - min_free_energy, 6) if finite_free_energies else None
    near_minimum_basin_ids: list[str] = []
    near_minimum_frame_indices: list[int] = []
    for basin in basins:
        basin["near_minimum"] = bool(
            basin["free_energy_kj_mol"] <= min_free_energy + near_minimum_threshold
            or basin["occupancy_fraction"] >= near_minimum_support_fraction
        )
        if basin["near_minimum"]:
            near_minimum_basin_ids.append(str(basin["basin_id"]))
            near_minimum_frame_indices.extend(int(index) for index in basin["frame_indices"])
    for row_index, row in enumerate(projection_rows):
        basin_key = bin_payload["frame_bin_keys"][row_index]
        basin_id = basin_id_by_key[basin_key]
        matching_basin = next(item for item in basins if item["basin_id"] == basin_id)
        frame_assignments.append(
            {
                "row_index": row_index,
                "candidate_id": row.get("candidate_id"),
                "md_job_id": row.get("md_job_id"),
                "replicate_id": row.get("replicate_id"),
                "frame_index": row.get("frame_index"),
                "time_ps": row.get("time_ps"),
                "coordinates": [round(float(value), 8) for value in row.get("coordinates", [])],
                "basin_id": basin_id,
                "bin_index": matching_basin["bin_index"],
                "free_energy_kj_mol": matching_basin["free_energy_kj_mol"],
                "occupancy_fraction": matching_basin["occupancy_fraction"],
                "near_minimum": matching_basin["near_minimum"],
                "feature_source": row.get("feature_source", TRUE_TRAJECTORY_ANALYSIS),
            }
        )
    occupied_basin_count = len(basins)
    total_bins = grid.get("total_cells") or occupied_basin_count
    sampling_support = {
        "frame_count": frame_count,
        "occupied_basin_count": occupied_basin_count,
        "grid_total_cells": total_bins,
        "grid_occupied_fraction": round(occupied_basin_count / total_bins, 6) if total_bins else None,
        "largest_basin_fraction": round(max(basin["occupancy_fraction"] for basin in basins), 6) if basins else None,
        "smallest_basin_fraction": round(min(basin["occupancy_fraction"] for basin in basins), 6) if basins else None,
        "support_threshold_fraction": near_minimum_support_fraction,
    }
    return {
        "status": "ready",
        "method": "density_occupancy",
        "temperature_k": temperature_k,
        "kT_kj_mol": kT_kj_mol,
        "grid": grid,
        "sampling_support": sampling_support,
        "barrier_proxy_kj_mol": barrier_proxy,
        "basin_count": occupied_basin_count,
        "near_minimum_basin_ids": near_minimum_basin_ids,
        "near_minimum_frame_indices": sorted(set(near_minimum_frame_indices)),
        "basins": basins,
        "basin_assignments": frame_assignments,
        "energy_source": energy_source,
        "missing_fes_reasons": [],
        "blockers": [],
    }


def _projection_row_matrix(numpy_module: Any, projection_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert projection rows into a numeric matrix and metadata.

    Inputs:
        numpy_module: Imported numpy module.
        projection_rows: Per-frame projection rows.
    Outputs:
        Matrix payload with coordinates and blockers.
    """

    coordinates: list[list[float]] = []
    row_metadata: list[dict[str, Any]] = []
    missing_reasons: list[str] = []
    for row in projection_rows:
        values = row.get("coordinates", [])
        if not values:
            missing_reasons.append("projection_row_without_coordinates")
            continue
        try:
            coordinates.append([float(value) for value in values])
        except (TypeError, ValueError):
            missing_reasons.append("projection_row_coordinates_not_numeric")
            continue
        row_metadata.append(row if isinstance(row, dict) else {})
    if not coordinates:
        return {
            "status": "no_projection_coordinates",
            "coordinates": numpy_module.empty((0, 0), dtype=float),
            "row_metadata": [],
            "missing_fes_reasons": missing_reasons or ["no_projection_coordinates"],
            "blockers": [
                make_blocker(
                    "insufficient_sampling",
                    "No numeric projection coordinates were available for FES derivation.",
                )
            ],
        }
    return {
        "status": "ready",
        "coordinates": numpy_module.asarray(coordinates, dtype=float),
        "row_metadata": row_metadata,
        "missing_fes_reasons": missing_reasons,
        "blockers": [],
    }


def _assign_density_bins(numpy_module: Any, coordinates: Any, bins: int) -> dict[str, Any]:
    """Assign projection frames to density bins.

    Inputs:
        numpy_module: Imported numpy module.
        coordinates: Projection coordinate matrix.
        bins: Number of bins per projection axis.
    Outputs:
        Basin map, grid metadata, and per-frame bin keys.
    """

    dims = int(coordinates.shape[1])
    if dims == 1:
        counts, edges = numpy_module.histogram(coordinates[:, 0], bins=bins)
        counts = counts.astype(int)
        bin_positions = numpy_module.clip(numpy_module.digitize(coordinates[:, 0], edges[1:-1], right=False), 0, bins - 1).astype(int)
        basin_map: dict[Any, dict[str, Any]] = {}
        frame_bin_keys: list[Any] = []
        for row_index, bin_index in enumerate(bin_positions.tolist()):
            key = int(bin_index)
            frame_bin_keys.append(key)
            basin_record = basin_map.setdefault(
                key,
                {
                    "frame_indices": [],
                    "coordinates": [],
                    "frame_count": int(counts[key]),
                },
            )
            basin_record["frame_indices"].append(row_index)
            basin_record["coordinates"].append(coordinates[row_index].tolist())
        return {
            "status": "ready",
            "basin_map": basin_map,
            "frame_bin_keys": frame_bin_keys,
            "grid": {
                "axes": [edges.tolist()],
                "shape": [int(bins)],
                "total_cells": int(bins),
            },
        }
    counts, x_edges, y_edges = numpy_module.histogram2d(coordinates[:, 0], coordinates[:, 1], bins=bins)
    counts = counts.astype(int)
    x_positions = numpy_module.clip(numpy_module.digitize(coordinates[:, 0], x_edges[1:-1], right=False), 0, bins - 1).astype(int)
    y_positions = numpy_module.clip(numpy_module.digitize(coordinates[:, 1], y_edges[1:-1], right=False), 0, bins - 1).astype(int)
    basin_map = {}
    frame_bin_keys = []
    for row_index, (x_bin, y_bin) in enumerate(zip(x_positions.tolist(), y_positions.tolist())):
        key = (int(x_bin), int(y_bin))
        frame_bin_keys.append(key)
        basin_record = basin_map.setdefault(
            key,
            {
                "frame_indices": [],
                "coordinates": [],
                "frame_count": int(counts[key[0], key[1]]),
            },
        )
        basin_record["frame_indices"].append(row_index)
        basin_record["coordinates"].append(coordinates[row_index].tolist())
    return {
        "status": "ready",
        "basin_map": basin_map,
        "frame_bin_keys": frame_bin_keys,
        "grid": {
            "axes": [x_edges.tolist(), y_edges.tolist()],
            "shape": [int(counts.shape[0]), int(counts.shape[1])],
            "total_cells": int(counts.shape[0] * counts.shape[1]),
        },
    }


def _extract_projection_energy_values(matrix_payload: dict[str, Any], expected_row_count: int) -> tuple[list[float | None], dict[str, Any]]:
    """Extract per-frame potential energy values from the feature matrix.

    Inputs:
        matrix_payload: Loaded feature matrix payload.
        expected_row_count: Projection row count for alignment.
    Outputs:
        Energy values aligned to projection rows and the energy-source summary.
    """

    matrix = matrix_payload.get("matrix")
    feature_names = matrix_payload.get("feature_names", [])
    energy_index = feature_names.index("potential_energy_kj_mol") if "potential_energy_kj_mol" in feature_names else None
    if matrix is None or energy_index is None:
        return [None] * expected_row_count, {
            "available": False,
            "feature_name": None,
            "source": "feature_matrix_missing_potential_energy",
        }
    energy_column = matrix[:, energy_index].tolist()
    if len(energy_column) < expected_row_count:
        energy_column.extend([None] * (expected_row_count - len(energy_column)))
    return [float(value) if value is not None else None for value in energy_column[:expected_row_count]], {
        "available": True,
        "feature_name": "potential_energy_kj_mol",
        "source": "feature_matrix_column",
    }


def _fes_fallback_payload(
    reason: str,
    message: str,
    details: dict[str, Any] | None = None,
    blockers: list[dict[str, Any]] | None = None,
    reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Build a safe fallback FES payload.

    Inputs:
        reason: Machine-readable fallback reason.
        message: Human-readable blocker message.
        details: Optional structured details.
        blockers: Optional pre-existing blockers.
        reasons: Optional missing-FES reason list.
    Outputs:
        FES payload that cannot be mislabeled as true trajectory-derived FES.
    """

    fallback_blockers = list(blockers or [])
    fallback_blockers.append(make_blocker("insufficient_sampling", message, details=details or {"reason": reason}))
    return {
        "status": "fallback",
        "method": "fallback",
        "temperature_k": None,
        "kT_kj_mol": None,
        "grid": {},
        "sampling_support": {
            "frame_count": 0,
            "occupied_basin_count": 0,
            "grid_total_cells": 0,
            "grid_occupied_fraction": None,
            "largest_basin_fraction": None,
            "smallest_basin_fraction": None,
            "support_threshold_fraction": None,
        },
        "barrier_proxy_kj_mol": None,
        "basin_count": 0,
        "near_minimum_basin_ids": [],
        "near_minimum_frame_indices": [],
        "basins": [],
        "basin_assignments": [],
        "energy_source": {"available": False, "feature_name": None, "source": "fallback"},
        "missing_fes_reasons": [reason] + list(reasons or []),
        "blockers": fallback_blockers,
    }


def _reader_backend_order(backend_preference: str) -> list[str]:
    """Return trajectory reader backend order from settings.

    Inputs:
        backend_preference: `auto`, `MDAnalysis`, or `mdtraj`.
    Outputs:
        Ordered backend names to try.
    """

    normalized = backend_preference.lower()
    if normalized == "mdanalysis":
        return ["MDAnalysis"]
    if normalized == "mdtraj":
        return ["mdtraj"]
    return ["MDAnalysis", "mdtraj"]


def _reader_blocked(backend: str, reason: str, message: str) -> dict[str, Any]:
    """Build a blocked reader payload.

    Inputs:
        backend: Reader backend name.
        reason: Machine-readable missing-feature reason.
        message: Human-readable blocker message.
    Outputs:
        Reader payload with blocker metadata.
    """

    return {
        "status": "blocked",
        "backend": backend,
        "ca_frames_nm": [],
        "time_grid_ps": [],
        "missing_feature_reasons": [f"{backend}:{reason}"],
        "blockers": [make_blocker("dependency_blocked", message, details={"backend": backend, "reason": reason})],
    }


def _resolve_required_trajectory_paths(run_dir: Path, job_record: dict[str, Any]) -> tuple[Path | None, Path | None, list[str]]:
    """Resolve trajectory and topology paths for one job.

    Inputs:
        run_dir: Active run directory.
        job_record: Job usability record.
    Outputs:
        Trajectory path, topology path, and missing-path reasons.
    """

    source_paths = job_record.get("source_paths", {}) if isinstance(job_record.get("source_paths", {}), dict) else {}
    trajectory_info = source_paths.get("trajectory", {}) if isinstance(source_paths.get("trajectory", {}), dict) else {}
    run_input_info = source_paths.get("run_input", {}) if isinstance(source_paths.get("run_input", {}), dict) else {}
    trajectory_path = _existing_run_relative_path(run_dir, trajectory_info.get("path"))
    topology_path = _existing_run_relative_path(run_dir, run_input_info.get("path"))
    reasons: list[str] = []
    if trajectory_path is None:
        reasons.append("missing_trajectory_file")
    if topology_path is None:
        reasons.append("missing_tpr_or_topology_file")
    return trajectory_path, topology_path, reasons


def _existing_run_relative_path(run_dir: Path, value: Any) -> Path | None:
    """Resolve a run-relative or absolute path if it exists.

    Inputs:
        run_dir: Active run directory.
        value: Path string from artifacts.
    Outputs:
        Existing Path or None.
    """

    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = run_dir / path
    return path if path.exists() else None


def _job_source_paths(job_record: dict[str, Any]) -> dict[str, Any]:
    """Return compact source path metadata for a job.

    Inputs:
        job_record: Job usability record.
    Outputs:
        Source-path mapping safe for JSON artifacts.
    """

    source_paths = job_record.get("source_paths", {})
    return source_paths if isinstance(source_paths, dict) else {}


def _analysis_dir_for_job(run_dir: Path, job_record: dict[str, Any]) -> Path | None:
    """Infer the existing analysis directory for a job.

    Inputs:
        run_dir: Active run directory.
        job_record: Job usability record.
    Outputs:
        Analysis directory path or None.
    """

    trajectory_path, _, _ = _resolve_required_trajectory_paths(run_dir, job_record)
    if trajectory_path is None:
        return None
    candidate = trajectory_path.parent.parent / "analysis"
    return candidate if candidate.exists() else None


def _read_auxiliary_series(analysis_dir: Path | None) -> tuple[dict[str, list[tuple[float, float]]], list[str]]:
    """Read optional energy/RMSD/Rg xvg time series.

    Inputs:
        analysis_dir: Per-job MD analysis directory.
    Outputs:
        Mapping from feature key to time/value series plus missing reasons.
    """

    if analysis_dir is None:
        return {}, ["missing_analysis_dir_for_auxiliary_xvg"]
    mapping = {
        "potential_energy_kj_mol": analysis_dir / "potential_energy.xvg",
        "rmsd_xvg_nm": analysis_dir / "rmsd.xvg",
        "rg_xvg_nm": analysis_dir / "gyrate.xvg",
    }
    series: dict[str, list[tuple[float, float]]] = {}
    reasons: list[str] = []
    for feature_key, path in mapping.items():
        values = _read_xvg_series(path)
        if values:
            series[feature_key] = values
        else:
            reasons.append(f"missing_or_empty_{path.name}")
    return series, reasons


def _read_xvg_series(path: Path) -> list[tuple[float, float]]:
    """Read a two-column XVG time series.

    Inputs:
        path: XVG file path.
    Outputs:
        List of `(time, value)` pairs.
    """

    if not path.exists():
        return []
    values: list[tuple[float, float]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            values.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return values


def _nearest_series_value(series: list[tuple[float, float]], time_ps: float) -> float:
    """Return nearest xvg value for a time point.

    Inputs:
        series: List of `(time, value)` pairs.
        time_ps: Target frame time in ps.
    Outputs:
        Nearest value or NaN when the series is missing.
    """

    if not series:
        return float("nan")
    nearest_time, nearest_value = min(series, key=lambda item: abs(item[0] - time_ps))
    del nearest_time
    return float(nearest_value)


def _coords_to_nested_list(coords: Any, scale: float) -> list[list[float]]:
    """Convert an array-like coordinate object to nested Python floats.

    Inputs:
        coords: Array-like coordinates.
        scale: Multiplicative coordinate scale.
    Outputs:
        Nested list of coordinates.
    """

    if hasattr(coords, "tolist"):
        raw_coords = coords.tolist()
    else:
        raw_coords = coords
    return [[float(component) * scale for component in atom_coords[:3]] for atom_coords in raw_coords]


def _rmsd_nm(coords_nm: list[list[float]], reference_nm: list[list[float]]) -> float:
    """Compute centered CA RMSD to the first frame.

    Inputs:
        coords_nm: Current coordinates in nm.
        reference_nm: Reference coordinates in nm.
    Outputs:
        RMSD value in nm, or NaN when atom counts are incompatible.
    """

    atom_count = min(len(coords_nm), len(reference_nm))
    if atom_count <= 0:
        return float("nan")
    current_center = _centroid(coords_nm[:atom_count])
    reference_center = _centroid(reference_nm[:atom_count])
    total = 0.0
    for atom_index in range(atom_count):
        current = coords_nm[atom_index]
        reference = reference_nm[atom_index]
        total += sum(
            (
                (current[dimension] - current_center[dimension])
                - (reference[dimension] - reference_center[dimension])
            )
            ** 2
            for dimension in range(3)
        )
    return math.sqrt(total / atom_count)


def _radius_of_gyration(coords_nm: list[list[float]]) -> float:
    """Compute CA radius of gyration in nm.

    Inputs:
        coords_nm: CA coordinates in nm.
    Outputs:
        Radius of gyration in nm or NaN.
    """

    if not coords_nm:
        return float("nan")
    center = _centroid(coords_nm)
    total = 0.0
    for atom_coords in coords_nm:
        total += sum((atom_coords[dimension] - center[dimension]) ** 2 for dimension in range(3))
    return math.sqrt(total / len(coords_nm))


def _end_to_end_distance(coords_nm: list[list[float]]) -> float:
    """Compute CA end-to-end distance in nm.

    Inputs:
        coords_nm: CA coordinates in nm.
    Outputs:
        First-to-last CA distance in nm or NaN.
    """

    if len(coords_nm) < 2:
        return float("nan")
    return _distance(coords_nm[0], coords_nm[-1])


def _contact_features(coords_nm: list[list[float]], cutoff_nm: float) -> list[float]:
    """Compute simple CA contact-distance summary features.

    Inputs:
        coords_nm: CA coordinates in nm.
        cutoff_nm: Distance threshold for contact fraction.
    Outputs:
        Mean distance, minimum distance, and contact fraction.
    """

    distances: list[float] = []
    atom_count = len(coords_nm)
    for first_index in range(atom_count):
        for second_index in range(first_index + 3, atom_count):
            distances.append(_distance(coords_nm[first_index], coords_nm[second_index]))
    if not distances:
        return [float("nan"), float("nan"), float("nan")]
    contact_count = sum(1 for value in distances if value <= cutoff_nm)
    return [sum(distances) / len(distances), min(distances), contact_count / len(distances)]


def _i_i4_compaction_proxy(coords_nm: list[list[float]]) -> float:
    """Compute the average CA i-to-i+4 distance in nm.

    Inputs:
        coords_nm: CA coordinates in nm.
    Outputs:
        Mean i/i+4 distance or NaN.
    """

    if len(coords_nm) < 5:
        return float("nan")
    distances = [_distance(coords_nm[atom_index], coords_nm[atom_index + 4]) for atom_index in range(len(coords_nm) - 4)]
    return sum(distances) / len(distances)


def _centroid(coords_nm: list[list[float]]) -> list[float]:
    """Compute centroid coordinates.

    Inputs:
        coords_nm: Coordinates in nm.
    Outputs:
        Three-element centroid vector.
    """

    return [sum(atom_coords[dimension] for atom_coords in coords_nm) / len(coords_nm) for dimension in range(3)]


def _distance(first_coords: list[float], second_coords: list[float]) -> float:
    """Compute Euclidean distance between two 3D points.

    Inputs:
        first_coords: First coordinate vector.
        second_coords: Second coordinate vector.
    Outputs:
        Distance value.
    """

    return math.sqrt(sum((first_coords[dimension] - second_coords[dimension]) ** 2 for dimension in range(3)))


def _finite_or_nan(value: float) -> float:
    """Normalize feature values to finite floats or NaN.

    Inputs:
        value: Feature value.
    Outputs:
        Float value or NaN.
    """

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return numeric if math.isfinite(numeric) else float("nan")


def _representative_frames_for_job(
    candidate_id: str,
    md_job_id: str,
    job_record: dict[str, Any],
    rows: list[list[float]],
    time_grid: list[float],
) -> list[dict[str, Any]]:
    """Select representative frame metadata for one trajectory.

    Inputs:
        candidate_id: Candidate identifier.
        md_job_id: MD job identifier.
        job_record: Job usability record.
        rows: Feature rows for this job.
        time_grid: Frame time grid in ps.
    Outputs:
        Representative frame records.
    """

    if not rows:
        return []
    selected_indices = sorted(set([0, len(rows) // 2, len(rows) - 1]))
    records: list[dict[str, Any]] = []
    for frame_index in selected_indices:
        time_ps = time_grid[frame_index] if frame_index < len(time_grid) else float(frame_index)
        records.append(
            {
                "candidate_id": candidate_id,
                "md_job_id": md_job_id,
                "replicate_id": job_record.get("replicate_id"),
                "frame_index": frame_index,
                "time_ps": round(time_ps, 6),
                "selection_reason": "first_middle_last_frame",
                "feature_source": TRUE_TRAJECTORY_ANALYSIS,
            }
        )
    return records


def _select_global_representative_frames(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a compact global representative-frame list.

    Inputs:
        records: Per-job representative frame records.
    Outputs:
        Records sorted by job and frame index.
    """

    return sorted(records, key=lambda item: (str(item.get("md_job_id")), int(item.get("frame_index", 0) or 0)))


def _global_time_grid(job_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize time grids across jobs.

    Inputs:
        job_summaries: Per-job feature summaries.
    Outputs:
        Global time-grid summary.
    """

    all_times: list[float] = []
    for summary in job_summaries:
        all_times.extend(float(value) for value in summary.get("time_grid_ps", []))
    return _time_grid_summary(all_times)


def _time_grid_summary(time_grid: list[float]) -> dict[str, Any]:
    """Summarize a time grid.

    Inputs:
        time_grid: Time values in ps.
    Outputs:
        Count, min, max, and median-step summary.
    """

    if not time_grid:
        return {"count": 0, "min_ps": None, "max_ps": None, "median_step_ps": None}
    steps = [time_grid[index + 1] - time_grid[index] for index in range(len(time_grid) - 1)]
    return {
        "count": len(time_grid),
        "min_ps": round(min(time_grid), 6),
        "max_ps": round(max(time_grid), 6),
        "median_step_ps": round(sorted(steps)[len(steps) // 2], 6) if steps else None,
    }


def _feature_matrix_blockers(job_summaries: list[dict[str, Any]], npz_status: dict[str, Any]) -> list[dict[str, Any]]:
    """Build feature-matrix blockers from job and NPZ status.

    Inputs:
        job_summaries: Per-job feature summaries.
        npz_status: NPZ write status.
    Outputs:
        Blocker records.
    """

    blockers: list[dict[str, Any]] = []
    if not npz_status.get("written") and isinstance(npz_status.get("blocker"), dict):
        blockers.append(npz_status["blocker"])
    if not any(int(item.get("frame_count", 0) or 0) > 0 for item in job_summaries):
        blockers.append(
            make_blocker(
                "insufficient_sampling",
                "No real trajectory frames were extracted; downstream stages must use proxy fallback or record blockers.",
                details={"job_count": len(job_summaries)},
            )
        )
    for summary in job_summaries:
        if summary.get("feature_status") in {"blocked", "no_frames_after_filtering"}:
            blockers.extend(summary.get("blockers", []))
    return blockers


def _feature_units() -> dict[str, str]:
    """Return units for trajectory feature columns.

    Inputs:
        None.
    Outputs:
        Feature-name to unit mapping.
    """

    return {
        "ca_rmsd_to_first_nm": "nm",
        "ca_radius_of_gyration_nm": "nm",
        "ca_end_to_end_distance_nm": "nm",
        "ca_contact_mean_nm": "nm",
        "ca_contact_min_nm": "nm",
        "ca_contact_fraction_below_0_8nm": "fraction",
        "ca_i_i4_compaction_proxy": "nm",
        "potential_energy_kj_mol": "kJ/mol",
        "rmsd_xvg_nm": "nm",
        "rg_xvg_nm": "nm",
    }


def _blocker_reasons(blockers: list[Any]) -> list[str]:
    """Convert blocker dictionaries or strings to compact reasons.

    Inputs:
        blockers: Blocker payloads.
    Outputs:
        Machine-facing reason strings.
    """

    reasons: list[str] = []
    for blocker in blockers:
        if isinstance(blocker, dict):
            reason = blocker.get("blocker_class") or blocker.get("message")
            if reason:
                reasons.append(str(reason))
        elif blocker:
            reasons.append(str(blocker))
    return reasons


def _emit_progress(
    reporter: ProgressReporter | None,
    stage_step: str,
    message: str,
    elapsed_seconds: float | None,
    eta_status: str = "unknown",
    eta_seconds: float | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Emit progress through reporter or terminal fallback.

    Inputs:
        reporter: Optional ProgressReporter.
        stage_step: Step label.
        message: Progress message.
        elapsed_seconds: Optional elapsed seconds.
        eta_status: ETA status.
        eta_seconds: Optional estimated seconds remaining.
        details: Optional machine-readable progress details.
    Outputs:
        None.
    """

    if reporter is not None:
        reporter.emit(
            stage_step,
            message,
            elapsed_seconds=elapsed_seconds,
            eta_seconds=eta_seconds,
            eta_status=eta_status,
            details=details,
        )
    else:
        elapsed_text = f" elapsed={elapsed_seconds:.1f}s" if elapsed_seconds is not None else ""
        if eta_seconds is not None:
            eta_text = f"{eta_seconds:.1f}s"
        else:
            eta_text = eta_status
        print(f"[TrajectoryAnalysisAgent] step={stage_step}{elapsed_text} ETA={eta_text} {message}", flush=True)


def _trajectory_heartbeat_seconds(settings: dict[str, Any] | None = None) -> float:
    """Return the heartbeat interval for trajectory-analysis in-process work.

    Inputs:
        settings: Optional run settings. Production runs default to the global
            60-second heartbeat. Tests may lower
            `trajectory_analysis_heartbeat_seconds` in isolated runs.
    Outputs:
        Positive heartbeat interval in seconds.
    """

    settings = settings or {}
    raw_value = settings.get("trajectory_analysis_heartbeat_seconds", PROGRESS_HEARTBEAT_SECONDS)
    try:
        heartbeat_seconds = float(raw_value)
    except (TypeError, ValueError):
        heartbeat_seconds = float(PROGRESS_HEARTBEAT_SECONDS)
    if heartbeat_seconds <= 0:
        return float(PROGRESS_HEARTBEAT_SECONDS)
    return max(0.1, heartbeat_seconds)


class _InProcessHeartbeat:
    """Emit heartbeat progress while a synchronous trajectory-analysis step runs.

    Inputs:
        reporter: Optional progress reporter.
        stage_step: Current stage step.
        message: Human-readable heartbeat message.
        settings: Run settings containing heartbeat interval.
        started: Monotonic timestamp for elapsed time.
        details: Optional event details.
    Outputs:
        Context manager that starts and stops a daemon heartbeat thread.
    """

    def __init__(
        self,
        reporter: ProgressReporter | None,
        stage_step: str,
        message: str,
        settings: dict[str, Any],
        started: float,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.reporter = reporter
        self.stage_step = stage_step
        self.message = message
        self.settings = settings
        self.started = started
        self.details = details or {}
        self.interval = _trajectory_heartbeat_seconds(settings)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"{stage_step}_heartbeat", daemon=True)

    def __enter__(self) -> "_InProcessHeartbeat":
        """Start heartbeat emission for the wrapped synchronous step.

        Inputs:
            None.
        Outputs:
            This heartbeat context manager.
        """

        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """Stop heartbeat emission after the wrapped step completes.

        Inputs:
            exc_type: Exception type, when the wrapped step failed.
            exc: Exception instance, when the wrapped step failed.
            traceback: Exception traceback, when the wrapped step failed.
        Outputs:
            None.
        """

        self._stop_event.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        """Run the background heartbeat loop.

        Inputs:
            None.
        Outputs:
            None.
        """

        while not self._stop_event.wait(self.interval):
            elapsed = time.monotonic() - self.started
            _emit_progress(
                self.reporter,
                self.stage_step,
                self.message,
                elapsed,
                eta_status="unknown",
                details={
                    **self.details,
                    "heartbeat_kind": "in_process",
                    "heartbeat_seconds": self.interval,
                },
            )


def main(argv: list[str] | None = None) -> int:
    """Run the controlled trajectory-analysis CLI.

    Inputs:
        argv: Optional command-line arguments. Defaults to sys.argv.
    Outputs:
        Process return code. `plan-only` creates or validates schedule
        artifacts. `extract-features` reads real trajectory frames when
        dependencies and inputs exist. `project-dynamics` builds tICA/PCA/UMAP
        projection artifacts from the frame-level feature matrix.
        `derive-fes` derives occupancy-based FES/FEL basin labels from the
        projection artifacts. `derive-msm` derives lagged transition evidence
        and trajectory state labels from the true projection/FES artifacts.
    """

    parser = argparse.ArgumentParser(description="Run controlled trajectory-analysis helpers.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--iteration", required=True, type=int)
    parser.add_argument("--mode", choices=["plan-only", "extract-features", "project-dynamics", "derive-fes", "derive-msm"], default="plan-only")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    manifest_path = run_dir / "artifacts" / "trajectory_analysis" / f"iter_{args.iteration:03d}" / "trajectory_analysis_manifest.json"
    decision_path = run_dir / "artifacts" / "trajectory_analysis" / f"iter_{args.iteration:03d}" / "trajectory_analysis_decision.json"
    settings_path = run_dir / "config" / "run_settings.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    if args.mode == "extract-features":
        ctx = RunContext(run_id=run_dir.name, repo_root=run_dir.parents[1])
        reporter = ProgressReporter(ctx, "TrajectoryAnalysisAgent", args.iteration)
        payload = extract_frame_level_features(run_dir, args.iteration, manifest, settings, reporter)
        validation = validate_feature_matrix_payload(payload)
        print(
            json.dumps(
                {
                    "status": payload.get("feature_status"),
                    "validation": validation,
                    "paths": payload.get("paths", {}),
                    "mode": args.mode,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if validation.get("valid") else 2
    if args.mode == "project-dynamics":
        ctx = RunContext(run_id=run_dir.name, repo_root=run_dir.parents[1])
        reporter = ProgressReporter(ctx, "TrajectoryAnalysisAgent", args.iteration)
        payload = build_low_dimensional_projection(run_dir, args.iteration, None, settings, reporter)
        validation = validate_projection_payload(payload)
        print(
            json.dumps(
                {
                    "status": payload.get("projection_status"),
                    "validation": validation,
                    "paths": payload.get("paths", {}),
                    "mode": args.mode,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if validation.get("valid") else 2
    if args.mode == "derive-fes":
        ctx = RunContext(run_id=run_dir.name, repo_root=run_dir.parents[1])
        reporter = ProgressReporter(ctx, "TrajectoryAnalysisAgent", args.iteration)
        payload = build_trajectory_fes_summary(run_dir, args.iteration, None, None, settings, reporter)
        validation = validate_fes_summary_payload(payload)
        print(
            json.dumps(
                {
                    "status": payload.get("fes_status"),
                    "validation": validation,
                    "paths": payload.get("paths", {}),
                    "mode": args.mode,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if validation.get("valid") else 2
    if args.mode == "derive-msm":
        ctx = RunContext(run_id=run_dir.name, repo_root=run_dir.parents[1])
        reporter = ProgressReporter(ctx, "TrajectoryAnalysisAgent", args.iteration)
        payload = build_trajectory_msm_summary(run_dir, args.iteration, None, None, None, settings, reporter)
        validation = validate_msm_summary_payload(payload)
        print(
            json.dumps(
                {
                    "status": payload.get("msm_status"),
                    "validation": validation,
                    "paths": payload.get("paths", {}),
                    "mode": args.mode,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if validation.get("valid") else 2
    decision_payload = json.loads(decision_path.read_text(encoding="utf-8"))
    schedule = build_trajectory_analysis_schedule(run_dir, args.iteration, manifest, decision_payload, settings)
    validation = validate_trajectory_analysis_schedule(schedule)
    paths = write_trajectory_analysis_schedule(run_dir, schedule)
    print(
        json.dumps(
            {
                "status": schedule.get("schedule_status"),
                "validation": validation,
                "paths": paths,
                "mode": args.mode,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if validation.get("valid") else 2


def _extract_decision(decision_payload: dict[str, Any]) -> dict[str, Any]:
    """Extract the Agent decision body from a nested or flat payload.

    Inputs:
        decision_payload: Decision artifact payload or decision dictionary.
    Outputs:
        Flat decision dictionary.
    """

    if isinstance(decision_payload.get("decision"), dict):
        return dict(decision_payload["decision"])
    return dict(decision_payload)


def _normalize_command_plan(command_plan: list[Any], run_dir: Path | None = None) -> list[dict[str, Any]]:
    """Normalize Agent command suggestions into auditable command items.

    Inputs:
        command_plan: Agent-provided command strings or dictionaries.
        run_dir: Optional run directory used to resolve `RUN_DIR` placeholders.
    Outputs:
        List of command records with safety metadata and heartbeat policy.
    """

    commands: list[dict[str, Any]] = []
    for index, item in enumerate(command_plan or [], start=1):
        raw_command = item.get("command") if isinstance(item, dict) else str(item)
        if run_dir is not None:
            raw_command = raw_command.replace("RUN_DIR", str(run_dir))
        argv = _safe_split(raw_command)
        writes_forbidden = _mentions_forbidden_write_location(raw_command)
        allowed_to_execute = bool(argv) and not writes_forbidden and _is_controlled_analysis_command(argv)
        commands.append(
            {
                "command_id": f"trajectory_analysis_cmd_{index:03d}",
                "raw_command": raw_command,
                "argv": argv,
                "allowed_to_execute": allowed_to_execute,
                "uses_heartbeat": allowed_to_execute,
                "writes_to_forbidden_location": writes_forbidden,
                "runner": "run_with_progress" if allowed_to_execute else None,
                "reason": _command_reason(argv, writes_forbidden, allowed_to_execute),
            }
        )
    return commands


def _normalize_code_requests(targets: list[Any]) -> list[dict[str, Any]]:
    """Normalize controlled code-generation target requests.

    Inputs:
        targets: Agent-provided repo path strings.
    Outputs:
        List of target records with allow/deny decisions.
    """

    requests: list[dict[str, Any]] = []
    for target in targets or []:
        target_text = str(target)
        allowed = target_text in ALLOWED_CONTROLLED_CODE_TARGETS
        requests.append(
            {
                "target": target_text,
                "allowed": allowed,
                "reason": "allowed_controlled_repo_target" if allowed else "target_outside_controlled_scope",
            }
        )
    return requests


def _schedule_status(
    decision_status: str,
    effective_source: str | None,
    command_items: list[dict[str, Any]],
    code_requests: list[dict[str, Any]],
) -> str:
    """Compute the schedule status from contract facts and Agent decision.

    Inputs:
        decision_status: Agent decision status.
        effective_source: Contract-selected source.
        command_items: Normalized command plan.
        code_requests: Normalized code-generation target requests.
    Outputs:
        Schedule status string.
    """

    if effective_source != "true_trajectory_analysis":
        return "blocked_use_proxy_fallback"
    if decision_status == "needs_controlled_code_generation":
        return "awaiting_controlled_code_generation"
    if decision_status == "ready_to_run_true_analysis":
        if any(item.get("allowed_to_execute") for item in command_items):
            return "ready_to_execute_commands_when_enabled"
        if code_requests:
            return "awaiting_controlled_code_generation"
        return "blocked_missing_command_plan"
    if decision_status in {"dependency_blocked", "missing_or_failed_trajectories", "fallback_to_proxy_only"}:
        return "blocked_by_agent_decision"
    return "blocked_unknown_decision_status"


def _auto_execution_allowed(settings: dict[str, Any], schedule_status: str, command_items: list[dict[str, Any]]) -> bool:
    """Determine whether this schedule may execute commands automatically.

    Inputs:
        settings: Run settings.
        schedule_status: Derived schedule status.
        command_items: Normalized command plan.
    Outputs:
        True only when explicitly enabled and every scheduled command is safe.
    """

    if not bool(settings.get("trajectory_analysis_auto_execute", False)):
        return False
    if schedule_status != "ready_to_execute_commands_when_enabled":
        return False
    return bool(command_items) and all(item.get("allowed_to_execute") for item in command_items)


def _schedule_blockers(
    schedule_status: str,
    command_items: list[dict[str, Any]],
    code_requests: list[dict[str, Any]],
) -> list[str]:
    """Build schedule-level blockers without duplicating algorithm blockers.

    Inputs:
        schedule_status: Derived schedule status.
        command_items: Normalized command plan.
        code_requests: Normalized code-generation target requests.
    Outputs:
        List of blocker messages.
    """

    blockers: list[str] = []
    if schedule_status == "blocked_missing_command_plan":
        blockers.append("schedule_blocker: Agent marked true analysis ready but did not provide a controlled command plan.")
    for command in command_items:
        if command.get("writes_to_forbidden_location"):
            blockers.append(f"schedule_blocker: {command.get('command_id')} references a forbidden write location.")
        elif not command.get("allowed_to_execute"):
            blockers.append(f"schedule_blocker: {command.get('command_id')} is plan-only until it maps to controlled analysis code.")
    for request in code_requests:
        if not request.get("allowed"):
            blockers.append(f"schedule_blocker: requested code target is outside controlled scope: {request.get('target')}")
    if schedule_status == "awaiting_controlled_code_generation":
        blockers.append("schedule_blocker: controlled analysis implementation must be generated or verified before true execution.")
    return blockers


def _expected_outputs(decision: dict[str, Any], artifact_contract: dict[str, Any]) -> list[str]:
    """Merge Agent expected outputs with the deterministic artifact contract.

    Inputs:
        decision: Flat Agent decision dictionary.
        artifact_contract: Manifest artifact contract.
    Outputs:
        Sorted expected output path list.
    """

    outputs = set(str(item) for item in decision.get("expected_outputs", []) if item)
    required = artifact_contract.get("required", {})
    if isinstance(required, dict):
        outputs.update(str(item) for item in required.values())
    projections = artifact_contract.get("projection_candidates", {})
    if isinstance(projections, dict):
        outputs.update(str(item) for item in projections.values())
    return sorted(outputs)


def _safe_split(raw_command: str) -> list[str]:
    """Split a shell-like command string without raising on malformed input.

    Inputs:
        raw_command: Agent-provided command text.
    Outputs:
        Parsed argv list or an empty list when parsing fails.
    """

    try:
        return shlex.split(raw_command)
    except ValueError:
        return []


def _mentions_forbidden_write_location(raw_command: str) -> bool:
    """Detect command text that references forbidden script/write locations.

    Inputs:
        raw_command: Agent-provided command text.
    Outputs:
        True when a forbidden path prefix appears in the command.
    """

    normalized = raw_command.replace("\\", "/")
    return any(prefix in normalized for prefix in FORBIDDEN_WRITE_PREFIXES)


def _is_controlled_analysis_command(argv: list[str]) -> bool:
    """Check whether a command maps to controlled trajectory-analysis code.

    Inputs:
        argv: Parsed command argument vector.
    Outputs:
        True when the command is a repo-controlled Python analysis entry.
    """

    if any(value == "RUN_DIR" or "{real_run_id}" in value for value in argv):
        return False
    allowed_modes = {"extract-features", "project-dynamics", "derive-fes", "derive-msm"}
    executable = Path(argv[0]).name
    if len(argv) >= 3 and executable.startswith("python") and argv[1] == "-m":
        return argv[2] in {"project_tool.md.trajectory_analysis", "project_tool.evaluation.trajectory_dynamics"} and any(mode in argv for mode in allowed_modes)
    if len(argv) >= 2 and executable.startswith("python") and argv[1] in {".tool/md/trajectory_analysis.py", ".tool/evaluation/trajectory_dynamics.py"}:
        return any(mode in argv for mode in allowed_modes)
    return False


def _command_reason(argv: list[str], writes_forbidden: bool, allowed_to_execute: bool) -> str:
    """Explain the command safety decision.

    Inputs:
        argv: Parsed command argument vector.
        writes_forbidden: Whether forbidden writes were detected.
        allowed_to_execute: Final allow/deny decision.
    Outputs:
        Machine-readable reason string.
    """

    if writes_forbidden:
        return "command_mentions_forbidden_write_location"
    if allowed_to_execute:
        return "controlled_analysis_command_requires_heartbeat_runner"
    if not argv:
        return "command_not_parseable"
    return "command_is_plan_only_until_mapped_to_controlled_analysis_entrypoint"


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: defines controlled trajectory-analysis scheduling plus Phase 4B.4 frame-level feature extraction artifacts.
