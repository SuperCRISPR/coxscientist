from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any


TRAJECTORY_ANALYSIS_SCHEMA_VERSION = "trajectory-analysis-manifest-v1"
TRAJECTORY_JOB_SCHEMA_VERSION = "trajectory-job-usability-v1"
TRAJECTORY_STATE_LABEL_SCHEMA_VERSION = "trajectory-state-label-v1"

USABLE_FOR_TRAJECTORY_ANALYSIS = "usable_for_trajectory_analysis"
MISSING_TRAJECTORY = "missing_trajectory"
DEPENDENCY_BLOCKED = "dependency_blocked"
FAILED_MD = "failed_md"
INSUFFICIENT_SAMPLING = "insufficient_sampling"

JOB_USABILITY_STATUSES = {
    USABLE_FOR_TRAJECTORY_ANALYSIS,
    MISSING_TRAJECTORY,
    DEPENDENCY_BLOCKED,
    FAILED_MD,
    INSUFFICIENT_SAMPLING,
}

TRUE_TRAJECTORY_ANALYSIS = "true_trajectory_analysis"
DETERMINISTIC_PROXY_FALLBACK = "deterministic_proxy_fallback"

BLOCKER_CLASSES = {
    "missing_trajectory",
    "missing_topology_or_tpr",
    "dependency_blocked",
    "failed_md",
    "skipped_md",
    "insufficient_sampling",
    "missing_md_summary",
    "empty_job_set",
}


def expected_trajectory_analysis_artifacts(iteration: int) -> dict[str, Any]:
    """Declare the Phase 4B trajectory-analysis artifact contract.

    Inputs:
        iteration: Active workflow iteration.
    Outputs:
        Dictionary of required and optional artifact paths, all run-relative.
    """

    output_dir = f"artifacts/trajectory_analysis/iter_{iteration:03d}"
    return {
        "output_dir": output_dir,
        "required": {
            "manifest": f"{output_dir}/trajectory_analysis_manifest.json",
            "feature_matrix_json": f"{output_dir}/trajectory_feature_matrix.json",
            "feature_matrix_npz": f"{output_dir}/trajectory_feature_matrix.npz",
            "fes_summary": f"{output_dir}/fes_summary.json",
            "msm_summary": f"{output_dir}/msm_summary.json",
            "state_labels": f"{output_dir}/trajectory_state_labels.jsonl",
            "report": f"{output_dir}/trajectory_analysis_report.md",
        },
        "projection_candidates": {
            "tica": f"{output_dir}/tica_projection.json",
            "pca": f"{output_dir}/pca_projection.json",
            "umap": f"{output_dir}/umap_projection.json",
        },
        "schema_versions": {
            "manifest": TRAJECTORY_ANALYSIS_SCHEMA_VERSION,
            "job_usability": TRAJECTORY_JOB_SCHEMA_VERSION,
            "state_label": TRAJECTORY_STATE_LABEL_SCHEMA_VERSION,
        },
        "source_semantics": {
            "true_artifacts_require_real_trajectory_frames": True,
            "proxy_fallback_must_not_be_labeled_true": True,
            "labels_must_record_source": [TRUE_TRAJECTORY_ANALYSIS, DETERMINISTIC_PROXY_FALLBACK],
        },
    }


def audit_trajectory_dependencies(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit optional dependencies needed for true trajectory analysis.

    Inputs:
        settings: Optional run settings with backend preferences.
    Outputs:
        Dependency report with readiness flags and explicit blockers.
    """

    settings = settings or {}
    modules = {
        "mdtraj": _module_available("mdtraj"),
        "MDAnalysis": _module_available("MDAnalysis"),
        "deeptime": _module_available("deeptime"),
        "pyemma": _module_available("pyemma"),
        "numpy": _module_available("numpy"),
        "sklearn": _module_available("sklearn"),
        "umap": _module_available("umap"),
    }
    trajectory_reader_available = modules["mdtraj"] or modules["MDAnalysis"]
    tica_available = modules["deeptime"] or modules["pyemma"]
    pca_available = modules["numpy"]
    projection_available = tica_available or pca_available or modules["umap"]
    npz_writer_available = modules["numpy"]
    blockers = []
    if not trajectory_reader_available:
        blockers.append(
            make_blocker(
                "dependency_blocked",
                "No trajectory reader dependency is importable; install mdtraj or MDAnalysis.",
                severity="error",
                recoverable=True,
            )
        )
    if not npz_writer_available:
        blockers.append(
            make_blocker(
                "dependency_blocked",
                "numpy is required to write trajectory_feature_matrix.npz.",
                severity="error",
                recoverable=True,
            )
        )
    if not projection_available:
        blockers.append(
            make_blocker(
                "dependency_blocked",
                "No tICA/PCA/UMAP projection backend is importable.",
                severity="error",
                recoverable=True,
            )
        )
    return {
        "schema_version": "trajectory-dependency-report-v1",
        "requested_backend": settings.get("trajectory_analysis_backend", "auto"),
        "modules": modules,
        "capabilities": {
            "trajectory_reader_available": trajectory_reader_available,
            "tica_available": tica_available,
            "pca_available": pca_available,
            "umap_available": modules["umap"],
            "projection_available": projection_available,
            "npz_writer_available": npz_writer_available,
            "true_trajectory_analysis_ready": trajectory_reader_available and projection_available and npz_writer_available,
        },
        "blockers": blockers,
    }


def make_blocker(blocker_class: str, message: str, severity: str = "error", recoverable: bool = True, details: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a normalized trajectory-analysis blocker record.

    Inputs:
        blocker_class: Machine-facing blocker class.
        message: Human-readable blocker reason.
        severity: Error severity, usually `error` or `warning`.
        recoverable: Whether another stage or dependency install can recover.
        details: Optional structured diagnostic payload.
    Outputs:
        Serializable blocker dictionary.
    """

    return {
        "schema_version": "trajectory-analysis-blocker-v1",
        "blocker_class": blocker_class if blocker_class in BLOCKER_CLASSES else "dependency_blocked",
        "severity": severity,
        "recoverable": bool(recoverable),
        "message": str(message),
        "details": details or {},
    }


def build_job_usability_record(
    run_dir: Path,
    iteration: int,
    run_job: dict[str, Any],
    protocol_job: dict[str, Any] | None = None,
    dependency_report: dict[str, Any] | None = None,
    min_frame_count: int | None = None,
) -> dict[str, Any]:
    """Build a per-MD-job usability record for trajectory analysis.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        run_job: Job record from `md_run_summary.json`.
        protocol_job: Optional matching job from `md_protocol_bundle.json`.
        dependency_report: Optional result from audit_trajectory_dependencies().
        min_frame_count: Optional frame-count gate when known before analysis.
    Outputs:
        Normalized job usability record with status and blockers.
    """

    protocol_job = protocol_job or {}
    dependency_report = dependency_report or {"capabilities": {"true_trajectory_analysis_ready": True}, "blockers": []}
    md_job_id = str(run_job.get("md_job_id") or protocol_job.get("md_job_id") or run_job.get("candidate_id") or "unknown")
    candidate_id = str(run_job.get("candidate_id") or protocol_job.get("candidate_id") or "unknown")
    outputs = run_job.get("outputs", {}) if isinstance(run_job.get("outputs", {}), dict) else {}
    gromacs_dir = _job_gromacs_dir(run_dir, run_job, protocol_job)
    inputs = _audit_job_inputs(run_dir, outputs, gromacs_dir)
    blockers: list[dict[str, Any]] = []
    status = USABLE_FOR_TRAJECTORY_ANALYSIS
    md_status = str(run_job.get("status") or "missing")

    if md_status != "succeeded":
        blocker_class = "skipped_md" if md_status == "skipped" else "failed_md"
        blockers.append(
            make_blocker(
                blocker_class,
                f"MD job status is {md_status}; true trajectory analysis requires a completed production MD job.",
                details={"md_status": md_status, "error": run_job.get("error"), "skip_reason": run_job.get("skip_reason")},
            )
        )
        status = FAILED_MD
    elif not inputs["trajectory"]["exists"]:
        blockers.append(
            make_blocker(
                "missing_trajectory",
                "No production trajectory file was found for this MD job.",
                details={"checked_paths": inputs["trajectory"]["checked_paths"]},
            )
        )
        status = MISSING_TRAJECTORY
    elif not inputs["run_input"]["exists"]:
        blockers.append(
            make_blocker(
                "missing_topology_or_tpr",
                "No production md.tpr file was found for trajectory alignment and atom selection.",
                details={"checked_paths": inputs["run_input"]["checked_paths"]},
            )
        )
        status = MISSING_TRAJECTORY
    elif min_frame_count is not None and _known_frame_count(run_job) is not None and int(_known_frame_count(run_job) or 0) < int(min_frame_count):
        blockers.append(
            make_blocker(
                "insufficient_sampling",
                "Known trajectory frame count is below the configured minimum.",
                details={"frame_count": _known_frame_count(run_job), "min_frame_count": min_frame_count},
            )
        )
        status = INSUFFICIENT_SAMPLING
    elif not dependency_report.get("capabilities", {}).get("true_trajectory_analysis_ready", False):
        blockers.extend(dependency_report.get("blockers", []))
        status = DEPENDENCY_BLOCKED

    return {
        "schema_version": TRAJECTORY_JOB_SCHEMA_VERSION,
        "iteration": int(iteration),
        "candidate_id": candidate_id,
        "md_job_id": md_job_id,
        "replicate_id": run_job.get("replicate_id", protocol_job.get("replicate_id")),
        "replicate_seed": run_job.get("replicate_seed", protocol_job.get("replicate_seed")),
        "md_stage_id": run_job.get("md_stage_id", protocol_job.get("md_stage_id")),
        "md_status": md_status,
        "usability_status": status,
        "usable_for_true_trajectory_analysis": status == USABLE_FOR_TRAJECTORY_ANALYSIS,
        "source_paths": inputs,
        "protocol": {
            "sampling_length_ps": protocol_job.get("protocol", {}).get("production_ps"),
            "temperature_k": protocol_job.get("protocol", {}).get("temperature_k"),
            "pressure_bar": protocol_job.get("protocol", {}).get("pressure_bar"),
            "force_field": protocol_job.get("protocol", {}).get("force_field"),
            "water_model": protocol_job.get("protocol", {}).get("water_model"),
        },
        "blockers": blockers,
        "must_not_mark_true_trajectory_analysis": status != USABLE_FOR_TRAJECTORY_ANALYSIS,
    }


def build_trajectory_analysis_manifest(
    run_dir: Path,
    iteration: int,
    md_run_summary: dict[str, Any],
    protocol_bundle: dict[str, Any],
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Phase 4B trajectory-analysis manifest contract.

    Inputs:
        run_dir: Active run directory.
        iteration: Active workflow iteration.
        md_run_summary: Parsed `md_run_summary.json`.
        protocol_bundle: Parsed `md_protocol_bundle.json`.
        settings: Optional run settings and trajectory-analysis thresholds.
    Outputs:
        Serializable manifest that later agents can write and consume.
    """

    settings = settings or {}
    dependencies = audit_trajectory_dependencies(settings)
    protocol_jobs = _protocol_jobs_by_id(protocol_bundle)
    min_frame_count = settings.get("trajectory_analysis_min_frame_count")
    job_records = [
        build_job_usability_record(
            run_dir,
            iteration,
            run_job,
            protocol_jobs.get(str(run_job.get("md_job_id") or run_job.get("candidate_id") or "")),
            dependency_report=dependencies,
            min_frame_count=int(min_frame_count) if min_frame_count is not None else None,
        )
        for run_job in md_run_summary.get("jobs", [])
    ]
    for rejected in protocol_bundle.get("rejected_jobs", []):
        job_records.append(_protocol_rejection_record(iteration, rejected))
    counts = _count_job_statuses(job_records)
    fallback_policy = build_fallback_policy(job_records, dependencies)
    artifact_contract = expected_trajectory_analysis_artifacts(iteration)
    return {
        "schema_version": TRAJECTORY_ANALYSIS_SCHEMA_VERSION,
        "iteration": int(iteration),
        "created_by": "TrajectoryAnalysisAgent",
        "analysis_scope": "trajectory_dynamics_contract",
        "source_inputs": {
            "md_run_summary": f"artifacts/md/iter_{iteration:03d}/md_run_summary.json",
            "md_protocol_bundle": f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json",
            "historical_review_supported": True,
        },
        "artifact_contract": artifact_contract,
        "dependency_report": dependencies,
        "job_usability": job_records,
        "job_status_counts": counts,
        "fallback_policy": fallback_policy,
        "analysis_status": _manifest_status(counts, fallback_policy),
        "label_contract": trajectory_state_label_contract(),
        "blockers": _manifest_blockers(job_records, fallback_policy),
        "must_not_mark_true_trajectory_analysis": fallback_policy["effective_source"] != TRUE_TRAJECTORY_ANALYSIS,
    }


def build_fallback_policy(job_records: list[dict[str, Any]], dependency_report: dict[str, Any]) -> dict[str, Any]:
    """Build the true-analysis versus deterministic-proxy fallback policy.

    Inputs:
        job_records: Per-job usability records.
        dependency_report: Optional dependency readiness report.
    Outputs:
        Policy dictionary that prevents proxy artifacts from being mislabeled true.
    """

    usable_count = sum(1 for record in job_records if record.get("usability_status") == USABLE_FOR_TRAJECTORY_ANALYSIS)
    blockers = dependency_report.get("blockers", []) if not dependency_report.get("capabilities", {}).get("true_trajectory_analysis_ready", False) else []
    if usable_count > 0 and not blockers:
        effective_source = TRUE_TRAJECTORY_ANALYSIS
        reason = "usable_trajectories_and_dependencies_available"
    elif usable_count == 0:
        effective_source = DETERMINISTIC_PROXY_FALLBACK
        reason = "no_usable_trajectory_jobs"
    else:
        effective_source = DETERMINISTIC_PROXY_FALLBACK
        reason = "trajectory_analysis_dependencies_blocked"
    return {
        "schema_version": "trajectory-fallback-policy-v1",
        "requested_primary_source": TRUE_TRAJECTORY_ANALYSIS,
        "effective_source": effective_source,
        "fallback_source": DETERMINISTIC_PROXY_FALLBACK,
        "fallback_allowed": True,
        "fallback_reason": reason,
        "usable_trajectory_job_count": usable_count,
        "dependency_blocker_count": len(blockers),
        "must_not_mark_proxy_as_true": effective_source != TRUE_TRAJECTORY_ANALYSIS,
        "label_source_precedence": [TRUE_TRAJECTORY_ANALYSIS, DETERMINISTIC_PROXY_FALLBACK],
    }


def trajectory_state_label_contract() -> dict[str, Any]:
    """Declare the trajectory-derived state label schema contract.

    Inputs:
        None.
    Outputs:
        Serializable schema contract for downstream physical labels/training.
    """

    return {
        "schema_version": TRAJECTORY_STATE_LABEL_SCHEMA_VERSION,
        "required_fields": [
            "schema_version",
            "iteration",
            "candidate_id",
            "md_job_id",
            "label_source",
            "state_id",
            "frame_support",
            "trajectory_features",
            "projection",
            "fes",
            "msm",
            "derived_labels",
            "quality",
            "paths",
        ],
        "allowed_label_sources": [TRUE_TRAJECTORY_ANALYSIS, DETERMINISTIC_PROXY_FALLBACK],
        "derived_label_fields": [
            "stable_basin",
            "unstable",
            "transition",
            "near_fel_minimum",
            "high_uncertainty",
            "insufficient_sampling",
        ],
        "quality_fields": [
            "confidence",
            "sampling_support",
            "replicate_agreement",
            "limitations",
            "blockers",
        ],
    }


def validate_trajectory_analysis_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate a trajectory-analysis manifest at schema-contract level.

    Inputs:
        manifest: Parsed manifest dictionary.
    Outputs:
        Validation report with errors, warnings, and validity flag.
    """

    errors: list[str] = []
    warnings: list[str] = []
    if manifest.get("schema_version") != TRAJECTORY_ANALYSIS_SCHEMA_VERSION:
        errors.append("invalid_or_missing_manifest_schema_version")
    if "artifact_contract" not in manifest:
        errors.append("missing_artifact_contract")
    if "fallback_policy" not in manifest:
        errors.append("missing_fallback_policy")
    for record in manifest.get("job_usability", []):
        status = record.get("usability_status")
        if status not in JOB_USABILITY_STATUSES:
            errors.append(f"invalid_job_usability_status:{status}")
        if status != USABLE_FOR_TRAJECTORY_ANALYSIS and not record.get("blockers"):
            warnings.append(f"job_without_blocker:{record.get('md_job_id')}")
    fallback = manifest.get("fallback_policy", {})
    if fallback.get("effective_source") == DETERMINISTIC_PROXY_FALLBACK and not fallback.get("must_not_mark_proxy_as_true", True):
        errors.append("proxy_fallback_can_be_mislabeled_true")
    return {
        "schema_version": "trajectory-analysis-manifest-validation-v1",
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "job_count": len(manifest.get("job_usability", [])),
    }


def render_trajectory_contract_report(manifest: dict[str, Any]) -> str:
    """Render a concise Markdown report for the trajectory contract.

    Inputs:
        manifest: Trajectory-analysis manifest dictionary.
    Outputs:
        Markdown report text.
    """

    fallback = manifest.get("fallback_policy", {})
    counts = manifest.get("job_status_counts", {})
    lines = [
        f"# Trajectory Analysis Contract Iteration {manifest.get('iteration')}",
        "",
        f"- Schema: `{manifest.get('schema_version')}`",
        f"- Analysis status: `{manifest.get('analysis_status')}`",
        f"- Requested source: `{fallback.get('requested_primary_source')}`",
        f"- Effective source: `{fallback.get('effective_source')}`",
        f"- Fallback reason: `{fallback.get('fallback_reason')}`",
        f"- Job status counts: `{json.dumps(counts, sort_keys=True)}`",
        "",
        "## Blockers",
        "",
    ]
    blockers = manifest.get("blockers", [])
    if blockers:
        for blocker in blockers:
            lines.append(f"- `{blocker.get('blocker_class')}`: {blocker.get('message')}")
    else:
        lines.append("- None at contract-audit level.")
    lines.extend(["", "## Artifact Contract", ""])
    required = manifest.get("artifact_contract", {}).get("required", {})
    for name, path in required.items():
        lines.append(f"- `{name}`: `{path}`")
    lines.append("")
    return "\n".join(lines)


def write_trajectory_analysis_manifest(run_dir: Path, manifest: dict[str, Any]) -> dict[str, str]:
    """Write trajectory manifest and contract report to the run directory.

    Inputs:
        run_dir: Active run directory.
        manifest: Trajectory-analysis manifest dictionary.
    Outputs:
        Run-relative paths for the manifest and report.
    """

    artifacts = manifest.get("artifact_contract", {}).get("required", {})
    manifest_path = run_dir / artifacts.get("manifest", f"artifacts/trajectory_analysis/iter_{int(manifest.get('iteration', 0)):03d}/trajectory_analysis_manifest.json")
    report_path = run_dir / artifacts.get("report", f"artifacts/trajectory_analysis/iter_{int(manifest.get('iteration', 0)):03d}/trajectory_analysis_report.md")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_trajectory_contract_report(manifest), encoding="utf-8")
    return {"manifest": str(manifest_path.relative_to(run_dir)), "report": str(report_path.relative_to(run_dir))}


def _module_available(name: str) -> bool:
    """Check whether an optional module can be imported without importing it.

    Inputs:
        name: Python module name.
    Outputs:
        True when importlib can find the module spec.
    """

    return importlib.util.find_spec(name) is not None


def _job_gromacs_dir(run_dir: Path, run_job: dict[str, Any], protocol_job: dict[str, Any]) -> Path | None:
    """Resolve a GROMACS job directory from run and protocol metadata.

    Inputs:
        run_dir: Active run directory.
        run_job: MD run summary job record.
        protocol_job: Matching protocol bundle job record.
    Outputs:
        Absolute GROMACS directory path or None.
    """

    relative = run_job.get("gromacs_dir") or protocol_job.get("gromacs_dir")
    if not relative:
        return None
    return run_dir / str(relative)


def _audit_job_inputs(run_dir: Path, outputs: dict[str, Any], gromacs_dir: Path | None) -> dict[str, Any]:
    """Audit run-relative and conventional GROMACS input paths for one job.

    Inputs:
        run_dir: Active run directory.
        outputs: Output map from the MD run summary.
        gromacs_dir: Optional job GROMACS directory.
    Outputs:
        Path audit dictionary for required and optional inputs.
    """

    return {
        "trajectory": _first_existing_path(run_dir, outputs, gromacs_dir, ["md.xtc", "md.trr"]),
        "run_input": _first_existing_path(run_dir, outputs, gromacs_dir, ["md.tpr"]),
        "topology": _first_existing_path(run_dir, outputs, gromacs_dir, ["topol.top"]),
        "energy": _first_existing_path(run_dir, outputs, gromacs_dir, ["md.edr"]),
        "md_log": _first_existing_path(run_dir, outputs, gromacs_dir, ["md.log"]),
        "commands_log": _first_existing_path(run_dir, outputs, gromacs_dir, ["commands.log"]),
    }


def _first_existing_path(run_dir: Path, outputs: dict[str, Any], gromacs_dir: Path | None, names: list[str]) -> dict[str, Any]:
    """Find the first existing job path from explicit outputs or conventions.

    Inputs:
        run_dir: Active run directory.
        outputs: Output map from the MD run summary.
        gromacs_dir: Optional job GROMACS directory.
        names: Candidate file names in priority order.
    Outputs:
        Path existence audit payload.
    """

    checked_paths: list[str] = []
    for name in names:
        explicit = outputs.get(name)
        if explicit:
            explicit_path = run_dir / str(explicit)
            checked_paths.append(_safe_relative(explicit_path, run_dir))
            if explicit_path.exists():
                return {"exists": True, "path": _safe_relative(explicit_path, run_dir), "checked_paths": checked_paths}
        if gromacs_dir is not None:
            conventional_path = gromacs_dir / name
            checked_paths.append(_safe_relative(conventional_path, run_dir))
            if conventional_path.exists():
                return {"exists": True, "path": _safe_relative(conventional_path, run_dir), "checked_paths": checked_paths}
    return {"exists": False, "path": None, "checked_paths": checked_paths}


def _safe_relative(path: Path, run_dir: Path) -> str:
    """Return a run-relative path when possible.

    Inputs:
        path: Path to format.
        run_dir: Active run directory.
    Outputs:
        String path, preferably relative to run_dir.
    """

    try:
        return str(path.relative_to(run_dir))
    except ValueError:
        return str(path)


def _known_frame_count(run_job: dict[str, Any]) -> int | None:
    """Read a precomputed frame count from a job record when available.

    Inputs:
        run_job: MD run summary job record.
    Outputs:
        Integer frame count or None when not known yet.
    """

    for key in ("trajectory_frame_count", "frame_count", "n_frames"):
        value = run_job.get(key)
        if value is not None:
            return int(value)
    return None


def _protocol_jobs_by_id(protocol_bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index protocol-bundle jobs by MD job ID and candidate ID.

    Inputs:
        protocol_bundle: Parsed MD protocol bundle.
    Outputs:
        Mapping from stable job/candidate IDs to protocol job dictionaries.
    """

    jobs: dict[str, dict[str, Any]] = {}
    for job in protocol_bundle.get("jobs", []):
        for key in (job.get("md_job_id"), job.get("candidate_id")):
            if key:
                jobs[str(key)] = job
    return jobs


def _protocol_rejection_record(iteration: int, rejected: dict[str, Any]) -> dict[str, Any]:
    """Convert a protocol-level rejection into a trajectory blocker record.

    Inputs:
        iteration: Active workflow iteration.
        rejected: Rejected protocol job payload.
    Outputs:
        Job usability record marked as failed_md.
    """

    candidate_id = str(rejected.get("candidate_id") or "unknown")
    md_job_id = str(rejected.get("md_job_id") or f"preflight_rejected_{candidate_id}")
    return {
        "schema_version": TRAJECTORY_JOB_SCHEMA_VERSION,
        "iteration": int(iteration),
        "candidate_id": candidate_id,
        "md_job_id": md_job_id,
        "replicate_id": rejected.get("replicate_id"),
        "replicate_seed": rejected.get("replicate_seed"),
        "md_stage_id": rejected.get("md_stage_id"),
        "md_status": "preflight_rejected",
        "usability_status": FAILED_MD,
        "usable_for_true_trajectory_analysis": False,
        "source_paths": {},
        "protocol": {},
        "blockers": [
            make_blocker(
                "failed_md",
                "Protocol preflight rejected this job before production MD.",
                details={"reason": rejected.get("reason"), "stage": rejected.get("stage")},
            )
        ],
        "must_not_mark_true_trajectory_analysis": True,
    }


def _count_job_statuses(job_records: list[dict[str, Any]]) -> dict[str, int]:
    """Count trajectory job usability statuses.

    Inputs:
        job_records: Per-job usability records.
    Outputs:
        Count dictionary including all known statuses.
    """

    counts = {status: 0 for status in sorted(JOB_USABILITY_STATUSES)}
    for record in job_records:
        status = record.get("usability_status")
        counts[str(status)] = counts.get(str(status), 0) + 1
    counts["total"] = len(job_records)
    return counts


def _manifest_status(counts: dict[str, int], fallback_policy: dict[str, Any]) -> str:
    """Compute the manifest execution-readiness status.

    Inputs:
        counts: Job status count dictionary.
        fallback_policy: Fallback policy dictionary.
    Outputs:
        Manifest status string.
    """

    if counts.get("total", 0) == 0:
        return "blocked_empty_md_job_set"
    if fallback_policy.get("effective_source") == TRUE_TRAJECTORY_ANALYSIS:
        return "ready_for_true_trajectory_analysis"
    return "fallback_to_deterministic_proxy_required"


def _manifest_blockers(job_records: list[dict[str, Any]], fallback_policy: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect manifest-level blockers from job records and fallback policy.

    Inputs:
        job_records: Per-job usability records.
        fallback_policy: Fallback policy dictionary.
    Outputs:
        Normalized blocker list.
    """

    blockers: list[dict[str, Any]] = []
    if not job_records:
        blockers.append(make_blocker("empty_job_set", "No MD jobs are available for trajectory analysis.", recoverable=True))
    for record in job_records:
        blockers.extend(record.get("blockers", []))
    if fallback_policy.get("effective_source") != TRUE_TRAJECTORY_ANALYSIS:
        blockers.append(
            make_blocker(
                "missing_trajectory",
                "Trajectory-derived labels are not currently available; downstream stages must use deterministic proxy fallback if allowed.",
                severity="warning",
                recoverable=True,
                details={"fallback_reason": fallback_policy.get("fallback_reason")},
            )
        )
    return blockers


# End of file: defines trajectory-analysis schemas, blockers, and artifact contracts for Phase 4B workflow agents.
