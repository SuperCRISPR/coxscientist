from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from project_tool.md.gromacs_runner import build_gromacs_env
from project_tool.structure.mmcif import parse_mmcif_atoms


def analyze_md_jobs(run_dir: Path, iteration: int, md_run_summary: dict, protocol_bundle: dict, settings: dict) -> dict:
    """Analyze completed GROMACS jobs and emit compact physical labels.

    Inputs:
        run_dir: Run directory containing MD job artifacts.
        iteration: Current active-learning iteration.
        md_run_summary: GROMACS execution summary.
        protocol_bundle: Protocol bundle with candidate metadata.
        settings: Run settings with optional `gmx_command`.

    Outputs:
        Analysis summary with label records and per-job metric paths.
    """
    gmx = str(settings.get("gmx_command") or "gmx")
    env = build_gromacs_env(settings)
    jobs_by_id = {job.get("md_job_id", job["candidate_id"]): job for job in protocol_bundle.get("jobs", [])}
    labels: list[dict] = []
    job_reports: list[dict] = []
    for item in protocol_bundle.get("rejected_jobs", []):
        report, label = _preflight_rejection_report(run_dir, iteration, item)
        job_reports.append(report)
        labels.append(label)
    for run_job in md_run_summary.get("jobs", []):
        if run_job.get("status") == "skipped":
            continue
        manifest = jobs_by_id.get(run_job.get("md_job_id", run_job["candidate_id"]), {})
        report, label = _analyze_one_job(run_dir, iteration, run_job, manifest, gmx, env, settings)
        job_reports.append(report)
        if label:
            labels.append(label)
    candidate_summaries = _aggregate_candidate_summaries(job_reports)
    labels_dir = run_dir / "artifacts" / "physical_labels" / f"iter_{iteration:03d}"
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels_path = labels_dir / "physical_labels.jsonl"
    labels_path.write_text("".join(json.dumps(label, ensure_ascii=False) + "\n" for label in labels), encoding="utf-8")
    quality_report = _render_label_quality_report(iteration, job_reports, labels)
    quality_path = labels_dir / "label_quality_report.md"
    quality_path.write_text(quality_report, encoding="utf-8")
    summary = {
        "schema_version": "md-analysis-summary-v1",
        "iteration": iteration,
        "job_count": len(job_reports),
        "label_count": len(labels),
        "candidate_count": len(candidate_summaries),
        "labels_path": str(labels_path.relative_to(run_dir)),
        "label_quality_report": str(quality_path.relative_to(run_dir)),
        "jobs": job_reports,
        "candidate_summaries": candidate_summaries,
        "coverage": {
            "candidate_count": len(candidate_summaries),
            "replicate_job_count": len([item for item in job_reports if item.get("status") != "preflight_rejected"]),
            "succeeded_replicate_count": sum(1 for item in job_reports if item.get("status") == "succeeded"),
            "stable_replicate_count": sum(1 for item in job_reports if item.get("stable_after_relaxation")),
        },
    }
    summary_path = run_dir / "artifacts" / "md" / f"iter_{iteration:03d}" / "md_analysis_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _preflight_rejection_report(run_dir: Path, iteration: int, item: dict) -> tuple[dict, dict]:
    """Convert a pre-GROMACS rejection into a low-confidence physical label.

    Inputs:
        run_dir: Run directory containing artifacts.
        iteration: Current active-learning iteration.
        item: Rejection payload from the protocol bundle.
    Outputs:
        Job report and physical label describing the rejected candidate.
    """

    candidate_id = item.get("candidate_id", "unknown")
    analysis_rel = Path("artifacts") / "md" / f"iter_{iteration:03d}" / f"preflight_rejected_{candidate_id}" / "analysis"
    analysis_dir = run_dir / analysis_rel
    analysis_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "candidate_id": candidate_id,
        "md_job_id": item.get("md_job_id") or f"preflight_rejected_{candidate_id}",
        "status": "preflight_rejected",
        "reason": item.get("reason", "MD preflight rejected the candidate"),
        "stage": item.get("stage", "md_preflight"),
        "preflight": item.get("preflight", {}),
        "confidence": 0.2,
        "stable_after_relaxation": False,
    }
    metrics_path = analysis_dir / "md_metrics.json"
    report_path = analysis_dir / "trajectory_summary.md"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(_render_preflight_rejection_report(metrics), encoding="utf-8")
    report = {
        "candidate_id": candidate_id,
        "md_job_id": metrics.get("md_job_id", f"preflight_rejected_{candidate_id}"),
        "status": "preflight_rejected",
        "reason": metrics["reason"],
        "analysis_dir": str(analysis_rel),
        "metrics_path": str(metrics_path.relative_to(run_dir)),
        "trajectory_summary": str(report_path.relative_to(run_dir)),
        "confidence": metrics["confidence"],
        "stable_after_relaxation": False,
    }
    label = {
        "schema_version": "physical-label-v1",
        "iteration": iteration,
        "candidate_id": candidate_id,
        "md_job_id": item.get("md_job_id") or f"preflight_rejected_{candidate_id}",
        "label_type": "md_preflight_rejection",
        "labels": {
            "stable_after_relaxation": False,
            "md_failed": False,
            "md_preflight_rejected": True,
            "failure_reason": metrics["reason"][:1000],
            "preflight_metrics": item.get("preflight", {}).get("metrics", {}),
        },
        "quality": {
            "confidence": metrics["confidence"],
            "limitations": [
                "This label was emitted before GROMACS execution to prevent an unsafe or wasteful solvation job.",
                "It is negative physical-readiness evidence, not a trajectory-derived thermodynamic label.",
            ],
        },
        "paths": {
            "metrics": str(metrics_path.relative_to(run_dir)),
            "report": str(report_path.relative_to(run_dir)),
        },
    }
    return report, label


def _analyze_one_job(run_dir: Path, iteration: int, run_job: dict, manifest: dict, gmx: str, env: dict, settings: dict) -> tuple[dict, dict | None]:
    analysis_dir = run_dir / run_job["analysis_dir"]
    gromacs_dir = run_dir / run_job["gromacs_dir"]
    analysis_dir.mkdir(parents=True, exist_ok=True)
    if run_job.get("status") != "succeeded":
        md_job_id = run_job.get("md_job_id", f"job_{run_job['candidate_id']}")
        report = {
            "candidate_id": run_job["candidate_id"],
            "md_job_id": md_job_id,
            "replicate_id": run_job.get("replicate_id"),
            "status": "failed",
            "error": run_job.get("error", "unknown MD failure"),
            "analysis_dir": run_job["analysis_dir"],
            "confidence": _failure_confidence(run_job),
            "stable_after_relaxation": False,
        }
        report_path = analysis_dir / "trajectory_summary.md"
        metrics_path = analysis_dir / "md_metrics.json"
        metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report_path.write_text(_render_failed_report(report), encoding="utf-8")
        label = {
            "schema_version": "physical-label-v1",
            "iteration": iteration,
            "candidate_id": run_job["candidate_id"],
            "md_job_id": md_job_id,
            "label_type": "md_failure_summary",
            "labels": {
                "stable_after_relaxation": False,
                "md_failed": True,
                "failure_reason": run_job.get("error", "unknown MD failure")[:1000],
                "available_outputs": sorted(run_job.get("outputs", {}).keys()),
            },
            "quality": {
                "confidence": report["confidence"],
                "limitations": [
                    "The MD job failed before producing a complete production trajectory.",
                    "The failure is still useful as negative physical evidence for the selected initial structure or protocol.",
                ],
            },
            "paths": {
                "metrics": str(metrics_path.relative_to(run_dir)),
                "report": str(report_path.relative_to(run_dir)),
            },
        }
        return report, label

    start_atoms = parse_mmcif_atoms(run_dir / manifest["structure_path"])
    start_ca = [(atom.x, atom.y, atom.z) for atom in start_atoms if atom.atom_name == "CA"]
    metrics = {
        "candidate_id": run_job["candidate_id"],
        "md_job_id": run_job.get("md_job_id", f"job_{run_job['candidate_id']}"),
        "replicate_id": run_job.get("replicate_id"),
        "replicate_seed": run_job.get("replicate_seed"),
        "status": "succeeded",
        "sampling_length_ps": manifest.get("protocol", {}).get("production_ps", 0.0),
        "temperature_k": manifest.get("protocol", {}).get("temperature_k"),
        "pressure_bar": manifest.get("protocol", {}).get("pressure_bar"),
        "start_ca_count": len(start_ca),
        "start_radius_of_gyration": _radius_of_gyration(start_ca),
        "gromacs_outputs": run_job.get("outputs", {}),
    }
    metrics.update(_extract_energy_summary(gromacs_dir, analysis_dir, gmx, env, settings))
    metrics.update(_extract_trajectory_summary(gromacs_dir, analysis_dir, gmx, env, settings))
    metrics["confidence"] = _confidence(metrics)
    metrics["stable_after_relaxation"] = _stable_after_relaxation(metrics, settings)
    metrics_path = analysis_dir / "md_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = analysis_dir / "trajectory_summary.md"
    report_path.write_text(_render_success_report(metrics, manifest), encoding="utf-8")
    label = {
        "schema_version": "physical-label-v1",
        "iteration": iteration,
        "candidate_id": run_job["candidate_id"],
        "md_job_id": metrics["md_job_id"],
        "replicate_id": run_job.get("replicate_id"),
        "replicate_seed": run_job.get("replicate_seed"),
        "label_type": "replicated_unbiased_md_summary",
        "labels": {
            "stable_after_relaxation": metrics["stable_after_relaxation"],
            "sampling_length_ps": metrics["sampling_length_ps"],
            "potential_energy_status": metrics.get("potential_energy_status"),
            "potential_energy_initial": metrics.get("potential_energy_initial"),
            "potential_energy_final": metrics.get("potential_energy_final"),
            "potential_energy_trend": metrics.get("potential_energy_trend"),
            "trajectory_rmsd_status": metrics.get("trajectory_rmsd_status"),
            "trajectory_rmsd_final_nm": metrics.get("trajectory_rmsd_final_nm"),
            "trajectory_rmsd_drift_nm": metrics.get("trajectory_rmsd_drift_nm"),
            "trajectory_rg_status": metrics.get("trajectory_rg_status"),
            "trajectory_rg_final_nm": metrics.get("trajectory_rg_final_nm"),
            "start_radius_of_gyration": metrics["start_radius_of_gyration"],
        },
        "quality": {
            "confidence": metrics["confidence"],
            "limitations": [
                "Short unbiased MD labels are not converged free-energy estimates.",
                "Replicate consistency and conformation evidence decide whether a candidate is submission-supported.",
                "Trajectory interpretation depends on the selected force field, solvent model, and initial AI-generated structure.",
            ],
        },
        "paths": {
            "metrics": str(metrics_path.relative_to(run_dir)),
            "report": str(report_path.relative_to(run_dir)),
        },
    }
    report = {
        "candidate_id": run_job["candidate_id"],
        "md_job_id": metrics["md_job_id"],
        "replicate_id": run_job.get("replicate_id"),
        "status": "succeeded",
        "analysis_dir": run_job["analysis_dir"],
        "metrics_path": str(metrics_path.relative_to(run_dir)),
        "trajectory_summary": str(report_path.relative_to(run_dir)),
        "confidence": metrics["confidence"],
        "stable_after_relaxation": metrics["stable_after_relaxation"],
    }
    return report, label


def _extract_energy_summary(gromacs_dir: Path, analysis_dir: Path, gmx: str, env: dict, settings: dict) -> dict:
    edr = gromacs_dir / "md.edr"
    if not edr.exists():
        return {"potential_energy_status": "missing"}
    xvg = analysis_dir / "potential_energy.xvg"
    completed = _run_analysis_command(
        [gmx, "energy", "-f", str(edr), "-o", str(xvg)],
        env=env,
        input_text="Potential\n0\n",
        log_path=analysis_dir / "energy_command.log",
        timeout=_analysis_timeout(settings),
    )
    if completed is None:
        return {"potential_energy_status": "timeout"}
    if completed.returncode != 0 or not xvg.exists():
        return {"potential_energy_status": "unparsed", "energy_error": completed.stderr[-1000:]}
    values: list[float] = []
    for raw in xvg.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                values.append(float(parts[1]))
            except ValueError:
                continue
    if not values:
        return {"potential_energy_status": "empty"}
    initial = values[0]
    final = values[-1]
    trend = "decreasing_or_plateau" if final <= initial else "increasing"
    return {
        "potential_energy_status": "parsed",
        "potential_energy_initial": round(initial, 4),
        "potential_energy_final": round(final, 4),
        "potential_energy_delta": round(final - initial, 4),
        "potential_energy_trend": trend,
    }


def _extract_trajectory_summary(gromacs_dir: Path, analysis_dir: Path, gmx: str, env: dict, settings: dict) -> dict:
    """Extract best-effort RMSD and Rg trajectory diagnostics.

    Inputs:
        gromacs_dir: GROMACS job output directory.
        analysis_dir: Analysis output directory.
        gmx: GROMACS command.
        env: Subprocess environment.
    Outputs:
        Trajectory metric dictionary.
    """

    xtc = gromacs_dir / "md.xtc"
    tpr = gromacs_dir / "md.tpr"
    if not xtc.exists() or not tpr.exists():
        return {"trajectory_rmsd_status": "missing", "trajectory_rg_status": "missing"}
    rmsd_xvg = analysis_dir / "rmsd.xvg"
    rmsd_completed = _run_analysis_command(
        [gmx, "rms", "-s", str(tpr), "-f", str(xtc), "-o", str(rmsd_xvg)],
        env=env,
        input_text="Backbone\nBackbone\n",
        log_path=analysis_dir / "rmsd_command.log",
        timeout=_analysis_timeout(settings),
    )
    gyrate_xvg = analysis_dir / "gyrate.xvg"
    gyrate_completed = _run_analysis_command(
        [gmx, "gyrate", "-s", str(tpr), "-f", str(xtc), "-o", str(gyrate_xvg)],
        env=env,
        input_text="Protein\n",
        log_path=analysis_dir / "gyrate_command.log",
        timeout=_analysis_timeout(settings),
    )
    rmsd_values = _read_xvg_values(rmsd_xvg) if rmsd_completed and rmsd_completed.returncode == 0 else []
    rg_values = _read_xvg_values(gyrate_xvg) if gyrate_completed and gyrate_completed.returncode == 0 else []
    payload = {}
    if rmsd_values:
        payload.update(
            {
                "trajectory_rmsd_status": "parsed",
                "trajectory_rmsd_initial_nm": round(rmsd_values[0], 4),
                "trajectory_rmsd_final_nm": round(rmsd_values[-1], 4),
                "trajectory_rmsd_max_nm": round(max(rmsd_values), 4),
                "trajectory_rmsd_drift_nm": round(rmsd_values[-1] - rmsd_values[0], 4),
            }
        )
    else:
        payload["trajectory_rmsd_status"] = "unparsed"
    if rg_values:
        payload.update(
            {
                "trajectory_rg_status": "parsed",
                "trajectory_rg_initial_nm": round(rg_values[0], 4),
                "trajectory_rg_final_nm": round(rg_values[-1], 4),
                "trajectory_rg_drift_nm": round(rg_values[-1] - rg_values[0], 4),
            }
        )
    else:
        payload["trajectory_rg_status"] = "unparsed"
    return payload


def _run_analysis_command(command: list[str], input_text: str, env: dict, log_path: Path, timeout: int | None) -> subprocess.CompletedProcess | None:
    """Run a short GROMACS analysis command with bounded wait and logs.

    Inputs:
        command: GROMACS analysis argv.
        input_text: Interactive group-selection input.
        env: Subprocess environment.
        log_path: Destination command log.
        timeout: Timeout seconds, or None for indefinite wait.
    Outputs:
        Completed process, or None when the command timed out.
    """

    try:
        completed = subprocess.run(
            command,
            input=input_text,
            text=True,
            capture_output=True,
            env=env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(
            f"timeout_seconds={exc.timeout}\n[stdout]\n{_tail_text(exc.stdout)}\n[stderr]\n{_tail_text(exc.stderr)}\n",
            encoding="utf-8",
        )
        return None
    log_path.write_text(
        f"returncode={completed.returncode}\n[stdout]\n{completed.stdout}\n[stderr]\n{completed.stderr}\n",
        encoding="utf-8",
    )
    return completed


def _analysis_timeout(settings: dict) -> int | None:
    """Return the configured timeout for GROMACS analysis helpers.

    Inputs:
        settings: Run settings.
    Outputs:
        Timeout seconds, or None for indefinite wait.
    """

    value = int(settings.get("md_analysis_timeout_seconds", settings.get("md_wait_timeout_seconds", 172800)) or 0)
    return value if value > 0 else None


def _tail_text(value: str | bytes | None, limit: int = 4000) -> str:
    """Return a compact text tail for timeout diagnostics.

    Inputs:
        value: Subprocess output payload.
        limit: Maximum trailing characters.
    Outputs:
        Decoded text tail.
    """

    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-limit:]
    return value[-limit:]


def _read_xvg_values(path: Path) -> list[float]:
    """Read the second column of an XVG file.

    Inputs:
        path: XVG file path.
    Outputs:
        Numeric values from the second column.
    """

    if not path.exists():
        return []
    values = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            values.append(float(parts[1]))
        except ValueError:
            continue
    return values


def _stable_after_relaxation(metrics: dict, settings: dict) -> bool:
    """Decide whether one replicate remained stable after relaxation.

    Inputs:
        metrics: Replicate metrics.
        settings: Run settings with optional stability thresholds.
    Outputs:
        True when energy and trajectory diagnostics are compatible with stability.
    """

    if metrics["confidence"] < 0.35 or metrics.get("potential_energy_status") == "missing":
        return False
    rmsd_threshold = float(settings.get("md_stability_rmsd_threshold_nm", 0.4))
    if metrics.get("trajectory_rmsd_status") == "parsed" and float(metrics.get("trajectory_rmsd_final_nm", 0.0) or 0.0) > rmsd_threshold:
        return False
    drift_threshold = float(settings.get("md_stability_rg_drift_threshold_nm", 0.25))
    if metrics.get("trajectory_rg_status") == "parsed" and abs(float(metrics.get("trajectory_rg_drift_nm", 0.0) or 0.0)) > drift_threshold:
        return False
    return True


def _radius_of_gyration(coords: list[tuple[float, float, float]]) -> float:
    if not coords:
        return 0.0
    cx = sum(coord[0] for coord in coords) / len(coords)
    cy = sum(coord[1] for coord in coords) / len(coords)
    cz = sum(coord[2] for coord in coords) / len(coords)
    rg = math.sqrt(sum((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 for x, y, z in coords) / len(coords))
    return round(rg, 4)


def _confidence(metrics: dict) -> float:
    sampling_ps = float(metrics.get("sampling_length_ps") or 0.0)
    base = min(0.55, sampling_ps / 100.0)
    if metrics.get("potential_energy_status") == "parsed":
        base += 0.25
    if metrics.get("potential_energy_trend") == "decreasing_or_plateau":
        base += 0.1
    if metrics.get("trajectory_rmsd_status") == "parsed":
        base += 0.05
    if metrics.get("trajectory_rg_status") == "parsed":
        base += 0.05
    return round(max(0.0, min(0.9, base)), 4)


def _aggregate_candidate_summaries(job_reports: list[dict]) -> list[dict]:
    """Aggregate replicate reports into candidate-level summaries.

    Inputs:
        job_reports: Per-job analysis reports.
    Outputs:
        Candidate summary records.
    """

    grouped: dict[str, list[dict]] = {}
    for report in job_reports:
        grouped.setdefault(str(report.get("candidate_id")), []).append(report)
    summaries = []
    for candidate_id, reports in sorted(grouped.items()):
        executed = [item for item in reports if item.get("status") != "preflight_rejected"]
        succeeded = [item for item in reports if item.get("status") == "succeeded"]
        stable = [item for item in reports if item.get("stable_after_relaxation")]
        confidences = [float(item.get("confidence", 0.0) or 0.0) for item in reports]
        summaries.append(
            {
                "candidate_id": candidate_id,
                "replicate_count": len(executed),
                "succeeded_replicate_count": len(succeeded),
                "stable_replicate_count": len(stable),
                "stable_fraction": round(len(stable) / max(1, len(executed)), 4),
                "mean_confidence": round(sum(confidences) / max(1, len(confidences)), 4),
                "md_job_ids": [item.get("md_job_id") for item in reports],
            }
        )
    return summaries


def _failure_confidence(run_job: dict) -> float:
    outputs = set(run_job.get("outputs", {}))
    if {"em.gro", "nvt.gro", "md.tpr"} & outputs:
        return 0.25
    if "em.gro" in outputs:
        return 0.18
    return 0.1


def _render_failed_report(report: dict) -> str:
    return f"""# MD Trajectory Summary

Status: failed

Candidate: `{report.get("candidate_id")}`

Error:

```text
{report.get("error")}
```
"""


def _render_preflight_rejection_report(metrics: dict) -> str:
    return f"""# MD Preflight Rejection Summary

Status: preflight_rejected

Candidate: `{metrics.get("candidate_id")}`

Stage: `{metrics.get("stage")}`

Reason:

```text
{metrics.get("reason")}
```

The workflow rejected this candidate before GROMACS solvation to avoid an unsafe or wasteful resource request.
"""


def _render_success_report(metrics: dict, manifest: dict) -> str:
    return f"""# MD Trajectory Summary

- Candidate: `{metrics["candidate_id"]}`
- MD job: `{metrics.get("md_job_id")}`
- Protocol: `{manifest.get("protocol", {}).get("protocol_id")}`
- Force field: `{manifest.get("protocol", {}).get("force_field")}`
- Water model: `{manifest.get("protocol", {}).get("water_model")}`
- Production length: {metrics.get("sampling_length_ps")} ps
- Temperature: {metrics.get("temperature_k")} K
- Pressure: {metrics.get("pressure_bar")} bar
- Potential energy status: `{metrics.get("potential_energy_status")}`
- Potential energy trend: `{metrics.get("potential_energy_trend", "unknown")}`
- Trajectory RMSD status: `{metrics.get("trajectory_rmsd_status", "unknown")}`
- Final RMSD: {metrics.get("trajectory_rmsd_final_nm", "n/a")} nm
- Trajectory Rg status: `{metrics.get("trajectory_rg_status", "unknown")}`
- Final Rg: {metrics.get("trajectory_rg_final_nm", "n/a")} nm
- Start CA count: {metrics.get("start_ca_count")}
- Start radius of gyration: {metrics.get("start_radius_of_gyration")}
- Stable after relaxation: `{metrics.get("stable_after_relaxation")}`
- Label confidence: {metrics.get("confidence")}

These labels come from short unbiased MD and should guide iteration rather than be treated as experimental ground truth.
"""


def _render_label_quality_report(iteration: int, reports: list[dict], labels: list[dict]) -> str:
    succeeded = sum(1 for item in reports if item.get("status") == "succeeded")
    failed = sum(1 for item in reports if item.get("status") == "failed")
    lines = [
        f"# Physical Label Quality Report Iteration {iteration}",
        "",
        f"- MD jobs analyzed: {len(reports)}",
        f"- Succeeded jobs: {succeeded}",
        f"- Failed jobs: {failed}",
        f"- Labels emitted: {len(labels)}",
        f"- Candidate summaries: {len(_aggregate_candidate_summaries(reports))}",
        "",
        "## Interpretation",
        "",
        "The generated labels are simulation-derived physical evidence from the configured GROMACS protocol. They are not hidden competition GT and are not converged thermodynamic truth unless future runs prove convergence.",
        "",
        "## Jobs",
        "",
    ]
    for report in reports:
        lines.append(f"- `{report.get('candidate_id')}`: {report.get('status')}, confidence={report.get('confidence', 'n/a')}")
    return "\n".join(lines) + "\n"


# End of file: converts GROMACS outputs into compact MD metrics and physical labels.
