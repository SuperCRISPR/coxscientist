from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path

from project_tool.evaluation.metrics import load_structure_manifest
from project_tool.md.preflight import md_preflight_thresholds
from project_tool.md.preflight import preflight_structure_for_md
from project_tool.md.preflight import summarize_rejection
from project_tool.structure.mmcif import parse_mmcif_atoms


def build_md_query_batch(run_dir: Path, iteration: int, settings: dict) -> dict:
    """Select high-value structure candidates for real MD simulation.

    Inputs:
        run_dir: Run directory containing the structure manifest and metrics.
        iteration: Current active-learning iteration.
        settings: Run settings including MD budget and protocol constraints.

    Outputs:
        A serializable md-query-batch payload with selected candidates and reasons.
    """
    manifest = load_structure_manifest(run_dir)
    metrics_path = run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    validation_by_path = {
        item.get("cif_path", ""): item
        for item in metrics.get("validations", [])
    }
    raw_max_jobs = int(settings.get("md_max_jobs", 0) or 0)
    max_jobs = raw_max_jobs if raw_max_jobs > 0 else None
    coverage_policy = str(settings.get("md_coverage_policy", "all_valid_candidates"))
    replicates_per_candidate = max(1, int(settings.get("md_replicates_per_candidate", 2)))
    min_coverage_fraction = float(settings.get("md_min_required_coverage_fraction", 1.0))
    base_dt_ps = float(settings.get("md_dt_ps", 0.002))
    production_ps = max(base_dt_ps, float(settings.get("md_production_ps", 10000.0)))
    output_interval_steps = max(1, int(settings.get("md_output_interval_steps", 5000)))
    temperature_k = max(250.0, float(settings.get("md_temperature_k", 300.0)))
    pressure_bar = max(0.1, float(settings.get("md_pressure_bar", 1.0)))
    rmsd_cluster_threshold = max(0.1, float(settings.get("md_cluster_rmsd_threshold_angstrom", 2.5)))
    candidates: list[dict] = []
    rejected_candidates: list[dict] = []
    cluster_aware = bool(settings.get("md_cluster_aware_selection", True))
    max_clusters_per_problem = max(1, int(settings.get("md_max_clusters_per_problem", 10)))
    for record in manifest.records:
        structure_path = run_dir / record.cif_path
        validation = validation_by_path.get(str(structure_path), {})
        if validation and not validation.get("valid", False):
            rejected_candidates.append(
                {
                    "candidate_id": _candidate_id(record),
                    "problem_id": record.problem_id,
                    "conformer_id": record.conformer_id,
                    "structure_path": record.cif_path,
                    "stage": "structure_validation",
                    "reason": "; ".join(validation.get("errors", []) or ["structure validation failed"]),
                    "validation": validation,
                }
            )
            continue
        score_parts = _score_candidate(run_dir, record, metrics)
        historical_md_evidence = _historical_md_evidence(run_dir, record)
        coverage_gap = _coverage_gap_signal(historical_md_evidence)
        score_parts["historical_md_evidence"] = historical_md_evidence
        score_parts["coverage_gap"] = coverage_gap
        score_parts["total_score"] = round(min(1.0, float(score_parts["total_score"]) + 0.08 * coverage_gap), 4)
        protocol = decide_protocol(record.sequence_length, score_parts, settings)
        md_stage_plan = build_short_then_long_plan(protocol, score_parts, settings)
        preflight = preflight_structure_for_md(
            structure_path,
            settings,
            protocol=protocol,
            candidate_id=_candidate_id(record),
        )
        if not preflight["valid_for_md"]:
            rejected_candidates.append(
                {
                    "candidate_id": _candidate_id(record),
                    "problem_id": record.problem_id,
                    "conformer_id": record.conformer_id,
                    "structure_path": record.cif_path,
                    "stage": "md_resource_preflight",
                    "reason": summarize_rejection(preflight),
                    "preflight": preflight,
                }
            )
            continue
        candidates.append(
            {
                "candidate_id": _candidate_id(record),
                "problem_id": record.problem_id,
                "conformer_id": record.conformer_id,
                "structure_path": record.cif_path,
                "selection_score": score_parts["total_score"],
                "score_components": score_parts,
                "reason": _selection_reason(score_parts),
                "md_preflight": preflight,
                "protocol": {
                    **protocol,
                    "production_ps": production_ps,
                    "output_interval_steps": output_interval_steps,
                    "temperature_k": temperature_k,
                    "pressure_bar": pressure_bar,
                },
                "md_stage_plan": md_stage_plan,
            }
        )
    candidates.sort(key=_candidate_priority_key, reverse=True)
    cluster_report = _assign_selection_clusters(
        run_dir,
        candidates,
        max_clusters_per_problem,
        rmsd_cluster_threshold,
    ) if cluster_aware else {}
    selection_candidates = _cluster_representatives(candidates) if cluster_aware else candidates
    selection_candidates = _coverage_first_candidate_order(selection_candidates)
    selection_order_report = _selection_order_report(selection_candidates)
    selected, uncovered, budget = _apply_coverage_policy(
        candidates=selection_candidates,
        max_jobs=max_jobs,
        coverage_policy=coverage_policy,
        replicates_per_candidate=replicates_per_candidate,
        min_coverage_fraction=min_coverage_fraction,
    )
    selected_replicate_job_count = sum(int(item.get("replicate_count", 1)) for item in selected)
    selected_md_stage_job_count = sum(
        int(item.get("replicate_count", 1)) * _planned_stage_count(item)
        for item in selected
    )
    expected_replicate_job_count = len(selection_candidates) * replicates_per_candidate
    candidate_coverage_fraction = len(selected) / max(1, len(selection_candidates))
    replicate_coverage_fraction = selected_replicate_job_count / max(1, expected_replicate_job_count)
    under_replicated_candidates = [
        _under_replicated_record(item, replicates_per_candidate)
        for item in selected
        if int(item.get("replicate_count", 1)) < replicates_per_candidate
    ]
    coverage_report = {
        "schema_version": "md-coverage-report-v1",
        "iteration": iteration,
        "coverage_policy": coverage_policy,
        "eligible_candidate_count": len(candidates),
        "eligible_cluster_count": len(selection_candidates),
        "selected_candidate_count": len(selected),
        "selected_replicate_job_count": selected_replicate_job_count,
        "selected_md_stage_job_count": selected_md_stage_job_count,
        "expected_replicate_job_count": expected_replicate_job_count,
        "rejected_candidate_count": len(rejected_candidates),
        "uncovered_candidate_count": len(uncovered),
        "coverage_fraction": round(candidate_coverage_fraction, 4),
        "candidate_coverage_fraction": round(candidate_coverage_fraction, 4),
        "replicate_coverage_fraction": round(replicate_coverage_fraction, 4),
        "replicate_coverage_incomplete": bool(selected_replicate_job_count < expected_replicate_job_count),
        "under_replicated_candidate_count": len(under_replicated_candidates),
        "under_replicated_candidates": under_replicated_candidates,
        "min_required_coverage_fraction": min_coverage_fraction,
        "coverage_incomplete": bool(
            uncovered
            or candidate_coverage_fraction < min_coverage_fraction
            or selected_replicate_job_count < expected_replicate_job_count
        ),
        "uncovered_candidates": uncovered,
        "budget": budget,
        "cluster_aware_selection": cluster_aware,
        "max_clusters_per_problem": max_clusters_per_problem,
        "cluster_report": cluster_report,
        "selection_order_report": selection_order_report,
        "hard_cap_coverage_loss": budget.get("hard_cap_coverage_loss", {}),
    }
    return {
        "schema_version": "md-query-batch-v1",
        "iteration": iteration,
        "selection_policy": "cluster_aware_md_coverage_v4" if cluster_aware else "all_valid_candidate_md_coverage_v3",
        "budget": {
            "max_jobs": max_jobs,
            "max_jobs_is_hard_cap": max_jobs is not None,
            "coverage_policy": coverage_policy,
            "replicates_per_candidate": replicates_per_candidate,
            "estimated_selected_md_jobs": coverage_report["selected_replicate_job_count"],
            "estimated_selected_md_stage_jobs": coverage_report["selected_md_stage_job_count"],
            "production_ps": production_ps,
            "temperature_k": temperature_k,
            "pressure_bar": pressure_bar,
            "md_preflight_thresholds": md_preflight_thresholds(settings),
            "cluster_aware_selection": cluster_aware,
            "max_clusters_per_problem": max_clusters_per_problem,
            "rmsd_cluster_threshold_angstrom": rmsd_cluster_threshold,
            "coverage_first_replicate_allocation": True,
        },
        "candidate_count": len(candidates),
        "rejected_candidate_count": len(rejected_candidates),
        "rejected_candidates": rejected_candidates,
        "coverage_report": coverage_report,
        "cluster_report": cluster_report,
        "selection_order_report": selection_order_report,
        "queries": selected,
    }


def _assign_selection_clusters(
    run_dir: Path,
    candidates: list[dict],
    max_clusters_per_problem: int,
    rmsd_cluster_threshold: float,
) -> dict:
    """Assign per-problem CA-RMSD clusters for MD coverage selection.

    Inputs:
        run_dir: Run directory used to resolve candidate structure paths.
        candidates: Eligible candidate dictionaries sorted by priority.
        max_clusters_per_problem: Maximum major clusters per problem.
        rmsd_cluster_threshold: CA-RMSD threshold for assigning existing clusters.

    Outputs:
        Cluster report dictionary.
    """

    by_problem: dict[str, list[dict]] = {}
    for candidate in candidates:
        by_problem.setdefault(str(candidate["problem_id"]), []).append(candidate)
    problem_reports = []
    for problem_id, items in sorted(by_problem.items()):
        ordered = sorted(items, key=lambda item: (-float(item["selection_score"]), int(item["conformer_id"])))
        cluster_payloads = _cluster_problem_candidates(
            run_dir,
            problem_id,
            ordered,
            max_clusters_per_problem,
            rmsd_cluster_threshold,
        )
        cluster_count = len(cluster_payloads)
        clusters = []
        for cluster_index, payload in enumerate(cluster_payloads, start=1):
            members = payload["members"]
            clusters.append(
                {
                    "cluster_id": f"{problem_id}_cluster_{cluster_index:02d}",
                    "member_count": len(members),
                    "candidate_ids": [item["candidate_id"] for item in members],
                    "representative_candidate_id": max(members, key=lambda item: item["selection_score"])["candidate_id"] if members else None,
                    "representative_selection_score": max(float(item["selection_score"]) for item in members) if members else None,
                    "mean_pairwise_ca_rmsd": payload["mean_pairwise_ca_rmsd"],
                    "max_pairwise_ca_rmsd": payload["max_pairwise_ca_rmsd"],
                    "coverage_gap": payload["coverage_gap"],
                    "historical_md_status_counts": payload["historical_md_status_counts"],
                    "cluster_assignment_reason": payload["assignment_reason"],
                }
            )
        problem_reports.append(
            {
                "problem_id": problem_id,
                "candidate_count": len(ordered),
                "cluster_count": cluster_count,
                "max_clusters_per_problem": max_clusters_per_problem,
                "rmsd_cluster_threshold_angstrom": rmsd_cluster_threshold,
                "cluster_cap_truncated": bool(len(ordered) > cluster_count and cluster_count >= max_clusters_per_problem),
                "clusters": clusters,
            }
        )
    return {
        "schema_version": "md-selection-clusters-v2",
        "problem_count": len(problem_reports),
        "total_cluster_count": sum(item["cluster_count"] for item in problem_reports),
        "problems": problem_reports,
        "clustering_method": "per-problem greedy CA-RMSD clustering with conformer-order fallback when coordinates are unavailable",
        "rmsd_cluster_threshold_angstrom": rmsd_cluster_threshold,
    }


def _cluster_problem_candidates(
    run_dir: Path,
    problem_id: str,
    ordered: list[dict],
    max_clusters_per_problem: int,
    rmsd_cluster_threshold: float,
) -> list[dict]:
    """Cluster candidates for one problem using greedy CA-RMSD representatives.

    Inputs:
        run_dir: Run directory used to resolve structure paths.
        problem_id: Problem identifier used for cluster IDs.
        ordered: Candidate dictionaries ordered by selection priority.
        max_clusters_per_problem: Maximum major clusters to keep.
        rmsd_cluster_threshold: CA-RMSD threshold for assigning a cluster.

    Outputs:
        Cluster payloads with candidate members and summary statistics.
    """

    clusters: list[dict] = []
    overflow_cluster: dict | None = None
    for candidate in ordered:
        coords = _candidate_ca_coords(run_dir, candidate)
        candidate["_cluster_ca_coords"] = coords
        best_cluster = None
        best_rmsd = None
        for cluster in clusters:
            representative_coords = cluster.get("representative_coords", [])
            rmsd = _ca_rmsd(coords, representative_coords)
            if rmsd is None:
                continue
            if best_rmsd is None or rmsd < best_rmsd:
                best_rmsd = rmsd
                best_cluster = cluster
        can_start_cluster = len(clusters) < max_clusters_per_problem
        if best_cluster is not None and best_rmsd is not None and best_rmsd <= rmsd_cluster_threshold:
            target_cluster = best_cluster
            assignment_reason = f"within_rmsd_threshold:{best_rmsd:.3f}"
        elif can_start_cluster:
            target_cluster = {
                "members": [],
                "representative_coords": coords,
                "assignment_reason": "new_rmsd_cluster" if coords else "new_cluster_without_coordinates",
            }
            clusters.append(target_cluster)
            assignment_reason = target_cluster["assignment_reason"]
        else:
            if overflow_cluster is None:
                overflow_cluster = _lowest_priority_cluster(clusters)
            target_cluster = overflow_cluster
            assignment_reason = "cluster_cap_reached_assigned_to_lowest_priority_major_cluster"
        target_cluster["members"].append(candidate)
        cluster_index = clusters.index(target_cluster) + 1
        candidate["selection_cluster_id"] = f"{problem_id}_cluster_{cluster_index:02d}"
        candidate["selection_cluster_rank"] = cluster_index
        candidate["selection_cluster_assignment"] = {
            "method": "ca_rmsd_greedy",
            "rmsd_to_representative": round(best_rmsd, 4) if best_rmsd is not None else None,
            "rmsd_threshold_angstrom": rmsd_cluster_threshold,
            "reason": assignment_reason,
        }
    return [_finalize_cluster_payload(cluster) for cluster in clusters]


def _candidate_ca_coords(run_dir: Path, candidate: dict) -> list[tuple[float, float, float]]:
    """Load CA coordinates for a candidate selected for clustering.

    Inputs:
        run_dir: Run directory used to resolve `structure_path`.
        candidate: Candidate dictionary.

    Outputs:
        Ordered CA coordinate tuples. Empty list means coordinates are unavailable.
    """

    path = run_dir / str(candidate.get("structure_path", ""))
    try:
        return [(atom.x, atom.y, atom.z) for atom in parse_mmcif_atoms(path) if atom.atom_name == "CA"]
    except (OSError, ValueError):
        return []


def _lowest_priority_cluster(clusters: list[dict]) -> dict:
    """Choose a deterministic overflow cluster when the major-cluster cap is reached.

    Inputs:
        clusters: Existing cluster payloads.

    Outputs:
        Cluster with the lowest representative priority.
    """

    return min(
        clusters,
        key=lambda cluster: max(float(item.get("selection_score", 0.0)) for item in cluster.get("members", []) or [{"selection_score": 0.0}]),
    )


def _finalize_cluster_payload(cluster: dict) -> dict:
    """Compute summary fields for a completed MD-selection cluster.

    Inputs:
        cluster: Cluster payload with member candidates.

    Outputs:
        Serializable cluster payload without raw coordinates.
    """

    members = cluster.get("members", [])
    pairwise = _cluster_pairwise_rmsd(members)
    status_counts: dict[str, int] = {}
    for item in members:
        status = str(item.get("score_components", {}).get("historical_md_evidence", {}).get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "members": members,
        "mean_pairwise_ca_rmsd": round(sum(pairwise) / len(pairwise), 4) if pairwise else None,
        "max_pairwise_ca_rmsd": round(max(pairwise), 4) if pairwise else None,
        "coverage_gap": bool(any(item.get("score_components", {}).get("coverage_gap", 1.0) > 0.0 for item in members)),
        "historical_md_status_counts": status_counts,
        "assignment_reason": cluster.get("assignment_reason", "ca_rmsd_greedy"),
    }


def _cluster_pairwise_rmsd(members: list[dict]) -> list[float]:
    """Compute available pairwise CA-RMSD values within a cluster.

    Inputs:
        members: Cluster member candidates.

    Outputs:
        Pairwise RMSD values for members that expose clustering coordinates.
    """

    values: list[float] = []
    for index, left in enumerate(members):
        left_coords = left.get("_cluster_ca_coords") or []
        for right in members[index + 1:]:
            rmsd = _ca_rmsd(left_coords, right.get("_cluster_ca_coords") or [])
            if rmsd is not None:
                values.append(rmsd)
    return values


def _ca_rmsd(
    left: list[tuple[float, float, float]],
    right: list[tuple[float, float, float]],
) -> float | None:
    """Compute direct CA-RMSD for two coordinate arrays.

    Inputs:
        left: First ordered CA coordinate array.
        right: Second ordered CA coordinate array.

    Outputs:
        RMSD in Angstrom, or `None` when coordinates are incompatible.
    """

    if not left or len(left) != len(right):
        return None
    total = 0.0
    for coord_left, coord_right in zip(left, right):
        total += (
            (coord_left[0] - coord_right[0]) ** 2
            + (coord_left[1] - coord_right[1]) ** 2
            + (coord_left[2] - coord_right[2]) ** 2
        )
    return math.sqrt(total / len(left))


def _cluster_representatives(candidates: list[dict]) -> list[dict]:
    """Return one highest-scoring representative per assigned cluster.

    Inputs:
        candidates: Candidate dictionaries with `selection_cluster_id`.

    Outputs:
        Representatives sorted by score.
    """

    by_cluster: dict[str, list[dict]] = {}
    for candidate in candidates:
        by_cluster.setdefault(str(candidate.get("selection_cluster_id", candidate["candidate_id"])), []).append(candidate)
    representatives = [_clean_candidate_for_output(max(items, key=_candidate_priority_key)) for items in by_cluster.values()]
    representatives.sort(key=_candidate_priority_key, reverse=True)
    return representatives


def _coverage_first_candidate_order(candidates: list[dict]) -> list[dict]:
    """Order candidates by MD coverage value before duplicate replicates.

    Inputs:
        candidates: Preflight-valid candidate records after optional clustering.

    Outputs:
        Candidate records ordered by coverage gap, problem/cluster diversity, and score.
    """

    grouped: dict[str, list[dict]] = {}
    for candidate in candidates:
        grouped.setdefault(_coverage_group_key(candidate), []).append(candidate)
    for items in grouped.values():
        items.sort(key=_candidate_priority_key, reverse=True)

    group_order = sorted(
        grouped,
        key=lambda key: _candidate_priority_key(grouped[key][0]) if grouped[key] else (0.0,),
        reverse=True,
    )
    ordered: list[dict] = []
    rank = 1
    while any(grouped[key] for key in group_order):
        for key in group_order:
            if not grouped[key]:
                continue
            candidate = grouped[key].pop(0)
            candidate["selection_priority_rank"] = rank
            candidate["selection_priority_basis"] = _selection_priority_basis(candidate)
            ordered.append(candidate)
            rank += 1
    return ordered


def _coverage_group_key(candidate: dict) -> str:
    """Return the diversity group used for first-pass MD coverage.

    Inputs:
        candidate: Candidate record with problem and optional cluster metadata.

    Outputs:
        Stable problem/cluster group key.
    """

    problem_id = str(candidate.get("problem_id", "unknown"))
    cluster_id = str(candidate.get("selection_cluster_id") or candidate.get("state_id") or candidate.get("candidate_id"))
    return f"{problem_id}:{cluster_id}"


def _candidate_priority_key(candidate: dict) -> tuple:
    """Return a deterministic priority key for MD selection.

    Inputs:
        candidate: Candidate record with selection score and optional MD evidence.

    Outputs:
        Tuple ordered by missing-MD coverage, risk/uncertainty value, score, and stable identifiers.
    """

    score_components = candidate.get("score_components", {}) if isinstance(candidate.get("score_components"), dict) else {}
    historical = score_components.get("historical_md_evidence", {}) if isinstance(score_components.get("historical_md_evidence"), dict) else {}
    coverage_gap = float(score_components.get("coverage_gap", 0.0) or 0.0)
    missing_md = 1.0 if historical.get("status") != "available" else 0.0
    uncertainty = float(score_components.get("model_uncertainty", 0.0) or 0.0)
    physical_risk = float(score_components.get("physical_risk", 0.0) or 0.0)
    selection_score = float(candidate.get("selection_score", 0.0) or 0.0)
    conformer_id = int(candidate.get("conformer_id", 0) or 0)
    candidate_id = str(candidate.get("candidate_id", ""))
    return (
        coverage_gap,
        missing_md,
        uncertainty,
        max(0.0, 1.0 - physical_risk),
        selection_score,
        -conformer_id,
        candidate_id,
    )


def _selection_priority_basis(candidate: dict) -> dict:
    """Render auditable priority factors for one MD candidate.

    Inputs:
        candidate: Candidate record.

    Outputs:
        Serializable priority-factor dictionary.
    """

    score_components = candidate.get("score_components", {}) if isinstance(candidate.get("score_components"), dict) else {}
    historical = score_components.get("historical_md_evidence", {}) if isinstance(score_components.get("historical_md_evidence"), dict) else {}
    return {
        "coverage_gap": float(score_components.get("coverage_gap", 0.0) or 0.0),
        "historical_md_status": historical.get("status", "unknown"),
        "selection_cluster_id": candidate.get("selection_cluster_id"),
        "problem_id": candidate.get("problem_id"),
        "selection_score": candidate.get("selection_score"),
    }


def _selection_order_report(candidates: list[dict]) -> dict:
    """Summarize the candidate order used by coverage-first MD allocation.

    Inputs:
        candidates: Ordered selection candidates.

    Outputs:
        Serializable selection-order report.
    """

    missing_md_count = sum(
        1
        for item in candidates
        if (item.get("score_components", {}).get("historical_md_evidence", {}) or {}).get("status") != "available"
    )
    groups = sorted({_coverage_group_key(item) for item in candidates})
    return {
        "schema_version": "md-selection-order-v1",
        "policy": "coverage_gap_then_problem_cluster_diversity_then_score",
        "candidate_count": len(candidates),
        "missing_md_evidence_candidate_count": missing_md_count,
        "coverage_group_count": len(groups),
        "coverage_groups": groups,
        "ordered_candidate_ids": [item.get("candidate_id") for item in candidates],
        "ordered_priority_basis": [
            {
                "rank": item.get("selection_priority_rank"),
                "candidate_id": item.get("candidate_id"),
                **_selection_priority_basis(item),
            }
            for item in candidates
        ],
    }


def _clean_candidate_for_output(candidate: dict) -> dict:
    """Remove internal clustering fields before writing MD selection artifacts.

    Inputs:
        candidate: Candidate dictionary used internally during selection.

    Outputs:
        Candidate dictionary without large transient coordinate arrays.
    """

    output = dict(candidate)
    output.pop("_cluster_ca_coords", None)
    return output


def _apply_coverage_policy(
    candidates: list[dict],
    max_jobs: int | None,
    coverage_policy: str,
    replicates_per_candidate: int,
    min_coverage_fraction: float,
) -> tuple[list[dict], list[dict], dict]:
    """Apply MD coverage policy and optional hard job cap.

    Args:
        candidates: Preflight-valid candidate records sorted by priority.
        max_jobs: Optional hard cap on replicate jobs.
        coverage_policy: `all_valid_candidates` or `top_k`.
        replicates_per_candidate: Requested replicate count per candidate.
        min_coverage_fraction: Required candidate coverage fraction.

    Returns:
        Selected candidates, uncovered candidate records, and budget details.
    """

    if not candidates:
        return [], [], {
            "requested_replicates_per_candidate": replicates_per_candidate,
            "hard_max_jobs": max_jobs,
            "required_coverage_fraction": min_coverage_fraction,
            "reason": "no eligible candidates",
        }
    requested_full_coverage_jobs = len(candidates) * replicates_per_candidate
    selected: list[dict] = []
    uncovered: list[dict] = []
    remaining_jobs = max_jobs
    if max_jobs is None:
        for candidate in candidates:
            selected.append(_selected_candidate_with_replicates(candidate, replicates_per_candidate))
        remaining_jobs = None
    else:
        selected_by_id: dict[str, dict] = {}
        for candidate in candidates:
            if coverage_policy != "all_valid_candidates" and len(selected) >= max_jobs:
                uncovered.append(_uncovered_record(candidate, "top_k_policy_limit"))
                continue
            if remaining_jobs is None or remaining_jobs <= 0:
                uncovered.append(_uncovered_record(candidate, "md_max_jobs_hard_cap_no_first_replicate"))
                continue
            selected_candidate = _selected_candidate_with_replicates(candidate, 1)
            selected.append(selected_candidate)
            selected_by_id[str(candidate["candidate_id"])] = selected_candidate
            remaining_jobs -= 1
        if remaining_jobs is not None and remaining_jobs > 0:
            for candidate in candidates:
                selected_candidate = selected_by_id.get(str(candidate["candidate_id"]))
                if selected_candidate is None:
                    continue
                current_replicates = int(selected_candidate.get("replicate_count", 1))
                extra_replicates = min(replicates_per_candidate - current_replicates, remaining_jobs)
                if extra_replicates <= 0:
                    continue
                replicate_count = current_replicates + extra_replicates
                selected_candidate["replicate_count"] = replicate_count
                selected_candidate["replicates"] = _replicate_records(candidate["candidate_id"], replicate_count)
                remaining_jobs -= extra_replicates
                if remaining_jobs <= 0:
                    break
    coverage_fraction = len(selected) / max(1, len(candidates))
    if coverage_fraction < min_coverage_fraction:
        selected_ids = {item["candidate_id"] for item in selected}
        for candidate in candidates:
            if candidate["candidate_id"] not in selected_ids and not any(item["candidate_id"] == candidate["candidate_id"] for item in uncovered):
                uncovered.append(_uncovered_record(candidate, "below_required_coverage_fraction"))
    selected_replicate_job_count = sum(int(item.get("replicate_count", 1)) for item in selected)
    under_replicated_ids = [
        item["candidate_id"]
        for item in selected
        if int(item.get("replicate_count", 1)) < replicates_per_candidate
    ]
    hard_cap_coverage_loss = _hard_cap_coverage_loss(
        candidates=candidates,
        selected=selected,
        uncovered=uncovered,
        under_replicated_ids=under_replicated_ids,
        max_jobs=max_jobs,
        requested_full_coverage_jobs=requested_full_coverage_jobs,
        selected_replicate_job_count=selected_replicate_job_count,
    )
    return selected, uncovered, {
        "requested_replicates_per_candidate": replicates_per_candidate,
        "requested_candidate_count": len(candidates),
        "requested_full_coverage_replicate_jobs": requested_full_coverage_jobs,
        "hard_max_jobs": max_jobs,
        "remaining_jobs": remaining_jobs,
        "required_coverage_fraction": min_coverage_fraction,
        "coverage_first_allocation": True,
        "selected_replicate_job_count": selected_replicate_job_count,
        "hard_cap_coverage_loss": hard_cap_coverage_loss,
    }


def _selected_candidate_with_replicates(candidate: dict, replicate_count: int) -> dict:
    """Copy a selected candidate and attach deterministic replicate records.

    Args:
        candidate: Candidate selected for MD.
        replicate_count: Number of replicate jobs to allocate.

    Returns:
        Serializable selected-candidate record.
    """

    selected_candidate = _clean_candidate_for_output(candidate)
    selected_candidate["replicate_count"] = replicate_count
    selected_candidate["replicates"] = _replicate_records(candidate["candidate_id"], replicate_count)
    return selected_candidate


def _replicate_records(candidate_id: str, replicate_count: int) -> list[dict]:
    """Build deterministic replicate records for one candidate.

    Args:
        candidate_id: Candidate identifier.
        replicate_count: Number of replicate jobs to create.

    Returns:
        Replicate records with stable seeds.
    """

    return [
        {
            "replicate_id": idx,
            "replicate_seed": _replicate_seed(candidate_id, idx),
        }
        for idx in range(1, replicate_count + 1)
    ]


def _hard_cap_coverage_loss(
    candidates: list[dict],
    selected: list[dict],
    uncovered: list[dict],
    under_replicated_ids: list[str],
    max_jobs: int | None,
    requested_full_coverage_jobs: int,
    selected_replicate_job_count: int,
) -> dict:
    """Summarize coverage loss caused by a hard MD job cap.

    Args:
        candidates: Full eligible selection candidate list.
        selected: Candidates selected for at least one MD replicate.
        uncovered: Candidates receiving no MD replicate.
        under_replicated_ids: Selected candidates with fewer than requested replicates.
        max_jobs: Optional hard cap on total MD replicate jobs.
        requested_full_coverage_jobs: Jobs required for full candidate and replicate coverage.
        selected_replicate_job_count: Allocated replicate job count.

    Returns:
        Serializable hard-cap loss summary.
    """

    selected_ids = {str(item.get("candidate_id")) for item in selected}
    uncovered_ids = [str(item.get("candidate_id")) for item in uncovered]
    candidate_shortfall_count = sum(1 for item in candidates if str(item.get("candidate_id")) not in selected_ids)
    replicate_shortfall_count = max(0, requested_full_coverage_jobs - selected_replicate_job_count)
    hard_cap_applied = max_jobs is not None and selected_replicate_job_count < requested_full_coverage_jobs
    return {
        "hard_cap_applied": hard_cap_applied,
        "hard_max_jobs": max_jobs,
        "requested_full_coverage_replicate_jobs": requested_full_coverage_jobs,
        "selected_replicate_job_count": selected_replicate_job_count,
        "candidate_shortfall_count": candidate_shortfall_count,
        "candidate_loss_fraction": round(candidate_shortfall_count / max(1, len(candidates)), 4),
        "replicate_shortfall_count": replicate_shortfall_count,
        "replicate_loss_fraction": round(replicate_shortfall_count / max(1, requested_full_coverage_jobs), 4),
        "uncovered_candidate_ids": uncovered_ids,
        "under_replicated_candidate_ids": under_replicated_ids,
        "interpretation": "hard cap reduced MD information gain; uncovered or under-replicated candidates must not be treated as physically evaluated",
    }


def _uncovered_record(candidate: dict, reason: str) -> dict:
    """Build an uncovered-candidate record for MD coverage reports.

    Args:
        candidate: Candidate record.
        reason: Uncovered reason label.

    Returns:
        Serializable uncovered record.
    """

    return {
        "candidate_id": candidate["candidate_id"],
        "problem_id": candidate["problem_id"],
        "conformer_id": candidate["conformer_id"],
        "structure_path": candidate["structure_path"],
        "selection_score": candidate["selection_score"],
        "selection_cluster_id": candidate.get("selection_cluster_id"),
        "selection_priority_rank": candidate.get("selection_priority_rank"),
        "selection_priority_basis": candidate.get("selection_priority_basis"),
        "coverage_gap": (candidate.get("score_components", {}) or {}).get("coverage_gap"),
        "historical_md_evidence": (candidate.get("score_components", {}) or {}).get("historical_md_evidence"),
        "reason": reason,
    }


def _under_replicated_record(candidate: dict, requested_replicates: int) -> dict:
    """Build a record for a candidate whose replicate budget was truncated.

    Args:
        candidate: Selected candidate record.
        requested_replicates: Requested replicate count per candidate.

    Returns:
        Serializable under-replication record.
    """

    return {
        "candidate_id": candidate["candidate_id"],
        "problem_id": candidate["problem_id"],
        "conformer_id": candidate["conformer_id"],
        "structure_path": candidate["structure_path"],
        "requested_replicates": requested_replicates,
        "selected_replicates": int(candidate.get("replicate_count", 1)),
        "reason": "md_max_jobs_hard_cap_truncated_replicates",
    }


def _replicate_seed(candidate_id: str, replicate_id: int) -> int:
    """Build a deterministic positive seed for one MD replicate.

    Args:
        candidate_id: Candidate ID.
        replicate_id: Replicate index starting at one.

    Returns:
        Deterministic seed suitable for MDP files.
    """

    digest = hashlib.sha256(f"{candidate_id}:{replicate_id}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % 2_000_000_000 + 1


def decide_protocol(sequence_length: int, score_parts: dict, settings: dict) -> dict:
    """Choose practical GROMACS protocol parameters for one candidate.

    Inputs:
        sequence_length: Number of residues in the candidate protein.
        score_parts: Candidate selection score components.
        settings: Run settings with optional protocol overrides.

    Outputs:
        A protocol dictionary consumed by the MD protocol and runner tools.
    """
    base_dt_ps = float(settings.get("md_dt_ps", 0.002))
    production_ps = max(base_dt_ps, float(settings.get("md_production_ps", 10000.0)))
    em_steps = int(settings.get("md_em_steps", 1000))
    nvt_ps = float(settings.get("md_nvt_ps", 100.0))
    npt_ps = float(settings.get("md_npt_ps", 100.0))
    output_interval_steps = max(1, int(settings.get("md_output_interval_steps", 5000)))
    if sequence_length > 250 and bool(settings.get("md_allow_long_large_structures", True)) is False:
        production_ps = max(base_dt_ps, min(production_ps, 1000.0))
        em_steps = min(em_steps, 500)
    if score_parts.get("clash_proxy", 0.0) > 0.25:
        em_steps = max(em_steps, 1000)
        nvt_ps = max(nvt_ps, 2.0)
    run_npt = npt_ps > (2 * base_dt_ps)
    return {
        "protocol_id": "replicated_unbiased_md_v2",
        "force_field": str(settings.get("md_force_field", "amber99sb-ildn")),
        "water_model": str(settings.get("md_water_model", "tip3p")),
        "box_type": str(settings.get("md_box_type", "dodecahedron")),
        "box_distance_nm": float(settings.get("md_box_distance_nm", 1.0)),
        "ion_concentration_molar": float(settings.get("md_ion_concentration_molar", 0.15)),
        "neutralize": bool(settings.get("md_neutralize", True)),
        "dt_ps": base_dt_ps,
        "em_steps": em_steps,
        "nvt_ps": nvt_ps,
        "npt_ps": npt_ps,
        "run_npt": run_npt,
        "production_ensemble": "NPT" if run_npt else "NVT",
        "production_ps": production_ps,
        "output_interval_steps": output_interval_steps,
        "constraints": str(settings.get("md_constraints", "h-bonds")),
        "cutoff_nm": float(settings.get("md_cutoff_nm", 1.2)),
        "grompp_maxwarn": int(settings.get("md_grompp_maxwarn", 3)),
        "integrator": "md",
        "sampling_interpretation": "replicated unbiased MD; convergence is assessed by coverage and trajectory diagnostics, not assumed",
    }


def build_short_then_long_plan(protocol: dict, score_parts: dict, settings: dict) -> dict:
    """Build a short-screening plus optional long-follow-up MD plan.

    Inputs:
        protocol: Base production MD protocol for a candidate.
        score_parts: Candidate score components including uncertainty and coverage gap.
        settings: Run settings with optional short/long MD controls.

    Outputs:
        Serializable stage plan consumed by MD protocol generation.
    """

    enabled = bool(settings.get("md_short_then_long_enabled", True))
    base_production_ps = max(float(protocol.get("dt_ps", 0.002)), float(protocol.get("production_ps", 0.0)))
    if not enabled:
        return {
            "schema_version": "md-stage-plan-v1",
            "enabled": False,
            "base_production_ps": round(base_production_ps, 4),
            "short_screen_ps": None,
            "long_followup_ps": None,
            "requires_long_followup": False,
            "long_followup_reasons": ["short_then_long_disabled"],
            "stage_count": 1,
            "stages": [
                {
                    "stage_id": "single_production",
                    "stage_role": "production",
                    "production_ps": round(base_production_ps, 4),
                    "run_policy": "always",
                    "promotion_rule": "not_applicable",
                }
            ],
        }
    short_fraction = min(1.0, max(0.01, float(settings.get("md_short_screen_fraction", 0.1))))
    short_default_ps = base_production_ps * short_fraction
    short_ps = max(float(protocol.get("dt_ps", 0.002)), float(settings.get("md_short_screen_ps", short_default_ps)))
    short_ps = min(base_production_ps, short_ps)
    long_min_ps = max(short_ps, float(settings.get("md_long_followup_min_ps", base_production_ps)))
    long_ps = max(base_production_ps, long_min_ps)
    long_score_threshold = float(settings.get("md_long_followup_score_threshold", 0.72))
    uncertainty_threshold = float(settings.get("md_long_followup_uncertainty_threshold", 0.7))
    coverage_gap = float(score_parts.get("coverage_gap", 0.0) or 0.0)
    selection_score = float(score_parts.get("total_score", 0.0) or 0.0)
    uncertainty = float(score_parts.get("model_uncertainty", 0.0) or 0.0)
    physical_risk = float(score_parts.get("physical_risk", 0.0) or 0.0)
    historical = score_parts.get("historical_md_evidence", {}) if isinstance(score_parts.get("historical_md_evidence"), dict) else {}
    positive_history = bool(historical.get("has_positive_signal"))
    negative_history = bool(historical.get("has_negative_signal"))
    long_reasons: list[str] = []
    if selection_score >= long_score_threshold:
        long_reasons.append("high_selection_score")
    if uncertainty >= uncertainty_threshold:
        long_reasons.append("high_uncertainty")
    if coverage_gap <= 0.0 and positive_history:
        long_reasons.append("prior_positive_md_evidence")
    if negative_history and physical_risk < 0.5:
        long_reasons.append("conflicting_or_recoverable_prior_md_evidence")
    if coverage_gap > 0.0 and not long_reasons:
        long_reasons.append("coverage_gap_screen_first")
    requires_long_followup = bool(enabled and long_reasons and long_reasons != ["coverage_gap_screen_first"])
    stages = [
        {
            "stage_id": "short_screen",
            "stage_role": "screening",
            "production_ps": round(short_ps, 4),
            "run_policy": "always",
            "promotion_rule": "promote_to_long_followup_if_screening_stable_or_high_information",
        }
    ]
    if enabled and requires_long_followup:
        stages.append(
            {
                "stage_id": "long_followup",
                "stage_role": "confirmation",
                "production_ps": round(long_ps, 4),
                "run_policy": "after_short_screen_success",
                "promotion_rule": "requires_short_screen_success_or_manual_resume",
            }
        )
    return {
        "schema_version": "md-stage-plan-v1",
        "enabled": enabled,
        "base_production_ps": round(base_production_ps, 4),
        "short_screen_ps": round(short_ps, 4),
        "long_followup_ps": round(long_ps, 4) if enabled and requires_long_followup else None,
        "requires_long_followup": requires_long_followup,
        "long_followup_reasons": long_reasons,
        "stage_count": len(stages),
        "stages": stages,
    }


def _planned_stage_count(query: dict) -> int:
    """Return planned MD stage count for a selected query.

    Inputs:
        query: Selected MD query.

    Outputs:
        Number of short/long protocol stages, at least one.
    """

    plan = query.get("md_stage_plan", {}) if isinstance(query.get("md_stage_plan"), dict) else {}
    return max(1, int(plan.get("stage_count", 1) or 1))


def _score_candidate(run_dir: Path, record, metrics: dict) -> dict:
    structure_path = run_dir / record.cif_path
    atoms = parse_mmcif_atoms(structure_path)
    ca_atoms = [atom for atom in atoms if atom.atom_name == "CA"]
    clash_proxy = _ca_clash_proxy(ca_atoms)
    compactness = _compactness_score(ca_atoms)
    diversity = float(metrics.get("diversity_score", 0.0))
    conformer_novelty = min(1.0, max(0.0, (record.conformer_id - 1) / 9.0))
    moderate_novelty = 1.0 - abs(conformer_novelty - 0.5) * 1.4
    moderate_novelty = min(1.0, max(0.0, moderate_novelty))
    model_uncertainty = _model_uncertainty(record)
    physical_risk = min(1.0, clash_proxy + max(0.0, compactness - 0.5))
    fold_preservation = max(0.0, 1.0 - physical_risk)
    ensemble_signal = min(1.0, 0.5 * diversity + 0.5 * moderate_novelty)
    total = (
        0.30 * model_uncertainty
        + 0.25 * ensemble_signal
        + 0.25 * fold_preservation
        + 0.15 * moderate_novelty
        + 0.05 * min(1.0, record.sequence_length / 300.0)
    )
    return {
        "total_score": round(total, 4),
        "model_uncertainty": round(model_uncertainty, 4),
        "conformer_novelty": round(conformer_novelty, 4),
        "moderate_novelty": round(moderate_novelty, 4),
        "ensemble_diversity": round(diversity, 4),
        "fold_preservation": round(fold_preservation, 4),
        "physical_risk": round(physical_risk, 4),
        "clash_proxy": round(clash_proxy, 4),
        "compactness": round(compactness, 4),
    }


def _historical_md_evidence(run_dir: Path, record) -> dict:
    """Summarize prior MD evidence for one candidate without mutating history.

    Inputs:
        run_dir: Current run directory.
        record: Structure manifest record.

    Outputs:
        Serializable status summary used by active MD selection.
    """

    candidate_id = _candidate_id(record)
    evidence_paths = [
        run_dir / "artifacts" / "training" / f"iter_{int(record.iteration):03d}" / "historical_md_training_labels.jsonl",
        run_dir / "artifacts" / "physical_labels" / f"iter_{int(record.iteration):03d}" / "physical_labels.jsonl",
    ]
    for path in evidence_paths:
        for payload in _read_jsonl(path):
            if str(payload.get("candidate_id")) != candidate_id:
                continue
            derived = payload.get("derived_labels", {}) if isinstance(payload.get("derived_labels"), dict) else {}
            value_class = str(payload.get("value_class") or payload.get("physical_label") or payload.get("stability_label") or "available")
            has_positive_signal = bool(
                derived.get("stable_basin")
                or derived.get("near_fel_minimum")
                or payload.get("stable")
                or value_class in {"high_value", "medium_value", "stable", "near_fel_minimum"}
            )
            has_negative_signal = bool(
                derived.get("unstable_or_drifted")
                or payload.get("unstable")
                or value_class in {"low_value", "discarded", "unstable", "failed"}
            )
            return {
                "status": "available",
                "source_path": str(path.relative_to(run_dir)),
                "value_class": value_class,
                "has_positive_signal": has_positive_signal,
                "has_negative_signal": has_negative_signal,
            }
    return {
        "status": "missing",
        "source_path": None,
        "value_class": None,
        "has_positive_signal": False,
        "has_negative_signal": False,
    }


def _coverage_gap_signal(historical_md_evidence: dict) -> float:
    """Convert prior MD evidence into a coverage-gap score.

    Inputs:
        historical_md_evidence: Summary returned by `_historical_md_evidence`.

    Outputs:
        Float in [0, 1], where 1 means no prior usable MD evidence.
    """

    if historical_md_evidence.get("status") != "available":
        return 1.0
    if historical_md_evidence.get("has_negative_signal"):
        return 0.5
    return 0.0


def _read_jsonl(path: Path) -> list[dict]:
    """Read JSONL records from a path if it exists.

    Inputs:
        path: JSONL path.

    Outputs:
        Parsed JSON objects; malformed lines are ignored.
    """

    if not path.exists():
        return []
    rows: list[dict] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _candidate_id(record) -> str:
    return f"{record.problem_id}_iter{record.iteration:03d}_conf{record.conformer_id:02d}"


def _model_uncertainty(record) -> float:
    if getattr(record, "dry_run_baseline", True):
        return 0.85
    backend = getattr(record, "backend", "") or ""
    if backend in {"esmfold", "afdb", "af3", "boltz"}:
        return 0.45 + min(0.35, 0.04 * max(0, record.conformer_id - 1))
    return 0.65


def _ca_clash_proxy(ca_atoms: list) -> float:
    if len(ca_atoms) < 3:
        return 1.0
    clashes = 0
    possible = 0
    for i, atom_i in enumerate(ca_atoms):
        for j in range(i + 2, len(ca_atoms)):
            atom_j = ca_atoms[j]
            possible += 1
            distance = math.sqrt((atom_i.x - atom_j.x) ** 2 + (atom_i.y - atom_j.y) ** 2 + (atom_i.z - atom_j.z) ** 2)
            if distance < 2.0:
                clashes += 1
    return clashes / max(1, possible)


def _compactness_score(ca_atoms: list) -> float:
    if not ca_atoms:
        return 1.0
    cx = sum(atom.x for atom in ca_atoms) / len(ca_atoms)
    cy = sum(atom.y for atom in ca_atoms) / len(ca_atoms)
    cz = sum(atom.z for atom in ca_atoms) / len(ca_atoms)
    rg = math.sqrt(sum((atom.x - cx) ** 2 + (atom.y - cy) ** 2 + (atom.z - cz) ** 2 for atom in ca_atoms) / len(ca_atoms))
    expected = max(1.0, 2.2 * (len(ca_atoms) ** (1.0 / 3.0)))
    return min(1.0, rg / expected)


def _selection_reason(score_parts: dict) -> str:
    reasons: list[str] = []
    if score_parts["model_uncertainty"] > 0.7:
        reasons.append("high generator uncertainty")
    if score_parts["moderate_novelty"] > 0.6:
        reasons.append("moderate fold-preserving novelty")
    if score_parts["fold_preservation"] < 0.7:
        reasons.append("lower priority because physical precision risk is elevated")
    if not reasons:
        reasons.append("balanced representative candidate")
    return "; ".join(reasons)


# End of file: active-learning candidate scoring and MD query selection utilities.
