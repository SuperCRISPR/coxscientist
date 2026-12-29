from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from project_tool.evaluation.trajectory_label_merge import load_preferred_physical_labels, trajectory_summary_from_label
from project_tool.evaluation.metrics import validate_cif
from project_tool.structure.mmcif import parse_mmcif_atoms


CONFORMATION_SCHEMA_VERSION = "conformation-evidence-v1"


def build_conformation_evidence(run_dir: Path, iteration: int, settings: dict) -> dict:
    """Build candidate-level conformation, FEL-proxy, and MD-stability evidence.

    Args:
        run_dir: Active run directory.
        iteration: Iteration whose structures and MD labels are summarized.
        settings: Run settings controlling cluster thresholds and coverage gates.

    Returns:
        Serializable evidence payload with artifact paths populated.
    """

    records = _load_manifest_records(run_dir, iteration)
    validations = _load_validation_map(run_dir, iteration)
    labels_by_candidate = _load_physical_labels(run_dir, iteration)
    md_coverage = _read_json(run_dir / "artifacts" / "md" / f"iter_{iteration:03d}" / "md_coverage_report.json", {})
    rmsd_threshold = float(settings.get("conformation_cluster_rmsd_threshold", 4.0))
    min_coverage = float(settings.get("md_min_required_coverage_fraction", 1.0))

    candidate_items = []
    for record in records:
        candidate_id = candidate_id_from_record(record)
        structure_path = run_dir / record["cif_path"]
        validation = validations.get(str(structure_path)) or validations.get(record["cif_path"])
        if validation is None:
            validation = validate_cif(structure_path, int(record.get("sequence_length", 0))).to_dict()
        coords = _ca_coords(structure_path) if validation.get("valid") else []
        labels = labels_by_candidate.get(candidate_id, [])
        md_summary = _summarize_candidate_labels(labels)
        candidate_items.append(
            {
                "candidate_id": candidate_id,
                "problem_id": str(record.get("problem_id")),
                "conformer_id": int(record.get("conformer_id", 0) or 0),
                "iteration": int(record.get("iteration", iteration) or iteration),
                "structure_path": record.get("cif_path"),
                "valid": bool(validation.get("valid", False)),
                "validation": validation,
                "coords": coords,
                "ca_count": len(coords),
                "radius_of_gyration": _radius_of_gyration(coords),
                "rg_ratio": _rg_ratio(coords),
                "clash_proxy": _ca_clash_proxy(coords),
                "md": md_summary,
            }
        )

    by_problem: dict[str, list[dict]] = {}
    for item in candidate_items:
        by_problem.setdefault(item["problem_id"], []).append(item)

    candidates: list[dict] = []
    problem_summaries: list[dict] = []
    state_summaries: list[dict] = []
    for problem_id, problem_items in sorted(by_problem.items(), key=lambda entry: _sort_key(entry[0])):
        problem_payload = _cluster_problem(problem_id, problem_items, rmsd_threshold)
        candidates.extend(problem_payload["candidates"])
        problem_summaries.append(problem_payload["problem_summary"])
        state_summaries.extend(problem_payload["states"])
    feature_matrix_payload = _feature_matrix_payload(iteration, candidates)

    coverage_fraction = float(md_coverage.get("coverage_fraction", 0.0) or 0.0)
    replicate_coverage_fraction = float(md_coverage.get("replicate_coverage_fraction", coverage_fraction) or 0.0)
    coverage_incomplete = bool(md_coverage.get("coverage_incomplete", False))
    payload = {
        "schema_version": CONFORMATION_SCHEMA_VERSION,
        "iteration": iteration,
        "cluster_rmsd_threshold_angstrom": rmsd_threshold,
        "candidate_count": len(candidates),
        "valid_candidate_count": sum(1 for item in candidates if item.get("valid")),
        "problem_summaries": problem_summaries,
        "states": state_summaries,
        "candidates": candidates,
        "by_candidate": {item["candidate_id"]: item for item in candidates},
        "feature_matrix_path": None,
        "md_coverage": md_coverage,
        "sampling_sufficiency": {
            "min_required_coverage_fraction": min_coverage,
            "coverage_fraction": round(coverage_fraction, 4),
            "replicate_coverage_fraction": round(replicate_coverage_fraction, 4),
            "coverage_incomplete": coverage_incomplete,
            "sufficient_for_selection": bool(
                not coverage_incomplete
                and coverage_fraction >= min_coverage
                and replicate_coverage_fraction >= min_coverage
            ),
            "limitations": [
                "FEL/FES values are occupancy-derived proxies over generated candidates and MD labels.",
                "Low-support states are retained as uncertainty signals rather than deleted as outliers.",
            ],
        },
        "manifold_region_counts": _count_by(candidates, "manifold_region"),
    }
    output_dir = run_dir / "artifacts" / "conformation" / f"iter_{iteration:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "conformation_evidence.json"
    report_path = output_dir / "conformation_report.md"
    feature_matrix_path = output_dir / "conformation_feature_matrix.json"
    feature_matrix_path.write_text(json.dumps(feature_matrix_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["feature_matrix_path"] = str(feature_matrix_path.relative_to(run_dir))
    payload["evidence_path"] = str(evidence_path.relative_to(run_dir))
    payload["report_path"] = str(report_path.relative_to(run_dir))
    evidence_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(render_conformation_report(payload), encoding="utf-8")
    evidence_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def render_conformation_report(payload: dict) -> str:
    """Render a compact Markdown report for conformation evidence.

    Args:
        payload: Conformation evidence payload.

    Returns:
        Markdown report text.
    """

    lines = [
        f"# Conformation Evidence Iteration {payload.get('iteration')}",
        "",
        f"- Candidate count: {payload.get('candidate_count')}",
        f"- Valid candidate count: {payload.get('valid_candidate_count')}",
        f"- Cluster RMSD threshold: {payload.get('cluster_rmsd_threshold_angstrom')} Å",
        f"- MD coverage fraction: {payload.get('sampling_sufficiency', {}).get('coverage_fraction')}",
        f"- MD replicate coverage fraction: {payload.get('sampling_sufficiency', {}).get('replicate_coverage_fraction')}",
        f"- Coverage incomplete: `{payload.get('sampling_sufficiency', {}).get('coverage_incomplete')}`",
        f"- Feature matrix: `{payload.get('feature_matrix_path')}`",
        f"- Manifold regions: `{json.dumps(payload.get('manifold_region_counts', {}), sort_keys=True)}`",
        "",
        "## Problems",
        "",
    ]
    for summary in payload.get("problem_summaries", []):
        lines.extend(
            [
                f"### Problem `{summary.get('problem_id')}`",
                "",
                f"- Valid candidates: {summary.get('valid_candidate_count')}",
                f"- State count: {summary.get('state_count')}",
                f"- Stable state count: {summary.get('stable_state_count')}",
                f"- Recommended dynamic conformer count: {summary.get('recommended_conformer_count')}",
                "",
            ]
        )
    lines.extend(["## States", ""])
    for state in payload.get("states", []):
        lines.append(
            "- "
            f"`{state.get('state_id')}` problem={state.get('problem_id')} "
            f"members={state.get('member_count')} occupancy={state.get('occupancy')} "
            f"delta_g_proxy={state.get('delta_g_proxy')} stable_fraction={state.get('md_stable_fraction')} "
            f"representative=`{state.get('representative_candidate_id')}`"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in payload.get("sampling_sufficiency", {}).get("limitations", []))
    lines.append("")
    return "\n".join(lines)


def load_latest_conformation_evidence(run_dir: Path) -> dict:
    """Load the latest conformation evidence payload from a run.

    Args:
        run_dir: Run directory.

    Returns:
        Parsed evidence payload or an empty dictionary when absent.
    """

    manifests = sorted((run_dir / "artifacts" / "conformation").glob("iter_*/conformation_evidence.json"))
    if not manifests:
        return {}
    return _read_json(manifests[-1], {})


def load_conformation_evidence(run_dir: Path, iteration: int) -> dict:
    """Load conformation evidence for a specific iteration.

    Args:
        run_dir: Run directory.
        iteration: Iteration number.

    Returns:
        Parsed evidence payload or an empty dictionary when absent.
    """

    return _read_json(run_dir / "artifacts" / "conformation" / f"iter_{iteration:03d}" / "conformation_evidence.json", {})


def candidate_id_from_record(record: dict) -> str:
    """Build the workflow candidate ID for one manifest record.

    Args:
        record: Structure manifest record dictionary.

    Returns:
        Candidate ID used by MD, conformation, and submission artifacts.
    """

    return f"{record.get('problem_id')}_iter{int(record.get('iteration', 1)):03d}_conf{int(record.get('conformer_id', 0)):02d}"


def _cluster_problem(problem_id: str, items: list[dict], rmsd_threshold: float) -> dict:
    """Cluster one problem's candidates by greedy CA-RMSD basins.

    Args:
        problem_id: Problem identifier.
        items: Candidate items for this problem.
        rmsd_threshold: Maximum RMSD to join an existing state.

    Returns:
        Problem-local candidates, state summaries, and problem summary.
    """

    valid_items = [item for item in sorted(items, key=lambda entry: entry["conformer_id"]) if item["valid"] and item["coords"]]
    invalid_items = [item for item in items if item not in valid_items]
    clusters: list[dict] = []
    for item in valid_items:
        best_cluster = None
        best_rmsd = float("inf")
        for cluster in clusters:
            rmsd = _aligned_ca_rmsd(item["coords"], cluster["representative_coords"])
            if rmsd < best_rmsd:
                best_cluster = cluster
                best_rmsd = rmsd
        if best_cluster is None or best_rmsd > rmsd_threshold:
            clusters.append({"members": [item], "representative_coords": item["coords"]})
        else:
            best_cluster["members"].append(item)
            best_cluster["representative_coords"] = _cluster_medoid(best_cluster["members"])["coords"]

    total_valid = max(1, len(valid_items))
    max_occupancy = max((len(cluster["members"]) / total_valid for cluster in clusters), default=1.0)
    candidate_records: list[dict] = []
    state_records: list[dict] = []
    stable_state_count = 0
    for state_index, cluster in enumerate(clusters, start=1):
        state_id = f"{problem_id}_state_{state_index:02d}"
        members = cluster["members"]
        representative = _select_state_representative(members)
        occupancy = len(members) / total_valid
        delta_g = -math.log(max(occupancy, 1e-6) / max(max_occupancy, 1e-6))
        state_stable_fraction = _state_stable_fraction(members)
        if state_stable_fraction > 0:
            stable_state_count += 1
        for item in members:
            mean_rmsd = _mean_rmsd_to_members(item, members)
            precision_risk = _precision_risk_state(item, mean_rmsd)
            low_support = bool(len(members) == 1 and len(valid_items) > 1 and state_stable_fraction == 0.0)
            role = "state_representative" if item["candidate_id"] == representative["candidate_id"] else "same_state_member"
            candidate_records.append(_public_candidate(item, state_id, occupancy, delta_g, mean_rmsd, precision_risk, low_support, role, state_stable_fraction))
        state_records.append(
            {
                "state_id": state_id,
                "problem_id": problem_id,
                "member_count": len(members),
                "candidate_ids": [item["candidate_id"] for item in members],
                "representative_candidate_id": representative["candidate_id"],
                "occupancy": round(occupancy, 4),
                "delta_g_proxy": round(delta_g, 4),
                "md_stable_fraction": round(state_stable_fraction, 4),
                "mean_md_confidence": round(_mean([item["md"]["mean_confidence"] for item in members]), 4),
                "low_support_state": bool(len(members) == 1 and len(valid_items) > 1),
                "manifold_region": _manifold_region(
                    occupancy=occupancy,
                    delta_g_proxy=delta_g,
                    stable_fraction=state_stable_fraction,
                    precision_risk=False,
                    low_support=bool(len(members) == 1 and len(valid_items) > 1),
                ),
                "state_projection": None,
            }
        )

    for item in invalid_items:
        candidate_records.append(
            _public_candidate(
                item,
                f"{problem_id}_invalid_state",
                0.0,
                None,
                None,
                True,
                False,
                "invalid_structure",
                0.0,
            )
        )

    candidate_records, feature_rows = _attach_feature_matrix(candidate_records)
    state_records = _attach_state_projections(state_records, candidate_records)
    manifold_region_counts = _count_by(candidate_records, "manifold_region")
    recommended = _recommended_conformer_count(len(clusters), stable_state_count, len(valid_items))
    return {
        "candidates": sorted(candidate_records, key=lambda entry: (entry["problem_id"], entry["conformer_id"])),
        "states": state_records,
        "problem_summary": {
            "problem_id": problem_id,
            "candidate_count": len(items),
            "valid_candidate_count": len(valid_items),
            "state_count": len(clusters),
            "stable_state_count": stable_state_count,
            "recommended_conformer_count": recommended,
            "feature_matrix_rows": len(feature_rows),
            "manifold_region_counts": manifold_region_counts,
        },
        "feature_matrix": feature_rows,
    }


def _public_candidate(
    item: dict,
    state_id: str,
    occupancy: float,
    delta_g: float | None,
    mean_state_rmsd: float | None,
    precision_risk: bool,
    low_support: bool,
    role: str,
    md_stable_fraction: float,
) -> dict:
    """Convert an internal candidate item to public evidence fields.

    Args:
        item: Internal candidate item.
        state_id: Assigned conformation state ID.
        occupancy: State occupancy proxy.
        delta_g: Occupancy-derived free-energy proxy.
        mean_state_rmsd: Mean CA-RMSD to members of the assigned state.
        precision_risk: Whether the state is risky for precision.
        low_support: Whether the state has low support.
        role: Selection role within the state.

    Returns:
        Public candidate evidence record.
    """

    recommendation = "consider_for_submission"
    if role == "invalid_structure":
        recommendation = "do_not_submit_invalid"
    elif precision_risk:
        recommendation = "precision_risk_state_requires_manual_review"
    elif low_support:
        recommendation = "low_support_state_keep_as_uncertainty_signal"
    elif role == "state_representative":
        recommendation = "preferred_state_representative"
    return {
        "candidate_id": item["candidate_id"],
        "problem_id": item["problem_id"],
        "conformer_id": item["conformer_id"],
        "iteration": item["iteration"],
        "structure_path": item["structure_path"],
        "valid": item["valid"],
        "state_id": state_id,
        "cluster_id": state_id,
        "selection_role": role,
        "state_occupancy": round(float(occupancy), 4),
        "delta_g_proxy": round(float(delta_g), 4) if delta_g is not None else None,
        "mean_state_ca_rmsd": round(float(mean_state_rmsd), 4) if mean_state_rmsd is not None else None,
        "radius_of_gyration": item["radius_of_gyration"],
        "rg_ratio": item["rg_ratio"],
        "clash_proxy": item["clash_proxy"],
        "precision_risk_state": precision_risk,
        "low_support_state": low_support,
        "md": item["md"],
        "trajectory_label_source": item["md"].get("trajectory_label_source"),
        "trajectory_state_label_count": item["md"].get("trajectory_state_label_count", 0),
        "trajectory_true_label_count": item["md"].get("trajectory_true_label_count", 0),
        "trajectory_dominant_state_id": item["md"].get("trajectory_dominant_state_id"),
        "trajectory_dominant_state_fraction": item["md"].get("trajectory_dominant_state_fraction", 0.0),
        "trajectory_state_ids": item["md"].get("trajectory_state_ids", []),
        "trajectory_derived_labels": item["md"].get("trajectory_derived_labels", {}),
        "md_stable_fraction": round(md_stable_fraction, 4),
        "transition_proxy": round(_transition_proxy(occupancy, delta_g, precision_risk, low_support), 4),
        "near_fel_minimum": bool(delta_g is not None and delta_g <= 0.25 and md_stable_fraction >= 0.5 and not precision_risk),
        "manifold_region": _manifold_region(
            occupancy=occupancy,
            delta_g_proxy=delta_g,
            stable_fraction=md_stable_fraction,
            precision_risk=precision_risk,
            low_support=low_support,
        ),
        "feature_profile": _feature_profile(
            item,
            occupancy=occupancy,
            delta_g_proxy=delta_g,
            mean_state_rmsd=mean_state_rmsd,
            precision_risk=precision_risk,
            low_support=low_support,
            md_stable_fraction=md_stable_fraction,
        ),
        "candidate_recommendation": recommendation,
    }


def _recommended_conformer_count(state_count: int, stable_state_count: int, valid_count: int) -> int:
    """Choose a dynamic per-problem conformer count from evidence.

    Args:
        state_count: Number of valid conformation states.
        stable_state_count: Number of states supported by stable MD evidence.
        valid_count: Valid generated candidate count.

    Returns:
        Recommended count bounded by the competition limit.
    """

    if valid_count <= 0:
        return 0
    if stable_state_count > 0:
        return max(1, min(10, stable_state_count))
    if state_count > 0:
        return max(1, min(10, state_count))
    return min(10, valid_count)


def _attach_feature_matrix(candidate_records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Attach a compact feature matrix and low-dimensional manifold projection.

    Args:
        candidate_records: Candidate evidence records.

    Returns:
        Updated candidates and feature-matrix rows.
    """

    feature_names = [
        "radius_of_gyration",
        "rg_ratio",
        "clash_proxy",
        "contact_density",
        "curvature_proxy",
        "md_stable_fraction",
        "md_mean_confidence",
        "state_occupancy",
        "delta_g_proxy",
        "mean_state_ca_rmsd",
        "precision_risk_state",
        "low_support_state",
        "transition_proxy",
        "near_fel_minimum",
    ]
    rows = []
    feature_matrix = []
    for candidate in candidate_records:
        profile = dict(candidate.get("feature_profile", {}))
        feature_vector = [float(profile.get(name, 0.0) or 0.0) for name in feature_names]
        feature_matrix.append(feature_vector)
        rows.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "problem_id": candidate.get("problem_id"),
                "state_id": candidate.get("state_id"),
                "feature_profile": profile,
                "feature_vector": feature_vector,
                "manifold_region": candidate.get("manifold_region"),
            }
        )
    projection = _project_feature_matrix(feature_matrix)
    for candidate, row, projected in zip(candidate_records, rows, projection):
        candidate["feature_names"] = feature_names
        candidate["feature_vector"] = row["feature_vector"]
        candidate["manifold_projection"] = projected
        row["manifold_projection"] = projected
    return candidate_records, rows


def _attach_state_projections(state_records: list[dict], candidate_records: list[dict]) -> list[dict]:
    """Attach state-level projection summaries from candidate projections.

    Args:
        state_records: State summaries.
        candidate_records: Candidate evidence records with projections.

    Returns:
        State summaries with projection payloads.
    """

    projection_by_state: dict[str, list[dict]] = {}
    for candidate in candidate_records:
        state_id = str(candidate.get("state_id") or "")
        if not state_id:
            continue
        projection_by_state.setdefault(state_id, []).append(candidate.get("manifold_projection", {}))
    updated = []
    for state in state_records:
        state_id = str(state.get("state_id") or "")
        projections = projection_by_state.get(state_id, [])
        updated.append(
            {
                **state,
                "state_projection": _mean_projection(projections),
            }
        )
    return updated


def _project_feature_matrix(feature_matrix: list[list[float]]) -> list[dict]:
    """Project the feature matrix into a compact 2D manifold proxy.

    Args:
        feature_matrix: Candidate feature vectors.

    Returns:
        Projection payloads aligned with the input rows.
    """

    if not feature_matrix:
        return []
    if len(feature_matrix) == 1:
        return [{"pc1": 0.0, "pc2": 0.0, "projection_method": "single_point", "projection_rank": 1}]
    try:
        import numpy as np

        matrix = np.asarray(feature_matrix, dtype=float)
        matrix = matrix - matrix.mean(axis=0, keepdims=True)
        scales = matrix.std(axis=0, keepdims=True)
        scales[scales == 0] = 1.0
        normalized = matrix / scales
        _, _, vh = np.linalg.svd(normalized, full_matrices=False)
        basis = vh[:2].T
        projected = normalized @ basis
        return [
            {
                "pc1": round(float(point[0]), 4),
                "pc2": round(float(point[1]) if len(point) > 1 else 0.0, 4),
                "projection_method": "pca_proxy",
                "projection_rank": index + 1,
            }
            for index, point in enumerate(projected)
        ]
    except Exception:
        total = max(1, len(feature_matrix) - 1)
        fallback = []
        for index, vector in enumerate(feature_matrix, start=1):
            pc1 = vector[0] - vector[4] + 0.5 * vector[5] - 0.3 * vector[10]
            pc2 = vector[1] + vector[3] - vector[7] + 0.5 * vector[12]
            fallback.append(
                {
                    "pc1": round(float(pc1), 4),
                    "pc2": round(float(pc2), 4),
                    "projection_method": "weighted_fallback",
                    "projection_rank": index,
                }
            )
        return fallback


def _mean_projection(projections: list[dict]) -> dict:
    """Average a set of 2D projections into one state-level summary.

    Args:
        projections: Projection payloads for one state.

    Returns:
        Averaged projection summary.
    """

    if not projections:
        return {"pc1": 0.0, "pc2": 0.0, "projection_method": "empty"}
    pc1 = sum(float(item.get("pc1", 0.0) or 0.0) for item in projections) / len(projections)
    pc2 = sum(float(item.get("pc2", 0.0) or 0.0) for item in projections) / len(projections)
    return {
        "pc1": round(pc1, 4),
        "pc2": round(pc2, 4),
        "projection_method": "state_mean",
        "member_count": len(projections),
    }


def _contact_density(coords: list[tuple[float, float, float]]) -> float:
    """Estimate compactness through CA-CA contact density.

    Args:
        coords: CA coordinate list.

    Returns:
        Normalized contact-density proxy in [0, 1].
    """

    if len(coords) < 2:
        return 0.0
    contact_cutoff_sq = 8.0 * 8.0
    contacts = 0
    pairs = 0
    for index, left in enumerate(coords):
        for right in coords[index + 1 :]:
            pairs += 1
            dx = left[0] - right[0]
            dy = left[1] - right[1]
            dz = left[2] - right[2]
            if dx * dx + dy * dy + dz * dz <= contact_cutoff_sq:
                contacts += 1
    return contacts / max(1, pairs)


def _curvature_proxy(coords: list[tuple[float, float, float]]) -> float:
    """Estimate a backbone-curvature proxy from CA triplets.

    Args:
        coords: CA coordinate list ordered by residue position.

    Returns:
        Curvature proxy in [0, 1].
    """

    if len(coords) < 3:
        return 0.0
    scores = []
    for left, middle, right in zip(coords, coords[1:], coords[2:]):
        left_vec = (middle[0] - left[0], middle[1] - left[1], middle[2] - left[2])
        right_vec = (right[0] - middle[0], right[1] - middle[1], right[2] - middle[2])
        left_norm = math.sqrt(sum(component * component for component in left_vec))
        right_norm = math.sqrt(sum(component * component for component in right_vec))
        if left_norm == 0.0 or right_norm == 0.0:
            continue
        cosine = sum(a * b for a, b in zip(left_vec, right_vec)) / (left_norm * right_norm)
        cosine = max(-1.0, min(1.0, cosine))
        scores.append(0.5 * (1.0 - cosine))
    return sum(scores) / len(scores) if scores else 0.0


def _feature_profile(
    item: dict,
    occupancy: float,
    delta_g_proxy: float | None,
    mean_state_rmsd: float | None,
    precision_risk: bool,
    low_support: bool,
    md_stable_fraction: float,
) -> dict:
    """Build a compact mesoscopic feature profile for one candidate.

    Args:
        item: Candidate item.
        occupancy: State occupancy proxy.
        delta_g_proxy: Occupancy-derived free-energy proxy.
        mean_state_rmsd: Mean state RMSD.
        precision_risk: Whether the candidate is precision-risky.
        low_support: Whether the state has low support.
        md_stable_fraction: Mean stable fraction over the state.

    Returns:
        Feature profile dictionary.
    """

    md_summary = item.get("md", {})
    contact_density = _contact_density(item.get("coords", []))
    curvature_proxy = _curvature_proxy(item.get("coords", []))
    transition_proxy = _transition_proxy(occupancy, delta_g_proxy, precision_risk, low_support)
    return {
        "radius_of_gyration": round(float(item.get("radius_of_gyration", 0.0) or 0.0), 4),
        "rg_ratio": round(float(item.get("rg_ratio", 0.0) or 0.0), 4),
        "clash_proxy": round(float(item.get("clash_proxy", 0.0) or 0.0), 4),
        "contact_density": round(contact_density, 4),
        "curvature_proxy": round(curvature_proxy, 4),
        "md_stable_fraction": round(float(md_stable_fraction or 0.0), 4),
        "md_mean_confidence": round(float(md_summary.get("mean_confidence", 0.0) or 0.0), 4),
        "state_occupancy": round(float(occupancy or 0.0), 4),
        "delta_g_proxy": round(float(delta_g_proxy or 0.0), 4),
        "mean_state_ca_rmsd": round(float(mean_state_rmsd or 0.0), 4),
        "precision_risk_state": 1.0 if precision_risk else 0.0,
        "low_support_state": 1.0 if low_support else 0.0,
        "transition_proxy": round(float(transition_proxy), 4),
        "near_fel_minimum": 1.0 if bool(delta_g_proxy is not None and delta_g_proxy <= 0.25 and md_stable_fraction >= 0.5 and not precision_risk) else 0.0,
    }


def _transition_proxy(occupancy: float, delta_g_proxy: float | None, precision_risk: bool, low_support: bool) -> float:
    """Build a lightweight transition-state proxy.

    Args:
        occupancy: State occupancy proxy.
        delta_g_proxy: Occupancy-derived free-energy proxy.
        precision_risk: Whether the state is precision risky.
        low_support: Whether the state is low support.

    Returns:
        Transition proxy score in [0, 1].
    """

    proxy = max(0.0, 1.0 - float(occupancy or 0.0))
    if delta_g_proxy is not None:
        proxy += min(0.4, max(0.0, float(delta_g_proxy) / 4.0))
    if precision_risk:
        proxy += 0.25
    if low_support:
        proxy += 0.2
    return max(0.0, min(1.0, proxy))


def _manifold_region(
    occupancy: float,
    delta_g_proxy: float | None,
    stable_fraction: float,
    precision_risk: bool,
    low_support: bool,
) -> str:
    """Classify one candidate into a coarse manifold region.

    Args:
        occupancy: State occupancy proxy.
        delta_g_proxy: Occupancy-derived free-energy proxy.
        stable_fraction: State-level stable fraction.
        precision_risk: Whether the state is precision risky.
        low_support: Whether the state has low support.

    Returns:
        Coarse manifold-region label.
    """

    if precision_risk:
        return "high_risk_edge"
    if low_support:
        return "uncertain_hole"
    if delta_g_proxy is not None and delta_g_proxy <= 0.25 and stable_fraction >= 0.5:
        return "stable_basin_core"
    if occupancy >= 0.25 or stable_fraction > 0.0:
        return "transition_edge"
    return "coverage_gap_region"


def _count_by(records: list[dict], field: str) -> dict:
    """Count record values for one field.

    Args:
        records: Record list.
        field: Field name to count.

    Returns:
        Count dictionary keyed by field values.
    """

    counts: dict[str, int] = {}
    for record in records:
        key = str(record.get(field))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _feature_matrix_payload(iteration: int, candidates: list[dict]) -> dict:
    """Build the serializable conformation feature-matrix artifact.

    Args:
        iteration: Active iteration number.
        candidates: Candidate evidence records.

    Returns:
        Feature-matrix artifact payload.
    """

    if not candidates:
        return {
            "schema_version": "conformation-feature-matrix-v1",
            "iteration": iteration,
            "feature_names": [],
            "rows": [],
        }
    feature_names = list(candidates[0].get("feature_names", []))
    rows = []
    for candidate in candidates:
        rows.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "problem_id": candidate.get("problem_id"),
                "state_id": candidate.get("state_id"),
                "manifold_region": candidate.get("manifold_region"),
                "feature_names": feature_names,
                "feature_vector": candidate.get("feature_vector", []),
                "feature_profile": candidate.get("feature_profile", {}),
                "manifold_projection": candidate.get("manifold_projection", {}),
            }
        )
    return {
        "schema_version": "conformation-feature-matrix-v1",
        "iteration": iteration,
        "feature_names": feature_names,
        "row_count": len(rows),
        "rows": rows,
    }


def _select_state_representative(members: list[dict]) -> dict:
    """Select the representative nearest the state minimum proxy.

    Args:
        members: Cluster members.

    Returns:
        Candidate item selected as representative.
    """

    return sorted(
        members,
        key=lambda item: (
            item["md"]["stable_fraction"],
            item["md"]["mean_confidence"],
            -_mean_rmsd_to_members(item, members),
            -item["clash_proxy"],
            -item["conformer_id"],
        ),
        reverse=True,
    )[0]


def _cluster_medoid(members: list[dict]) -> dict:
    """Return the member with lowest mean RMSD to other members.

    Args:
        members: Cluster members.

    Returns:
        Medoid member item.
    """

    return min(members, key=lambda item: _mean_rmsd_to_members(item, members))


def _mean_rmsd_to_members(item: dict, members: list[dict]) -> float:
    """Compute mean CA-RMSD from one item to a member set.

    Args:
        item: Candidate item.
        members: Candidate member set.

    Returns:
        Mean RMSD in Å.
    """

    values = [_aligned_ca_rmsd(item["coords"], other["coords"]) for other in members if other is not item]
    return sum(values) / len(values) if values else 0.0


def _state_stable_fraction(members: list[dict]) -> float:
    """Compute state-level MD stable fraction.

    Args:
        members: Cluster members.

    Returns:
        Mean stable fraction across members with MD evidence.
    """

    values = [item["md"]["stable_fraction"] for item in members if item["md"]["label_count"] > 0]
    return _mean(values)


def _precision_risk_state(item: dict, mean_state_rmsd: float) -> bool:
    """Flag precision-risk states without deleting them.

    Args:
        item: Candidate item.
        mean_state_rmsd: Mean RMSD to assigned state members.

    Returns:
        True when geometry or MD strongly indicates precision risk.
    """

    if not item["valid"]:
        return True
    if item["clash_proxy"] > 0.05:
        return True
    if item["rg_ratio"] and (item["rg_ratio"] < 0.45 or item["rg_ratio"] > 2.3):
        return True
    if item["md"]["label_count"] > 0 and item["md"]["stable_fraction"] == 0.0 and item["md"]["mean_confidence"] >= 0.45:
        return True
    return bool(mean_state_rmsd > 18.0)


def _summarize_candidate_labels(labels: list[dict]) -> dict:
    """Aggregate replicate-level MD labels for one candidate.

    Args:
        labels: Physical label records.

    Returns:
        Candidate-level MD summary.
    """

    if not labels:
        return {
            "label_count": 0,
            "replicate_count": 0,
            "stable_replicate_count": 0,
            "stable_fraction": 0.0,
            "mean_confidence": 0.0,
            "sampling_ps_total": 0.0,
            "md_job_ids": [],
            "limitations": ["No MD labels were available for this candidate."],
        }
    confidences = [float(label.get("quality", {}).get("confidence", 0.0) or 0.0) for label in labels]
    stable = [label for label in labels if label.get("labels", {}).get("stable_after_relaxation")]
    sampling = [float(label.get("labels", {}).get("sampling_length_ps", 0.0) or 0.0) for label in labels]
    trajectory_summary = _trajectory_candidate_summary(labels)
    return {
        "label_count": len(labels),
        "replicate_count": len(labels),
        "stable_replicate_count": len(stable),
        "stable_fraction": round(len(stable) / max(1, len(labels)), 4),
        "mean_confidence": round(_mean(confidences), 4),
        "sampling_ps_total": round(sum(sampling), 4),
        "md_job_ids": [label.get("md_job_id") for label in labels],
        "limitations": sorted({limitation for label in labels for limitation in label.get("quality", {}).get("limitations", [])}),
        **trajectory_summary,
    }


def _trajectory_candidate_summary(labels: list[dict]) -> dict:
    """Summarize trajectory-merged labels for one conformation candidate.

    Args:
        labels: Candidate physical-label records.

    Returns:
        Candidate-level trajectory label summary for conformation evidence.
    """

    summaries = [trajectory_summary_from_label(label) for label in labels]
    true_summaries = [item for item in summaries if item.get("has_true_trajectory_evidence")]
    if not true_summaries:
        return {
            "trajectory_label_source": None,
            "trajectory_state_label_count": 0,
            "trajectory_true_label_count": 0,
            "trajectory_dominant_state_id": None,
            "trajectory_dominant_state_fraction": 0.0,
            "trajectory_state_ids": [],
            "trajectory_derived_labels": {},
        }
    state_counts = Counter(str(item.get("dominant_state_id") or "unknown_state") for item in true_summaries)
    dominant_state_id, _ = state_counts.most_common(1)[0]
    dominant = max(
        [item for item in true_summaries if str(item.get("dominant_state_id") or "unknown_state") == dominant_state_id],
        key=lambda item: float(item.get("dominant_state_fraction", 0.0) or 0.0),
    )
    return {
        "trajectory_label_source": "true_trajectory_analysis",
        "trajectory_state_label_count": sum(int(item.get("trajectory_state_label_count", 0) or 0) for item in summaries),
        "trajectory_true_label_count": sum(int(item.get("true_trajectory_state_label_count", 0) or 0) for item in true_summaries),
        "trajectory_dominant_state_id": dominant_state_id,
        "trajectory_dominant_state_fraction": dominant.get("dominant_state_fraction", 0.0),
        "trajectory_state_ids": sorted({state_id for item in true_summaries for state_id in item.get("state_ids", [])}),
        "trajectory_derived_labels": dominant.get("derived_labels", {}),
    }


def _load_manifest_records(run_dir: Path, iteration: int) -> list[dict]:
    """Load structure manifest records for an iteration.

    Args:
        run_dir: Run directory.
        iteration: Iteration number.

    Returns:
        List of manifest record dictionaries.
    """

    path = run_dir / "artifacts" / "experiments" / f"iter_{iteration:03d}" / "structure_manifest.json"
    if not path.exists():
        path = run_dir / "artifacts" / "structures" / "structure_manifest.json"
    payload = _read_json(path, {"records": []})
    return [dict(record) for record in payload.get("records", [])]


def _load_validation_map(run_dir: Path, iteration: int) -> dict:
    """Load validation entries keyed by absolute and relative paths.

    Args:
        run_dir: Run directory.
        iteration: Iteration number.

    Returns:
        Validation map.
    """

    metrics = _read_json(run_dir / "artifacts" / "experiments" / f"iter_{iteration:03d}" / "metrics.json", {})
    mapping = {}
    for item in metrics.get("validations", []):
        path = item.get("cif_path")
        if path:
            mapping[path] = item
            try:
                mapping[str(Path(path).relative_to(run_dir))] = item
            except Exception:
                pass
    return mapping


def _load_physical_labels(run_dir: Path, iteration: int) -> dict[str, list[dict]]:
    """Load physical labels grouped by candidate ID.

    Args:
        run_dir: Run directory.
        iteration: Iteration number.

    Returns:
        Candidate-to-labels mapping.
    """

    grouped: dict[str, list[dict]] = {}
    for payload in load_preferred_physical_labels(run_dir, iteration):
        grouped.setdefault(str(payload.get("candidate_id")), []).append(payload)
    return grouped


def _ca_coords(path: Path) -> list[tuple[float, float, float]]:
    """Read CA coordinates from an mmCIF path.

    Args:
        path: mmCIF path.

    Returns:
        CA coordinate tuples.
    """

    return [(atom.x, atom.y, atom.z) for atom in parse_mmcif_atoms(path) if atom.atom_name == "CA"]


def _aligned_ca_rmsd(left: list[tuple[float, float, float]], right: list[tuple[float, float, float]]) -> float:
    """Compute aligned CA-RMSD with a no-NumPy fallback.

    Args:
        left: First coordinate list.
        right: Second coordinate list.

    Returns:
        RMSD in Å, or infinity when lists are incompatible.
    """

    if len(left) != len(right) or not left:
        return float("inf")
    try:
        import numpy as np

        left_array = np.asarray(left, dtype=float)
        right_array = np.asarray(right, dtype=float)
        left_centered = left_array - left_array.mean(axis=0)
        right_centered = right_array - right_array.mean(axis=0)
        covariance = left_centered.T @ right_centered
        left_svd, _, right_svd_t = np.linalg.svd(covariance)
        correction = np.eye(3)
        correction[-1, -1] = np.sign(np.linalg.det(left_svd @ right_svd_t)) or 1.0
        rotation = left_svd @ correction @ right_svd_t
        diff = left_centered @ rotation - right_centered
        return float(np.sqrt((diff * diff).sum() / len(left_array)))
    except Exception:
        left_center = _centroid(left)
        right_center = _centroid(right)
        total = 0.0
        for left_coord, right_coord in zip(left, right):
            dx = (left_coord[0] - left_center[0]) - (right_coord[0] - right_center[0])
            dy = (left_coord[1] - left_center[1]) - (right_coord[1] - right_center[1])
            dz = (left_coord[2] - left_center[2]) - (right_coord[2] - right_center[2])
            total += dx * dx + dy * dy + dz * dz
        return math.sqrt(total / len(left))


def _radius_of_gyration(coords: list[tuple[float, float, float]]) -> float:
    """Compute CA radius of gyration.

    Args:
        coords: CA coordinate tuples.

    Returns:
        Radius of gyration in Å.
    """

    if not coords:
        return 0.0
    center = _centroid(coords)
    return round(math.sqrt(sum((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2 for x, y, z in coords) / len(coords)), 4)


def _rg_ratio(coords: list[tuple[float, float, float]]) -> float:
    """Compute observed/expected radius-of-gyration ratio.

    Args:
        coords: CA coordinate tuples.

    Returns:
        Compactness ratio.
    """

    if not coords:
        return 0.0
    expected = max(1.0, 2.2 * (len(coords) ** (1.0 / 3.0)))
    return round(_radius_of_gyration(coords) / expected, 4)


def _ca_clash_proxy(coords: list[tuple[float, float, float]]) -> float:
    """Estimate CA clash fraction.

    Args:
        coords: CA coordinate tuples.

    Returns:
        Clash proxy in [0, 1].
    """

    if len(coords) < 3:
        return 1.0 if not coords else 0.0
    clashes = 0
    possible = 0
    for index, coord_i in enumerate(coords):
        for coord_j in coords[index + 2 :]:
            possible += 1
            distance = math.sqrt((coord_i[0] - coord_j[0]) ** 2 + (coord_i[1] - coord_j[1]) ** 2 + (coord_i[2] - coord_j[2]) ** 2)
            if distance < 2.0:
                clashes += 1
    return round(clashes / max(1, possible), 4)


def _centroid(coords: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Compute a coordinate centroid.

    Args:
        coords: Coordinate tuples.

    Returns:
        Mean x/y/z tuple.
    """

    count = len(coords)
    return (
        sum(coord[0] for coord in coords) / count,
        sum(coord[1] for coord in coords) / count,
        sum(coord[2] for coord in coords) / count,
    )


def _mean(values: list[float]) -> float:
    """Compute a safe arithmetic mean.

    Args:
        values: Numeric values.

    Returns:
        Mean or zero for empty input.
    """

    return sum(values) / len(values) if values else 0.0


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON with a fallback default.

    Args:
        path: JSON path.
        default: Default payload.

    Returns:
        Parsed JSON or default.
    """

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _sort_key(value: str) -> tuple[int, str]:
    """Sort numeric problem IDs before lexical IDs.

    Args:
        value: Problem ID.

    Returns:
        Sort key tuple.
    """

    return (0, f"{int(value):012d}") if str(value).isdigit() else (1, str(value))


# End of file: builds conformation-state, FEL-proxy, and MD-stability evidence.
