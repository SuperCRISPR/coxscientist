from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json
import math
import shutil

from project_tool.evaluation.conformation import load_conformation_evidence, load_latest_conformation_evidence


PACKAGE_POLICIES = ("full_coverage", "cluster_fel_balanced", "precision_conservative", "md_supported", "md_stable_clusters")


def package_submission(run_dir: Path, dry_run: bool = True) -> Path:
    """Package the selected compatibility submission into `output.zip`.

    Args:
        run_dir: Run directory containing final structure artifacts.
        dry_run: Reserved compatibility flag; packaging is always written.

    Returns:
        Path to `artifacts/submission/output.zip`.
    """

    result = package_submission_variants(run_dir, dry_run=dry_run)
    return Path(result["selected_package"])


def package_submission_variants(run_dir: Path, dry_run: bool = True) -> dict:
    """Build full-coverage, conservative, and MD-supported submission packages.

    Args:
        run_dir: Run directory containing final or current structure manifests.
        dry_run: Reserved compatibility flag; packaging is always written.

    Returns:
        Serializable summary with policy package paths and the selected compatibility package.
    """

    manifest_path = _select_manifest(run_dir)
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing structure manifest: {manifest_path}")
    agent_log = run_dir / "logs/agent.log"
    if not agent_log.exists():
        raise FileNotFoundError(f"missing agent.log: {agent_log}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evaluation = _read_json(_select_metrics(run_dir), {})
    md_evidence = _load_md_evidence(run_dir)
    conformation = _load_manifest_conformation_evidence(run_dir, manifest_path)
    records = _annotate_records(manifest.get("records", []), run_dir, evaluation, md_evidence, conformation)
    output_root = run_dir / "artifacts" / "submission"
    output_root.mkdir(parents=True, exist_ok=True)
    policy_results = []
    for policy in PACKAGE_POLICIES:
        selected = _select_records_for_policy(records, policy, conformation)
        policy_dir = output_root / policy
        policy_dir.mkdir(parents=True, exist_ok=True)
        output_path = policy_dir / "output.zip"
        _write_zip(run_dir, output_path, selected, agent_log)
        manifest_payload = _package_manifest(policy, output_path, selected, records, manifest_path, evaluation)
        (policy_dir / "package_manifest.json").write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        (policy_dir / "selection_policy.json").write_text(json.dumps(_policy_payload(policy), ensure_ascii=False, indent=2), encoding="utf-8")
        (policy_dir / "final_metrics.json").write_text(json.dumps(_policy_metrics(policy, selected, records, evaluation), ensure_ascii=False, indent=2), encoding="utf-8")
        (policy_dir / "selection_report.md").write_text(_render_policy_report(policy, selected, records), encoding="utf-8")
        policy_results.append(
            {
                "policy": policy,
                "output_zip": str(output_path),
                "relative_output_zip": str(output_path.relative_to(run_dir)),
                "selected_count": len(selected),
                "problem_counts": _problem_counts(selected),
                "md_stable_problem_counts": _problem_counts([item for item in selected if item.get("md_stable")]),
                "md_evidence_problem_counts": _problem_counts([item for item in selected if item.get("md_evidence_available")]),
                "md_stable_count": sum(1 for item in selected if item.get("md_stable")),
                "md_evidence_count": sum(1 for item in selected if item.get("md_evidence_available")),
                "precision_risk_count": sum(1 for item in selected if item.get("precision_risk")),
                "cluster_count": len({item.get("cluster_id") for item in selected if item.get("cluster_id")}),
                "stable_cluster_count": len({item.get("cluster_id") for item in selected if item.get("cluster_id") and item.get("md_stable")}),
            }
        )
    selected_policy, selected_policy_reason, policy_ranking = _choose_default_policy(policy_results)
    selected_package = output_root / selected_policy / "output.zip"
    compatibility_path = output_root / "output.zip"
    shutil.copyfile(selected_package, compatibility_path)
    summary = {
        "schema_version": "submission-package-variants-v2",
        "source_manifest": str(manifest_path.relative_to(run_dir)),
        "selected_policy": selected_policy,
        "selected_policy_reason": selected_policy_reason,
        "selected_package": str(compatibility_path),
        "relative_selected_package": str(compatibility_path.relative_to(run_dir)),
        "selected_policy_package": str(selected_package),
        "relative_selected_policy_package": str(selected_package.relative_to(run_dir)),
        "compatibility_copy_relation": {
            "copy_from": str(selected_package.relative_to(run_dir)),
            "copy_to": str(compatibility_path.relative_to(run_dir)),
        },
        "policy_ranking": policy_ranking,
        "policy_packages": policy_results,
    }
    (output_root / "package_variants_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_zip(run_dir: Path, output_path: Path, records: list[dict], agent_log: Path) -> None:
    """Write one flat-layout submission ZIP.

    Args:
        run_dir: Run directory.
        output_path: Destination ZIP path.
        records: Selected annotated records.
        agent_log: Agent log path.

    Returns:
        None.
    """

    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as archive:
        counts: dict[str, int] = {}
        for record in records:
            problem_id = str(record["problem_id"])
            counts[problem_id] = counts.get(problem_id, 0) + 1
            if counts[problem_id] > 10:
                continue
            source = run_dir / record["cif_path"]
            if not source.exists():
                raise FileNotFoundError(f"missing structure file: {source}")
            arcname = f"{problem_id}_conf{counts[problem_id]}_pred.cif"
            archive.write(source, arcname)
        archive.write(agent_log, "agent.log")


def _select_records_for_policy(records: list[dict], policy: str, conformation: dict | None = None) -> list[dict]:
    """Select annotated records for one policy.

    Args:
        records: Annotated manifest records.
        policy: Policy name.
        conformation: Optional latest conformation evidence payload.

    Returns:
        Selected annotated records.
    """

    conformation = conformation or {}
    conformation_problem_summaries = {
        str(item.get("problem_id")): item for item in conformation.get("problem_summaries", [])
    }
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(str(record["problem_id"]), []).append(record)
    selected = []
    for problem_id in sorted(grouped, key=_sort_key):
        candidates = sorted(grouped[problem_id], key=lambda item: item["selection_score"], reverse=True)
        chosen = _select_problem_candidates(candidates, policy, conformation_problem_summaries.get(problem_id, {}))
        selected.extend(chosen)
    return selected


def _select_problem_candidates(candidates: list[dict], policy: str, problem_summary: dict | None = None) -> list[dict]:
    """Select one problem's candidates under a policy.

    Args:
        candidates: Candidates sorted by baseline score.
        policy: Submission policy name.
        problem_summary: Optional conformation summary for the problem.

    Returns:
        Ordered selected candidates.
    """

    problem_summary = problem_summary or {}
    if not candidates:
        return []
    valid = [item for item in candidates if item.get("valid")]
    if policy == "full_coverage":
        return (valid or candidates)[:10]
    if policy == "md_supported":
        stable = [item for item in candidates if item.get("md_stable") and item.get("valid")]
        if not stable:
            return _select_problem_candidates(candidates, "cluster_fel_balanced", problem_summary)
        return _select_cluster_representatives(
            stable,
            target_count=_dynamic_target_count(stable, policy, problem_summary),
            policy=policy,
        )
    if policy == "md_stable_clusters":
        stable = [item for item in candidates if item.get("md_stable") and item.get("valid")]
        if not stable:
            return _select_problem_candidates(candidates, "cluster_fel_balanced", problem_summary)
        return _select_cluster_representatives(
            stable,
            target_count=max(1, min(10, int(problem_summary.get("stable_state_count", 0) or len(stable) or 1))),
            policy=policy,
        )
    if policy == "cluster_fel_balanced":
        cluster_reps = _cluster_representatives(candidates)
        target = _dynamic_target_count(valid or candidates, policy, problem_summary)
        return _fill_with_safe_candidates(cluster_reps, candidates, target, policy)
    if policy == "precision_conservative":
        cluster_reps = _cluster_representatives(candidates)
        target = max(
            2 if len(valid) > 1 else 1,
            min(4, _dynamic_target_count(valid or candidates, policy, problem_summary)),
        )
        return _fill_with_safe_candidates(cluster_reps, candidates, target, policy)
    raise ValueError(f"unknown submission policy: {policy}")


def _cluster_representatives(candidates: list[dict]) -> list[dict]:
    """Choose one representative per state/cluster.

    Args:
        candidates: Candidate list.

    Returns:
        State representatives ordered by score.
    """

    grouped: dict[str, list[dict]] = {}
    for item in candidates:
        cluster_id = str(item.get("cluster_id") or item.get("state_id") or item.get("problem_id"))
        grouped.setdefault(cluster_id, []).append(item)
    representatives = []
    for cluster_id, members in grouped.items():
        selected = sorted(
            members,
            key=lambda item: (
                1 if item.get("state_representative") else 0,
                1 if item.get("md_stable") else 0,
                1 if not item.get("precision_risk") else 0,
                float(item.get("md_confidence", 0.0)),
                float(item.get("selection_score", 0.0)),
                -int(item.get("conformer_id", 0)),
            ),
            reverse=True,
        )[0]
        selected = dict(selected)
        selected["cluster_member_count"] = len(members)
        selected["cluster_id"] = cluster_id
        representatives.append(selected)
    return sorted(representatives, key=lambda item: _policy_sort_key(item), reverse=True)


def _select_cluster_representatives(candidates: list[dict], target_count: int, policy: str) -> list[dict]:
    """Choose representatives from clusters and cap to a target count."""

    representatives = _cluster_representatives(candidates)
    return representatives[: max(1, min(10, target_count))]


def _fill_with_safe_candidates(base: list[dict], candidates: list[dict], target_count: int, policy: str) -> list[dict]:
    """Fill a representative set with additional safe candidates when needed."""

    selected = []
    selected_ids: set[str] = set()
    for item in base:
        candidate_id = _candidate_id(item)
        if candidate_id in selected_ids:
            continue
        if not item.get("valid"):
            continue
        if policy == "precision_conservative" and item.get("precision_risk"):
            continue
        selected.append(item)
        selected_ids.add(candidate_id)
    pool = sorted(candidates, key=lambda item: _policy_sort_key(item), reverse=True)
    for item in pool:
        if len(selected) >= target_count:
            break
        candidate_id = _candidate_id(item)
        if candidate_id in selected_ids:
            continue
        if not item.get("valid"):
            continue
        if policy == "precision_conservative" and item.get("precision_risk") and len([cand for cand in pool if cand.get("valid")]) > target_count:
            continue
        selected.append(item)
        selected_ids.add(candidate_id)
    if len(selected) < target_count:
        for item in pool:
            if len(selected) >= target_count:
                break
            candidate_id = _candidate_id(item)
            if candidate_id in selected_ids:
                continue
            if not item.get("valid"):
                continue
            selected.append(item)
            selected_ids.add(candidate_id)
    return sorted(selected, key=lambda record: int(record.get("conformer_id", 0)))


def _dynamic_target_count(candidates: list[dict], policy: str, problem_summary: dict | None = None) -> int:
    """Choose a dynamic target count from available candidate evidence."""

    if not candidates:
        return 0
    problem_summary = problem_summary or {}
    cluster_count = len({str(item.get("cluster_id") or item.get("state_id") or item.get("problem_id")) for item in candidates})
    valid_count = len([item for item in candidates if item.get("valid")])
    stable_count = len([item for item in candidates if item.get("md_stable")])
    recommended_count = int(problem_summary.get("recommended_conformer_count", 0) or 0)
    state_count = int(problem_summary.get("state_count", 0) or 0)
    stable_state_count = int(problem_summary.get("stable_state_count", 0) or 0)
    if policy == "full_coverage":
        return min(10, valid_count or len(candidates))
    if policy in {"md_supported", "md_stable_clusters"}:
        return max(1, min(10, recommended_count or stable_state_count or state_count or stable_count or cluster_count or valid_count or 1))
    if policy == "cluster_fel_balanced":
        return max(2 if valid_count > 1 else 1, min(10, recommended_count or cluster_count or valid_count or 1))
    return max(1, min(4, recommended_count or cluster_count or valid_count or 1))


def _policy_sort_key(item: dict) -> tuple:
    """Rank a candidate for policy-level selection.

    Args:
        item: Candidate record.

    Returns:
        Sort key where larger values are better.
    """

    return (
        1 if item.get("valid") else 0,
        1 if item.get("state_representative") else 0,
        1 if item.get("md_stable") else 0,
        1 if not item.get("precision_risk") else 0,
        float(item.get("selection_score", 0.0)),
        float(item.get("md_confidence", 0.0)),
        1 if not item.get("low_support_state") else 0,
        -int(item.get("conformer_id", 0)),
    )


def _annotate_records(records: list[dict], run_dir: Path, evaluation: dict, md_evidence: dict, conformation: dict | None = None) -> list[dict]:
    """Annotate manifest records with validation, precision, and MD evidence.

    Args:
        records: Manifest records.
        run_dir: Run directory.
        evaluation: Metrics payload.
        md_evidence: Physical-label and MD-summary evidence keyed by candidate ID.
        conformation: Optional conformation evidence payload.

    Returns:
        Annotated records.
    """

    validations = {item.get("cif_path"): item for item in evaluation.get("validations", [])}
    conformation = conformation or {}
    conformation_by_candidate = conformation.get("by_candidate", {})
    conformation_state_by_id = {str(item.get("state_id")): item for item in conformation.get("states", [])}
    conformation_problem_summaries = {str(item.get("problem_id")): item for item in conformation.get("problem_summaries", [])}
    annotated = []
    for record in records:
        item = dict(record)
        candidate_id = _candidate_id(record)
        validation = validations.get(str(run_dir / record["cif_path"])) or validations.get(record["cif_path"], {})
        valid = bool(validation.get("valid", True))
        anchor_rmsd = _anchor_rmsd(record, records, run_dir)
        evidence = _candidate_md_evidence(record, md_evidence)
        label = evidence.get("physical_label", {})
        analysis_job = evidence.get("analysis_job", {})
        run_job = evidence.get("run_job", {})
        conformation_item = conformation_by_candidate.get(candidate_id, {})
        state_id = str(conformation_item.get("state_id") or "")
        state_summary = conformation_state_by_id.get(state_id, {})
        problem_summary = conformation_problem_summaries.get(str(record.get("problem_id")), {})
        label_values = label.get("labels", {})
        quality = label.get("quality", {})
        conformation_md = conformation_item.get("md", {}) if conformation_item else {}
        md_label_count = int(conformation_md.get("label_count", 0) or 0)
        md_evidence_available = bool(label or analysis_job or run_job or md_label_count > 0)
        md_job_succeeded = not run_job or str(run_job.get("status", "succeeded")) == "succeeded"
        aggregate_stable_fraction = float(conformation_md.get("stable_fraction", 0.0) or 0.0)
        md_stable = md_job_succeeded and bool(
            label_values.get("stable_after_relaxation", analysis_job.get("stable_after_relaxation", False))
            or aggregate_stable_fraction >= 0.5
        )
        md_confidence = max(
            float(quality.get("confidence", 0.0) or 0.0),
            float(analysis_job.get("confidence", 0.0) or 0.0),
            float(conformation_md.get("mean_confidence", 0.0) or 0.0),
        )
        state_representative = bool(conformation_item.get("selection_role") == "state_representative")
        low_support_state = bool(conformation_item.get("low_support_state", False))
        precision_risk = bool(conformation_item.get("precision_risk_state", False)) or (anchor_rmsd is not None and anchor_rmsd > 18.0)
        evidence_sources = _candidate_evidence_sources(label, analysis_job, run_job, conformation_item, state_summary, problem_summary)
        unresolved_risks = _candidate_unresolved_risks(
            valid,
            precision_risk,
            md_stable,
            md_evidence_available,
            low_support_state,
            state_representative,
            md_confidence,
            anchor_rmsd,
            label,
            conformation_item,
            state_summary,
            problem_summary,
        )
        cluster_balance_rationale = _cluster_balance_rationale(
            state_representative,
            low_support_state,
            state_summary,
            problem_summary,
            md_stable,
            md_evidence_available,
            precision_risk,
            state_id,
        )
        score = _selection_score(
            valid,
            anchor_rmsd,
            md_stable,
            md_confidence,
            precision_risk,
            md_evidence_available,
            state_representative,
            low_support_state,
        )
        item.update(
            {
                "candidate_id": candidate_id,
                "valid": valid,
                "anchor_ca_rmsd": anchor_rmsd,
                "precision_risk": precision_risk,
                "md_stable": md_stable,
                "md_evidence_available": md_evidence_available,
                "md_confidence": round(md_confidence, 4),
                "md_replicate_count": int(conformation_md.get("replicate_count", md_label_count) or 0),
                "md_stable_replicate_count": int(conformation_md.get("stable_replicate_count", 0) or 0),
                "md_stable_fraction": round(aggregate_stable_fraction, 4),
                "md_evidence_sources": evidence.get("sources", []),
                "evidence_sources": evidence_sources,
                "unresolved_risks": unresolved_risks,
                "cluster_balance_rationale": cluster_balance_rationale,
                "selection_score": round(score, 4),
                "selection_reason": _selection_reason(
                    valid,
                    anchor_rmsd,
                    md_stable,
                    md_confidence,
                    precision_risk,
                    md_evidence_available,
                    state_representative,
                    low_support_state,
                ),
                "cluster_id": str(conformation_item.get("cluster_id") or conformation_item.get("state_id") or record.get("problem_id")),
                "state_id": state_id or None,
                "state_representative": state_representative,
                "state_occupancy": round(float(conformation_item.get("state_occupancy", 0.0) or 0.0), 4) if conformation_item else None,
                "delta_g_proxy": round(float(conformation_item.get("delta_g_proxy", 0.0) or 0.0), 4) if conformation_item else None,
                "cluster_member_count": int(state_summary.get("member_count", 0) or 0) if state_summary else 0,
                "problem_recommended_conformer_count": int(problem_summary.get("recommended_conformer_count", 0) or 0) if problem_summary else 0,
                "problem_state_count": int(problem_summary.get("state_count", 0) or 0) if problem_summary else 0,
                "problem_stable_state_count": int(problem_summary.get("stable_state_count", 0) or 0) if problem_summary else 0,
                "low_support_state": low_support_state,
            }
        )
        annotated.append(item)
    return annotated


def _candidate_evidence_sources(
    label: dict,
    analysis_job: dict,
    run_job: dict,
    conformation_item: dict,
    state_summary: dict,
    problem_summary: dict,
) -> list[str]:
    """Summarize the conceptual evidence sources attached to one candidate.

    Args:
        label: Physical-label payload.
        analysis_job: Trajectory-analysis job summary.
        run_job: MD run summary.
        conformation_item: Conformation evidence record.
        state_summary: State-level evidence summary.
        problem_summary: Problem-level evidence summary.

    Returns:
        Ordered unique evidence-source labels.
    """

    sources = []
    label_source = str(label.get("trajectory_label_source") or "").strip()
    if label_source:
        sources.append(label_source)
    if label.get("trajectory_true_label_count", 0) > 0:
        sources.append("true_trajectory_md_labels")
    if label.get("trajectory_state_label_count", 0) > 0:
        sources.append("trajectory_state_labels")
    if analysis_job:
        sources.append("trajectory_analysis_job")
    if run_job:
        sources.append("md_run_summary")
    if conformation_item.get("md", {}).get("label_count", 0):
        sources.append("md_stability_labels")
    if conformation_item.get("md", {}).get("trajectory_derived_labels"):
        sources.append("trajectory_derived_fel_msm")
    if bool(conformation_item.get("near_fel_minimum")):
        sources.append("near_fel_minimum_proxy")
    if state_summary.get("state_projection") is not None:
        sources.append("state_projection_proxy")
    if state_summary.get("occupancy") is not None:
        sources.append("state_occupancy_proxy")
    if problem_summary.get("state_count"):
        sources.append(f"problem_state_count={int(problem_summary.get('state_count', 0) or 0)}")
    return _unique_preserve_order(sources)


def _candidate_unresolved_risks(
    valid: bool,
    precision_risk: bool,
    md_stable: bool,
    md_evidence_available: bool,
    low_support_state: bool,
    state_representative: bool,
    md_confidence: float,
    anchor_rmsd: float | None,
    label: dict,
    conformation_item: dict,
    state_summary: dict,
    problem_summary: dict,
) -> list[str]:
    """Collect unresolved candidate risks for package audit trails.

    Args:
        valid: Structure validation result.
        precision_risk: Whether the state is precision risky.
        md_stable: Whether MD evidence suggests stability.
        md_evidence_available: Whether any MD evidence exists.
        low_support_state: Whether the state is low-support.
        state_representative: Whether the candidate is the state representative.
        md_confidence: Aggregate MD confidence.
        anchor_rmsd: CA-RMSD to the problem anchor.
        label: Physical-label payload.
        conformation_item: Conformation evidence record.
        state_summary: State-level evidence summary.
        problem_summary: Problem-level evidence summary.

    Returns:
        Ordered unique risk labels.
    """

    risks = []
    if not valid:
        risks.append("invalid structure geometry")
    if precision_risk:
        risks.append("precision-risk state")
    if not md_evidence_available:
        risks.append("no MD evidence attached")
    elif not md_stable:
        risks.append("MD evidence does not confirm stability")
    if low_support_state:
        risks.append("low-support state")
    if not state_representative:
        risks.append("not the state representative")
    if anchor_rmsd is None:
        risks.append("anchor CA-RMSD unavailable")
    elif anchor_rmsd > 18.0:
        risks.append("large anchor CA-RMSD")
    if md_confidence < 0.45:
        risks.append("low MD confidence")
    if not label.get("trajectory_label_source"):
        risks.append("trajectory label source missing")
    if not conformation_item.get("md", {}).get("trajectory_derived_labels"):
        risks.append("trajectory-derived FEL/MSM labels absent")
    if int(state_summary.get("member_count", 0) or 0) == 1 and int(problem_summary.get("state_count", 0) or 0) > 1:
        risks.append("single-member state in a multi-state problem")
    return _unique_preserve_order(risks)


def _cluster_balance_rationale(
    state_representative: bool,
    low_support_state: bool,
    state_summary: dict,
    problem_summary: dict,
    md_stable: bool,
    md_evidence_available: bool,
    precision_risk: bool,
    state_id: str,
) -> str:
    """Explain how a candidate contributes to cluster balance.

    Args:
        state_representative: Whether the candidate is the state representative.
        low_support_state: Whether the state is low-support.
        state_summary: State-level evidence summary.
        problem_summary: Problem-level evidence summary.
        md_stable: Whether MD evidence supports the state.
        md_evidence_available: Whether any MD evidence is available.
        precision_risk: Whether the state is precision risky.
        state_id: State identifier.

    Returns:
        Human-readable cluster-balance rationale.
    """

    member_count = int(state_summary.get("member_count", 0) or 0)
    state_count = int(problem_summary.get("state_count", 0) or 0)
    stable_state_count = int(problem_summary.get("stable_state_count", 0) or 0)
    recommended = int(problem_summary.get("recommended_conformer_count", 0) or 0)
    occupancy = float(state_summary.get("occupancy", 0.0) or 0.0)
    if precision_risk:
        return f"kept as a fallback because cluster balance still needs this state despite precision risk in {state_id}"
    if state_representative and member_count > 1:
        return f"state representative for a {member_count}-member cluster; preserves balance across {state_count} states"
    if low_support_state:
        return "retains a low-support state so the package does not collapse onto the densest basin"
    if md_stable and md_evidence_available:
        return f"MD-supported member of a balanced ensemble; keeps {stable_state_count}/{state_count} states represented"
    if occupancy >= 0.25:
        return f"occupancy {occupancy:.2f} keeps this state visible within a {state_count}-state problem"
    if recommended > 0:
        return f"fills the recommended ensemble budget of {recommended} while avoiding single-cluster collapse"
    return f"cluster balance fallback for {state_id}"


def _unique_preserve_order(values: list[str]) -> list[str]:
    """Deduplicate a list while keeping first-seen order.

    Args:
        values: Candidate strings.

    Returns:
        Deduplicated list with stable order.
    """

    seen = set()
    ordered = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _anchor_rmsd(record: dict, records: list[dict], run_dir: Path) -> float | None:
    """Compute CA RMSD to conformer 1 for the same problem.

    Args:
        record: Record to compare.
        records: All records.
        run_dir: Run directory.

    Returns:
        RMSD value or None when unavailable.
    """

    if int(record.get("conformer_id", 0)) == 1:
        return 0.0
    anchor = next((item for item in records if str(item.get("problem_id")) == str(record.get("problem_id")) and int(item.get("conformer_id", 0)) == 1), None)
    if not anchor:
        return None
    try:
        from project_tool.structure.mmcif import parse_mmcif_atoms

        left = [(atom.x, atom.y, atom.z) for atom in parse_mmcif_atoms(run_dir / anchor["cif_path"]) if atom.atom_name == "CA"]
        right = [(atom.x, atom.y, atom.z) for atom in parse_mmcif_atoms(run_dir / record["cif_path"]) if atom.atom_name == "CA"]
        if not left or len(left) != len(right):
            return None
        return round(_aligned_ca_rmsd(left, right), 4)
    except Exception:
        return None


def _selection_score(
    valid: bool,
    anchor_rmsd: float | None,
    md_stable: bool,
    md_confidence: float,
    precision_risk: bool,
    md_evidence_available: bool,
    state_representative: bool,
    low_support_state: bool,
) -> float:
    """Score a candidate for package-policy selection.

    Args:
        valid: Structure validation status.
        anchor_rmsd: CA RMSD to anchor conformer.
        md_stable: Whether MD label indicates stability.
        md_confidence: MD label confidence.
        precision_risk: Whether the candidate is a global outlier.
        md_evidence_available: Whether any MD or physical-label evidence exists.

    Returns:
        Selection score.
    """

    score = 1.0 if valid else -10.0
    if anchor_rmsd is None:
        score -= 0.2
    elif anchor_rmsd == 0:
        score += 0.4
    elif anchor_rmsd <= 8.0:
        score += 0.35
    elif anchor_rmsd <= 18.0:
        score += 0.05
    else:
        score -= 0.7
    if md_stable:
        score += 0.55 + md_confidence
    elif md_evidence_available:
        score += 0.05 + 0.2 * md_confidence
    elif md_confidence > 0:
        score += 0.2 * md_confidence
    if state_representative:
        score += 0.25
    if low_support_state:
        score -= 0.15
    if precision_risk:
        score -= 0.8
    return score


def _selection_reason(
    valid: bool,
    anchor_rmsd: float | None,
    md_stable: bool,
    md_confidence: float,
    precision_risk: bool,
    md_evidence_available: bool,
    state_representative: bool,
    low_support_state: bool,
) -> str:
    """Explain candidate selection risk.

    Args:
        valid: Structure validation status.
        anchor_rmsd: CA RMSD to anchor conformer.
        md_stable: MD stability label.
        md_confidence: MD confidence.
        precision_risk: Precision risk flag.
        md_evidence_available: Whether any MD evidence exists for this candidate.

    Returns:
        Human-readable reason.
    """

    parts = []
    if not valid:
        parts.append("invalid structure")
    if precision_risk:
        parts.append("global CA-RMSD outlier; precision risk")
    elif anchor_rmsd == 0:
        parts.append("near-anchor representative")
    elif anchor_rmsd is not None:
        parts.append("fold-preserving diversity candidate")
    if md_stable:
        parts.append(f"MD-stable with confidence {md_confidence:.2f}")
    elif md_evidence_available:
        parts.append(f"MD evidence available with confidence {md_confidence:.2f}")
    elif md_confidence > 0:
        parts.append(f"MD evidence available with confidence {md_confidence:.2f}")
    if state_representative:
        parts.append("state representative")
    if low_support_state:
        parts.append("low-support state retained as uncertainty signal")
    return "; ".join(parts or ["no special evidence"])


def _package_manifest(policy: str, output_path: Path, selected: list[dict], records: list[dict], manifest_path: Path, evaluation: dict) -> dict:
    """Build package manifest payload.

    Args:
        policy: Package policy.
        output_path: ZIP path.
        selected: Selected records.
        records: All annotated records.
        manifest_path: Source manifest path.
        evaluation: Evaluation metrics.

    Returns:
        Serializable manifest.
    """

    with ZipFile(output_path) as archive:
        names = archive.namelist()
    conformers = [name for name in names if name.endswith(".cif")]
    return {
        "schema_version": "submission-package-manifest-v2",
        "policy": policy,
        "output_zip": str(output_path),
        "source_manifest": str(manifest_path),
        "member_count": len(names),
        "members": names,
        "conformer_count": len(conformers),
        "problem_counts": _problem_counts(selected),
        "source_candidate_count": len(records),
        "selected_records": selected,
        "md_evidence_summary": _md_evidence_summary(selected, records),
        "has_agent_log": "agent.log" in names,
        "flat_layout": all("/" not in name for name in names),
        "unexpected_members": [name for name in names if name != "agent.log" and not name.endswith(".cif")],
        "source_proxy_score": evaluation.get("proxy_score"),
    }


def _policy_payload(policy: str) -> dict:
    """Return policy contract payload.

    Args:
        policy: Policy name.

    Returns:
        Policy description.
    """

    descriptions = {
        "full_coverage": "Keep up to 10 valid candidates per problem to maximize coverage.",
        "cluster_fel_balanced": "Keep cluster/state representatives first, then fill with safe valid candidates so the final ensemble follows conformation evidence rather than a single anchor.",
        "precision_conservative": "Prefer valid non-outlier candidates while retaining a small multi-conformer ensemble per problem.",
        "md_supported": "Prefer valid candidates supported by MD/FEL/MSM evidence while retaining a small multi-conformer ensemble per problem.",
        "md_stable_clusters": "Prefer the MD-stable state representatives and only fall back when a problem lacks stable cluster coverage.",
    }
    return {"schema_version": "submission-selection-policy-v1", "policy": policy, "description": descriptions[policy]}


def _policy_metrics(policy: str, selected: list[dict], records: list[dict], evaluation: dict) -> dict:
    """Build policy-local final metrics.

    Args:
        policy: Policy name.
        selected: Selected records.
        records: All annotated records.
        evaluation: Source evaluation metrics.

    Returns:
        Serializable metrics.
    """

    outliers = [item for item in selected if item.get("precision_risk")]
    md_supported = [item for item in selected if item.get("md_stable")]
    md_evidence = [item for item in selected if item.get("md_evidence_available")]
    return {
        "schema_version": "submission-policy-metrics-v1",
        "policy": policy,
        "selected_count": len(selected),
        "source_candidate_count": len(records),
        "problem_counts": _problem_counts(selected),
        "md_stable_problem_counts": _problem_counts(md_supported),
        "md_evidence_problem_counts": _problem_counts(md_evidence),
        "precision_risk_count": len(outliers),
        "md_stable_count": len(md_supported),
        "md_evidence_count": len(md_evidence),
        "source_proxy_score": evaluation.get("proxy_score"),
        "valid_selected_count": sum(1 for item in selected if item.get("valid")),
    }


def _render_policy_report(policy: str, selected: list[dict], records: list[dict]) -> str:
    """Render selection report for one package policy.

    Args:
        policy: Policy name.
        selected: Selected records.
        records: All annotated records.

    Returns:
        Markdown report.
    """

    selected_ids = {_candidate_id(item) for item in selected}
    lines = [
        f"# Submission Selection Report: {policy}",
        "",
        _policy_payload(policy)["description"],
        "",
    ]
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(str(record["problem_id"]), []).append(record)
    for problem_id in sorted(grouped, key=_sort_key):
        lines.extend([f"## Problem `{problem_id}`", ""])
        for record in sorted(grouped[problem_id], key=lambda item: int(item.get("conformer_id", 0))):
            status = "selected" if _candidate_id(record) in selected_ids else "rejected"
            evidence_sources = ", ".join(record.get("evidence_sources", [])) or "none"
            risks = ", ".join(record.get("unresolved_risks", [])) or "none"
            lines.append(
                f"- `conf{record.get('conformer_id')}`: {status}; score={record.get('selection_score')}; anchor_ca_rmsd={record.get('anchor_ca_rmsd')}; valid={record.get('valid')}; evidence={evidence_sources}; risks={risks}; balance={record.get('cluster_balance_rationale')}; reason={record.get('selection_reason')}"
            )
        lines.append("")
    return "\n".join(lines)


def _choose_default_policy(policy_results: list[dict]) -> tuple[str, str, list[dict]]:
    """Choose compatibility output policy.

    Args:
        policy_results: Package result summaries.

    Returns:
        Selected policy name, rationale, and ranked policy summaries.
    """

    if not policy_results:
        return "precision_conservative", "No policy variants were generated; fallback to precision_conservative.", []
    ranked = [_policy_ranking_summary(item) for item in policy_results]
    ranked.sort(key=lambda item: item["decision_score"], reverse=True)
    selected = ranked[0]
    return selected["policy"], selected["decision_reason"], ranked


def _policy_ranking_summary(item: dict) -> dict:
    """Build a compact ranking summary for one submission policy.

    Args:
        item: Policy result summary.

    Returns:
        Compact ranking payload.
    """

    policy = str(item.get("policy"))
    problem_count = max(1, len(item.get("problem_counts", {}) or {}))
    selected_count = max(1, int(item.get("selected_count", 0) or 0))
    precision_risk_count = int(item.get("precision_risk_count", 0) or 0)
    md_stable_count = int(item.get("md_stable_count", 0) or 0)
    stable_cluster_count = int(item.get("stable_cluster_count", 0) or 0)
    md_evidence_count = int(item.get("md_evidence_count", 0) or 0)
    stable_problem_count = len(item.get("md_stable_problem_counts", {}) or {})
    evidence_problem_count = len(item.get("md_evidence_problem_counts", {}) or {})
    cluster_count = int(item.get("cluster_count", 0) or 0)
    precision_risk_ratio = precision_risk_count / selected_count if selected_count else 0.0
    balance_ratio = cluster_count / selected_count if selected_count else 0.0
    evidence_ratio = md_evidence_count / selected_count if selected_count else 0.0
    stable_ratio = md_stable_count / selected_count if selected_count else 0.0
    stable_cluster_ratio = stable_cluster_count / selected_count if selected_count else 0.0
    coverage_ratio = len(item.get("problem_counts", {}) or {}) / problem_count
    policy_bias = {
        "md_supported": 3.0,
        "md_stable_clusters": 2.5,
        "cluster_fel_balanced": 1.0,
        "precision_conservative": 0.25,
        "full_coverage": -1.0,
    }.get(policy, 0.0)
    decision_score = (
        8.0 * evidence_ratio
        + 8.0 * stable_ratio
        + 2.5 * balance_ratio
        + 3.0 * stable_cluster_ratio
        + 2.0 * coverage_ratio
        - 8.0 * precision_risk_ratio
        + policy_bias
    )
    reasons = []
    if md_evidence_count > 0:
        reasons.append(f"{md_evidence_count} MD/FEL-supported candidates")
    if md_stable_count > 0:
        reasons.append(f"{md_stable_count} MD-stable candidates")
    if stable_cluster_count > 0:
        reasons.append(f"{stable_cluster_count} stable clusters")
    if evidence_problem_count > 0:
        reasons.append(f"evidence across {evidence_problem_count} problems")
    reasons.append(f"cluster balance ratio {balance_ratio:.2f}")
    if precision_risk_count > 0:
        reasons.append(f"{precision_risk_count} precision-risk candidates")
    if not reasons:
        reasons.append("fallback policy with minimal evidence")
    return {
        "policy": policy,
        "decision_score": round(decision_score, 4),
        "decision_reason": "; ".join(reasons),
        "selected_count": selected_count,
        "problem_count": problem_count,
        "precision_risk_count": precision_risk_count,
        "md_stable_count": md_stable_count,
        "stable_cluster_count": stable_cluster_count,
        "md_evidence_count": md_evidence_count,
        "stable_problem_count": stable_problem_count,
        "evidence_problem_count": evidence_problem_count,
        "cluster_count": cluster_count,
        "precision_risk_ratio": round(precision_risk_ratio, 4),
        "balance_ratio": round(balance_ratio, 4),
        "evidence_ratio": round(evidence_ratio, 4),
        "stable_ratio": round(stable_ratio, 4),
        "stable_cluster_ratio": round(stable_cluster_ratio, 4),
        "coverage_ratio": round(coverage_ratio, 4),
    }


def _select_manifest(run_dir: Path) -> Path:
    """Select the richest candidate manifest for package variants.

    Args:
        run_dir: Run directory.

    Returns:
        Best-iteration or latest candidate manifest path, falling back to final/current manifests.
    """

    settings = _read_json(run_dir / "config/run_settings.json", {})
    best = settings.get("best_iteration") or {}
    best_iteration = best.get("iteration")
    if best_iteration is not None:
        best_manifest = run_dir / f"artifacts/experiments/iter_{int(best_iteration):03d}/structure_manifest.json"
        if best_manifest.exists():
            return best_manifest
    experiment_manifests = sorted((run_dir / "artifacts" / "experiments").glob("iter_*/structure_manifest.json"))
    if experiment_manifests:
        return experiment_manifests[-1]
    final_manifest = run_dir / "artifacts/structures/final/structure_manifest.json"
    if final_manifest.exists():
        return final_manifest
    return run_dir / "artifacts/structures/structure_manifest.json"


def _load_manifest_conformation_evidence(run_dir: Path, manifest_path: Path) -> dict:
    """Load conformation evidence matching the selected structure manifest.

    Args:
        run_dir: Run directory.
        manifest_path: Structure manifest selected for packaging.

    Returns:
        Conformation evidence for the manifest iteration, falling back to the
        latest evidence only when the manifest is not iteration-scoped.
    """

    iteration = _manifest_iteration(manifest_path)
    if iteration is not None:
        evidence = load_conformation_evidence(run_dir, iteration)
        if evidence:
            return evidence
    return load_latest_conformation_evidence(run_dir)


def _manifest_iteration(manifest_path: Path) -> int | None:
    """Extract the iteration number from an experiment manifest path.

    Args:
        manifest_path: Structure manifest path.

    Returns:
        Iteration number, or None for final/current compatibility manifests.
    """

    for part in manifest_path.parts:
        if part.startswith("iter_") and part.removeprefix("iter_").isdigit():
            return int(part.removeprefix("iter_"))
    return None


def _select_metrics(run_dir: Path) -> Path:
    """Select final metrics when available.

    Args:
        run_dir: Run directory.

    Returns:
        Metrics path.
    """

    final_metrics = run_dir / "artifacts/evaluation/final_metrics.json"
    if final_metrics.exists():
        return final_metrics
    return run_dir / "artifacts/evaluation/metrics.json"


def _load_md_evidence(run_dir: Path) -> dict:
    """Load candidate-level and iteration-level MD evidence.

    Args:
        run_dir: Run directory.

    Returns:
        Evidence payload keyed by candidate ID and iteration number.
    """

    labels: dict[str, dict] = {}
    analysis_jobs: dict[str, dict] = {}
    run_jobs: dict[str, dict] = {}
    physical_label_summaries: dict[int, dict] = {}
    md_analysis_summaries: dict[int, dict] = {}
    md_run_summaries: dict[int, dict] = {}
    for path in sorted((run_dir / "artifacts" / "physical_labels").glob("iter_*/physical_labels.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            labels[str(payload.get("candidate_id"))] = payload
    for path in sorted((run_dir / "artifacts" / "physical_labels").glob("iter_*/physical_label_summary.json")):
        payload = _read_json(path, {})
        iteration = int(payload.get("iteration", path.parent.name.removeprefix("iter_")) or 0)
        physical_label_summaries[iteration] = payload
    for path in sorted((run_dir / "artifacts" / "md").glob("iter_*/md_analysis_summary.json")):
        payload = _read_json(path, {})
        iteration = int(payload.get("iteration", path.parent.name.removeprefix("iter_")) or 0)
        md_analysis_summaries[iteration] = payload
        for job in payload.get("jobs", []):
            candidate_id = str(job.get("candidate_id", ""))
            if candidate_id:
                analysis_jobs[candidate_id] = job
    for path in sorted((run_dir / "artifacts" / "md").glob("iter_*/md_run_summary.json")):
        payload = _read_json(path, {})
        iteration = int(payload.get("iteration", path.parent.name.removeprefix("iter_")) or 0)
        md_run_summaries[iteration] = payload
        for job in payload.get("jobs", []):
            candidate_id = str(job.get("candidate_id", ""))
            if candidate_id:
                run_jobs[candidate_id] = job
    return {
        "physical_labels": labels,
        "analysis_jobs": analysis_jobs,
        "run_jobs": run_jobs,
        "physical_label_summaries": physical_label_summaries,
        "md_analysis_summaries": md_analysis_summaries,
        "md_run_summaries": md_run_summaries,
    }


def _candidate_md_evidence(record: dict, md_evidence: dict) -> dict:
    """Return all MD evidence available for one candidate.

    Args:
        record: Manifest record.
        md_evidence: Evidence payload from `_load_md_evidence`.

    Returns:
        Candidate evidence with source labels for audit reports.
    """

    candidate_id = _candidate_id(record)
    iteration = int(record.get("iteration", 0) or 0)
    label = md_evidence.get("physical_labels", {}).get(candidate_id, {})
    analysis_job = md_evidence.get("analysis_jobs", {}).get(candidate_id, {})
    run_job = md_evidence.get("run_jobs", {}).get(candidate_id, {})
    label_summary = md_evidence.get("physical_label_summaries", {}).get(iteration, {})
    analysis_summary = md_evidence.get("md_analysis_summaries", {}).get(iteration, {})
    run_summary = md_evidence.get("md_run_summaries", {}).get(iteration, {})
    sources = []
    if label:
        sources.append("physical_labels.jsonl")
    if analysis_job:
        sources.append("md_analysis_summary.json")
    if run_job:
        sources.append("md_run_summary.json")
    if candidate_id in set(label_summary.get("candidate_ids", [])):
        sources.append("physical_label_summary.json")
    return {
        "physical_label": label,
        "analysis_job": analysis_job,
        "run_job": run_job,
        "label_summary": label_summary,
        "analysis_summary": analysis_summary,
        "run_summary": run_summary,
        "sources": sources,
    }


def _md_evidence_summary(selected: list[dict], records: list[dict]) -> dict:
    """Summarize MD evidence coverage for selected and source records.

    Args:
        selected: Selected annotated records.
        records: All annotated source records.

    Returns:
        Serializable evidence coverage summary.
    """

    selected_with_evidence = [item for item in selected if item.get("md_evidence_available")]
    selected_stable = [item for item in selected if item.get("md_stable")]
    records_with_evidence = [item for item in records if item.get("md_evidence_available")]
    return {
        "selected_md_evidence_count": len(selected_with_evidence),
        "selected_md_stable_count": len(selected_stable),
        "selected_md_evidence_problem_counts": _problem_counts(selected_with_evidence),
        "selected_md_stable_problem_counts": _problem_counts(selected_stable),
        "source_md_evidence_count": len(records_with_evidence),
        "source_md_evidence_problem_counts": _problem_counts(records_with_evidence),
    }


def _aligned_ca_rmsd(left: list[tuple[float, float, float]], right: list[tuple[float, float, float]]) -> float:
    """Compute CA RMSD after rigid-body superposition when NumPy is available.

    Args:
        left: First coordinate list.
        right: Second coordinate list.

    Returns:
        Aligned RMSD, falling back to centered RMSD without rotation.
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


def _candidate_id(record: dict) -> str:
    """Build candidate ID for a manifest record.

    Args:
        record: Manifest record.

    Returns:
        Candidate ID string.
    """

    iteration = record.get("iteration")
    if iteration is not None:
        return f"{record.get('problem_id')}_iter{int(iteration):03d}_conf{int(record.get('conformer_id')):02d}"
    return f"{record.get('problem_id')}_conf{record.get('conformer_id')}"


def _problem_counts(records: list[dict]) -> dict[str, int]:
    """Count selected records by problem.

    Args:
        records: Selected records.

    Returns:
        Problem-count map.
    """

    counts: dict[str, int] = {}
    for record in records:
        key = str(record["problem_id"])
        counts[key] = counts.get(key, 0) + 1
    return counts


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON with fallback.

    Args:
        path: JSON path.
        default: Fallback.

    Returns:
        Parsed JSON or default.
    """

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _sort_key(value: str) -> tuple[int, str]:
    """Sort numeric problem IDs before lexical fallback.

    Args:
        value: Problem ID.

    Returns:
        Sort key.
    """

    return (0, f"{int(value):012d}") if str(value).isdigit() else (1, str(value))


# End of file: packages policy-specific submission ZIPs and compatibility output.zip.
