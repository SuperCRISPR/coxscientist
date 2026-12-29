from __future__ import annotations

import json
from pathlib import Path

from project_tool.evaluation.trajectory_label_merge import load_preferred_physical_labels, trajectory_summary_from_label
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.progress import ProgressReporter
from project_tool.runtime.core.run_context import RunContext
from project_tool.workflow.base import StageResult, WorkflowStage


class HistoricalMDTrajectoryReviewStage(WorkflowStage):
    """Review historical MD artifacts for reuse as training labels.

    Args:
        None. The stage reads the active run context and prior iteration artifacts.

    Returns:
        StageResult with inventory, usable, rejected, and training-label artifacts.
    """

    name = "HistoricalMDTrajectoryReviewAgent"
    stage_name = "HistoricalMDTrajectoryReviewStage"
    next_agent = "DatasetBuilderAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Inventory prior MD jobs and convert useful evidence to labels.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact hints.

        Returns:
            StageResult describing historical MD reuse quality.
        """

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        reporter = ProgressReporter(ctx, self.name, iteration)
        review_index = _next_review_index(ctx.run_dir)
        review_dir = f"artifacts/historical_md_review/review_{review_index:03d}"
        reporter.emit("historical_md_inventory", "scanning prior iteration MD artifacts", elapsed_seconds=0.0)
        records = _collect_records(ctx.run_dir, iteration, reporter)
        usable = [record for record in records if record["value_class"] in {"high_value", "medium_value", "low_value"}]
        rejected = [record for record in records if record["value_class"] == "discarded"]
        labels = [_training_label(record) for record in usable]

        inventory = {
            "schema_version": "historical-md-inventory-v1",
            "run_id": ctx.run_id,
            "review_iteration": iteration,
            "review_index": review_index,
            "record_count": len(records),
            "usable_count": len(usable),
            "rejected_count": len(rejected),
            "value_class_counts": _value_class_counts(records),
            "manifold_region_counts": _count_by(records, "conformation_region"),
            "records": records,
        }
        usable_manifest = {
            "schema_version": "usable-historical-md-v1",
            "run_id": ctx.run_id,
            "review_iteration": iteration,
            "source_iterations": sorted({record["source_iteration"] for record in usable}),
            "usable_count": len(usable),
            "records": usable,
        }
        rejected_manifest = {
            "schema_version": "rejected-historical-md-v1",
            "run_id": ctx.run_id,
            "review_iteration": iteration,
            "rejected_count": len(rejected),
            "records": rejected,
        }
        created = []
        created.append(
            write_artifact(
                ctx,
                "historical_md.inventory",
                f"{review_dir}/historical_md_inventory.json",
                json.dumps(inventory, ensure_ascii=False, indent=2),
                self.name,
            ).path
        )
        created.append(
            write_artifact(
                ctx,
                "historical_md.usable_manifest",
                f"{review_dir}/usable_trajectory_manifest.json",
                json.dumps(usable_manifest, ensure_ascii=False, indent=2),
                self.name,
            ).path
        )
        created.append(
            write_artifact(
                ctx,
                "historical_md.rejected_manifest",
                f"{review_dir}/rejected_trajectory_manifest.json",
                json.dumps(rejected_manifest, ensure_ascii=False, indent=2),
                self.name,
            ).path
        )
        created.append(
            write_artifact(
                ctx,
                "historical_md.value_report",
                f"{review_dir}/trajectory_value_report.md",
                _render_report(inventory, usable_manifest, rejected_manifest),
                self.name,
            ).path
        )
        labels_text = "".join(json.dumps(label, ensure_ascii=False) + "\n" for label in labels)
        created.append(
            write_artifact(
                ctx,
                "training.historical_md_labels",
                f"artifacts/training/iter_{iteration:03d}/historical_md_training_labels.jsonl",
                labels_text,
                self.name,
            ).path
        )
        ctx.update_run_settings(
            historical_md_review_manifest=f"{review_dir}/usable_trajectory_manifest.json",
            historical_md_review_index=review_index,
            historical_md_usable_count=len(usable),
            historical_md_rejected_count=len(rejected),
        )
        reporter.emit(
            "historical_md_complete",
            f"reviewed {len(records)} MD records; usable={len(usable)} rejected={len(rejected)}",
            eta_status="not_applicable",
            details={"usable_count": len(usable), "rejected_count": len(rejected)},
        )
        status = "succeeded" if usable else "needs_attention"
        return StageResult(
            status=status,
            summary=f"Reviewed historical MD trajectories; usable={len(usable)} rejected={len(rejected)}.",
            created_artifacts=created,
            messages=["Historical MD review artifacts are ready for DatasetBuilderAgent."],
            next_actions=["Run DatasetBuilderAgent and BoltzFineTuneAgent without new generation or MD."],
            metadata={
                "iteration": iteration,
                "record_count": len(records),
                "usable_count": len(usable),
                "rejected_count": len(rejected),
                "review_manifest": f"{review_dir}/usable_trajectory_manifest.json",
            },
        )


def _collect_records(run_dir: Path, current_iteration: int, reporter: ProgressReporter) -> list[dict]:
    """Collect historical MD review records.

    Args:
        run_dir: Active run directory.
        current_iteration: Current review-mode iteration to exclude.
        reporter: Progress reporter.

    Returns:
        List of trajectory review records.
    """

    records: list[dict] = []
    md_root = run_dir / "artifacts" / "md"
    for iter_dir in sorted(md_root.glob("iter_*")):
        source_iteration = _parse_iteration(iter_dir)
        if source_iteration is None or source_iteration >= current_iteration:
            continue
        run_summary = _read_json(iter_dir / "md_run_summary.json", {})
        protocol_bundle = _read_json(iter_dir / "md_protocol_bundle.json", {})
        conformation = _read_json(run_dir / "artifacts" / "conformation" / f"iter_{source_iteration:03d}" / "conformation_evidence.json", {})
        labels = load_preferred_physical_labels(run_dir, source_iteration)
        labels_by_job = {str(item.get("md_job_id") or item.get("candidate_id")): item for item in labels}
        labels_by_candidate = {str(item.get("candidate_id")): item for item in labels}
        protocol_by_job = {
            str(item.get("md_job_id") or item.get("candidate_id")): item for item in protocol_bundle.get("jobs", [])
        }
        conformation_by_candidate = {str(item.get("candidate_id")): item for item in conformation.get("by_candidate", {}).values()}
        jobs = run_summary.get("jobs", [])
        reporter.emit(
            "historical_md_scan_iteration",
            f"reviewing iter_{source_iteration:03d} jobs={len(jobs)}",
            eta_status="unknown",
            details={"source_iteration": source_iteration, "job_count": len(jobs)},
        )
        for job in jobs:
            records.append(
                _review_job(
                    run_dir,
                    source_iteration,
                    job,
                    protocol_by_job,
                    labels_by_job,
                    labels_by_candidate,
                    conformation_by_candidate,
                )
            )
        for rejected in protocol_bundle.get("rejected_jobs", []):
            records.append(
                _review_rejected_job(run_dir, source_iteration, rejected, labels_by_candidate, conformation_by_candidate)
            )
    return _annotate_review_context(records)


def _review_job(
    run_dir: Path,
    source_iteration: int,
    job: dict,
    protocol_by_job: dict[str, dict],
    labels_by_job: dict[str, dict],
    labels_by_candidate: dict[str, dict],
    conformation_by_candidate: dict[str, dict],
) -> dict:
    """Build one trajectory review record for an executed MD job.

    Args:
        run_dir: Active run directory.
        source_iteration: Iteration that produced the job.
        job: MD run summary job record.
        protocol_by_job: Protocol metadata keyed by job id.
        labels_by_job: Physical labels keyed by job id.
        labels_by_candidate: Physical labels keyed by candidate id.

    Returns:
        Review record dictionary.
    """

    candidate_id = str(job.get("candidate_id") or "unknown")
    md_job_id = str(job.get("md_job_id") or candidate_id)
    manifest = protocol_by_job.get(md_job_id, {})
    label = labels_by_job.get(md_job_id) or labels_by_candidate.get(candidate_id) or {}
    conformation_item = conformation_by_candidate.get(candidate_id, {})
    gromacs_dir = run_dir / str(job.get("gromacs_dir", ""))
    analysis_dir = run_dir / str(job.get("analysis_dir", ""))
    evidence_paths = _evidence_paths(run_dir, gromacs_dir, analysis_dir)
    file_status = _file_status(gromacs_dir, analysis_dir)
    log_flags = _log_flags(gromacs_dir)
    metrics = _read_json(analysis_dir / "md_metrics.json", {})
    physical_summary = _physical_feature_summary(label, metrics)
    value_class, rationale = _classify_job(job, label, file_status, log_flags, metrics, physical_summary, {}, {}, conformation_item)
    derived_labels = _derived_labels(physical_summary, {}, {}, file_status, log_flags, conformation_item)
    return {
        "schema_version": "trajectory-review-record-v1",
        "source_iteration": source_iteration,
        "candidate_id": candidate_id,
        "md_job_id": md_job_id,
        "replicate_id": job.get("replicate_id"),
        "status": job.get("status"),
        "value_class": value_class,
        "rationale": rationale,
        "problem_id": _problem_id_from_candidate(candidate_id),
        "structure_path": manifest.get("structure_path"),
        "gromacs_dir": job.get("gromacs_dir"),
        "analysis_dir": job.get("analysis_dir"),
        "file_status": file_status,
        "log_flags": log_flags,
        "metrics": metrics,
        "physical_label": label,
        "conformation_state_id": conformation_item.get("state_id"),
        "conformation_region": conformation_item.get("manifold_region"),
        "state_occupancy": conformation_item.get("state_occupancy"),
        "delta_g_proxy": conformation_item.get("delta_g_proxy"),
        "mean_state_ca_rmsd": conformation_item.get("mean_state_ca_rmsd"),
        "transition_proxy": conformation_item.get("transition_proxy"),
        "precision_risk_state": conformation_item.get("precision_risk_state"),
        "low_support_state": conformation_item.get("low_support_state"),
        "state_recommendation": conformation_item.get("candidate_recommendation"),
        "manifold_projection": conformation_item.get("manifold_projection", {}),
        "feature_profile": conformation_item.get("feature_profile", {}),
        "feature_names": conformation_item.get("feature_names", []),
        "feature_vector": conformation_item.get("feature_vector", []),
        "physical_feature_summary": physical_summary,
        "replicate_context": {},
        "fes_proxy": {},
        "derived_labels": derived_labels,
        "evidence_paths": evidence_paths,
        "sample_weight": _sample_weight(value_class, label, physical_summary, {}, derived_labels),
        "label_role": _label_role(value_class, label, derived_labels),
    }


def _review_rejected_job(
    run_dir: Path,
    source_iteration: int,
    item: dict,
    labels_by_candidate: dict[str, dict],
    conformation_by_candidate: dict[str, dict],
) -> dict:
    """Build a low-value review record for a protocol/preflight rejection.

    Args:
        run_dir: Active run directory.
        source_iteration: Source iteration.
        item: Rejected job record.
        labels_by_candidate: Physical labels keyed by candidate id.

    Returns:
        Review record dictionary.
    """

    candidate_id = str(item.get("candidate_id") or "unknown")
    label = labels_by_candidate.get(candidate_id, {})
    conformation_item = conformation_by_candidate.get(candidate_id, {})
    physical_summary = _physical_feature_summary(label, {})
    derived_labels = _derived_labels(physical_summary, {}, {}, {}, {}, conformation_item)
    return {
        "schema_version": "trajectory-review-record-v1",
        "source_iteration": source_iteration,
        "candidate_id": candidate_id,
        "md_job_id": str(item.get("md_job_id") or candidate_id),
        "replicate_id": item.get("replicate_id"),
        "status": "protocol_rejected",
        "value_class": "low_value" if label else "discarded",
        "rationale": "protocol/preflight rejection can be used only as negative physical-readiness evidence" if label else "rejected record has no label evidence",
        "problem_id": _problem_id_from_candidate(candidate_id),
        "structure_path": item.get("structure_path"),
        "conformation_state_id": conformation_item.get("state_id"),
        "conformation_region": conformation_item.get("manifold_region"),
        "state_occupancy": conformation_item.get("state_occupancy"),
        "delta_g_proxy": conformation_item.get("delta_g_proxy"),
        "mean_state_ca_rmsd": conformation_item.get("mean_state_ca_rmsd"),
        "transition_proxy": conformation_item.get("transition_proxy"),
        "precision_risk_state": conformation_item.get("precision_risk_state"),
        "low_support_state": conformation_item.get("low_support_state"),
        "state_recommendation": conformation_item.get("candidate_recommendation"),
        "manifold_projection": conformation_item.get("manifold_projection", {}),
        "feature_profile": conformation_item.get("feature_profile", {}),
        "feature_names": conformation_item.get("feature_names", []),
        "feature_vector": conformation_item.get("feature_vector", []),
        "gromacs_dir": None,
        "analysis_dir": None,
        "file_status": {},
        "log_flags": {},
        "metrics": {},
        "physical_label": label,
        "physical_feature_summary": physical_summary,
        "replicate_context": {},
        "fes_proxy": {},
        "derived_labels": derived_labels,
        "evidence_paths": [],
        "sample_weight": _sample_weight("low_value", label, physical_summary, {}, derived_labels) if label else 0.0,
        "label_role": _label_role("low_value", label, derived_labels) if label else "discarded",
    }


def _annotate_review_context(records: list[dict]) -> list[dict]:
    """Add replicate agreement, FES proxy, derived labels, and weights.

    Args:
        records: Raw historical review records.

    Returns:
        Records with candidate-level and problem-level physical context.
    """

    replicate_by_candidate = _replicate_context_by_candidate(records)
    fes_by_job = _fes_proxy_by_job(records)
    annotated = []
    for record in records:
        replicate_context = replicate_by_candidate.get(str(record.get("candidate_id")), {})
        fes_proxy = fes_by_job.get(str(record.get("md_job_id")), {})
        physical_summary = record.get("physical_feature_summary", {})
        derived_labels = _derived_labels(
            physical_summary,
            replicate_context,
            fes_proxy,
            record.get("file_status", {}),
            record.get("log_flags", {}),
        )
        value_class, rationale = _classify_job(
            record,
            record.get("physical_label", {}),
            record.get("file_status", {}),
            record.get("log_flags", {}),
            record.get("metrics", {}),
            physical_summary,
            replicate_context,
            fes_proxy,
            {
                "state_id": record.get("conformation_state_id"),
                "manifold_region": record.get("conformation_region"),
                "state_occupancy": record.get("state_occupancy"),
                "delta_g_proxy": record.get("delta_g_proxy"),
                "mean_state_ca_rmsd": record.get("mean_state_ca_rmsd"),
                "transition_proxy": record.get("transition_proxy"),
                "precision_risk_state": record.get("precision_risk_state"),
                "low_support_state": record.get("low_support_state"),
                "candidate_recommendation": record.get("state_recommendation"),
            },
        )
        enriched = dict(record)
        enriched["value_class"] = value_class
        enriched["rationale"] = rationale
        enriched["replicate_context"] = replicate_context
        enriched["fes_proxy"] = fes_proxy
        enriched["derived_labels"] = derived_labels
        trajectory_summary = trajectory_summary_from_label(record.get("physical_label", {}))
        if trajectory_summary.get("has_true_trajectory_evidence"):
            merged_derived_labels = dict(derived_labels)
            merged_derived_labels.update(trajectory_summary.get("derived_labels", {}))
            merged_training_targets = dict(record.get("training_targets", {}) or {})
            merged_training_targets.update(trajectory_summary.get("training_targets", {}))
            enriched["trajectory_label"] = trajectory_summary
            enriched["trajectory_label_source"] = trajectory_summary.get("label_source")
            enriched["trajectory_state_label_count"] = trajectory_summary.get("trajectory_state_label_count", 0)
            enriched["trajectory_true_label_count"] = trajectory_summary.get("true_trajectory_state_label_count", 0)
            enriched["trajectory_dominant_state_id"] = trajectory_summary.get("dominant_state_id")
            enriched["trajectory_dominant_state_fraction"] = trajectory_summary.get("dominant_state_fraction", 0.0)
            enriched["derived_labels"] = merged_derived_labels
            enriched["value_class"] = trajectory_summary.get("value_class") or value_class
            enriched["sample_weight"] = max(
                float(record.get("sample_weight") or 0.0),
                float(trajectory_summary.get("sample_weight") or 0.0),
            )
            enriched["label_role"] = trajectory_summary.get("label_role") or enriched["label_role"]
            enriched["training_targets"] = merged_training_targets
            enriched["mesoscopic_state_id"] = trajectory_summary.get("mesoscopic_state_id") or record.get("conformation_state_id")
            enriched["mesoscopic_region"] = trajectory_summary.get("mesoscopic_region") or record.get("conformation_region") or merged_derived_labels.get("mesoscopic_region")
            enriched["state_occupancy"] = trajectory_summary.get("state_occupancy") if trajectory_summary.get("state_occupancy") is not None else record.get("state_occupancy")
            enriched["delta_g_proxy"] = trajectory_summary.get("delta_g_proxy") if trajectory_summary.get("delta_g_proxy") is not None else record.get("delta_g_proxy")
            enriched["transition_proxy"] = trajectory_summary.get("transition_proxy") if trajectory_summary.get("transition_proxy") is not None else record.get("transition_proxy")
            enriched["precision_risk_state"] = trajectory_summary.get("precision_risk_state") if trajectory_summary.get("precision_risk_state") is not None else record.get("precision_risk_state")
            enriched["low_support_state"] = trajectory_summary.get("low_support_state") if trajectory_summary.get("low_support_state") is not None else record.get("low_support_state")
            enriched["manifold_projection"] = trajectory_summary.get("manifold_projection") or record.get("manifold_projection", {})
            enriched["feature_profile"] = trajectory_summary.get("feature_profile") or record.get("feature_profile", {})
            enriched["feature_vector"] = trajectory_summary.get("feature_vector") or record.get("feature_vector", [])
        conformation_context = {
            "state_id": record.get("conformation_state_id"),
            "manifold_region": record.get("conformation_region"),
            "state_occupancy": record.get("state_occupancy"),
            "delta_g_proxy": record.get("delta_g_proxy"),
            "mean_state_ca_rmsd": record.get("mean_state_ca_rmsd"),
            "transition_proxy": record.get("transition_proxy"),
            "precision_risk_state": record.get("precision_risk_state"),
            "low_support_state": record.get("low_support_state"),
            "candidate_recommendation": record.get("state_recommendation"),
        }
        enriched["sample_weight"] = _sample_weight(
            value_class,
            record.get("physical_label", {}),
            physical_summary,
            replicate_context,
            derived_labels,
            conformation_context,
        )
        enriched["label_role"] = _label_role(value_class, record.get("physical_label", {}), derived_labels, conformation_context)
        enriched["training_targets"] = _training_targets(
            value_class,
            enriched["label_role"],
            derived_labels,
            enriched["sample_weight"],
            conformation_context,
        )
        annotated.append(enriched)
    return annotated


def _replicate_context_by_candidate(records: list[dict]) -> dict[str, dict]:
    """Summarize candidate-level replicate agreement.

    Args:
        records: Historical review records.

    Returns:
        Mapping from candidate ID to replicate agreement context.
    """

    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(str(record.get("candidate_id")), []).append(record)
    contexts: dict[str, dict] = {}
    for candidate_id, items in grouped.items():
        executed = [item for item in items if item.get("status") not in {"protocol_rejected", "preflight_rejected"}]
        succeeded = [item for item in items if item.get("status") == "succeeded"]
        stability_values = [
            item.get("physical_feature_summary", {}).get("stable_after_relaxation")
            for item in items
            if item.get("physical_feature_summary", {}).get("stable_after_relaxation") is not None
        ]
        stable_count = sum(1 for value in stability_values if value is True)
        known_count = len(stability_values)
        stable_fraction = stable_count / max(1, known_count)
        confidence_values = [
            float(item.get("physical_feature_summary", {}).get("confidence", 0.0) or 0.0)
            for item in items
            if item.get("physical_feature_summary", {}).get("confidence") is not None
        ]
        energy_deltas = [
            float(item.get("physical_feature_summary", {}).get("potential_energy_delta"))
            for item in items
            if _is_number(item.get("physical_feature_summary", {}).get("potential_energy_delta"))
        ]
        if known_count == 0:
            agreement_status = "no_stability_signal"
        elif known_count == 1:
            agreement_status = "single_replicate"
        elif stable_fraction >= 0.8:
            agreement_status = "consistent_stable"
        elif stable_fraction <= 0.2:
            agreement_status = "consistent_unstable"
        else:
            agreement_status = "mixed_replicates"
        contexts[candidate_id] = {
            "candidate_id": candidate_id,
            "review_record_count": len(items),
            "executed_replicate_count": len(executed),
            "succeeded_replicate_count": len(succeeded),
            "known_stability_count": known_count,
            "stable_replicate_count": stable_count,
            "stable_fraction": round(stable_fraction, 4),
            "agreement_status": agreement_status,
            "mean_confidence": round(sum(confidence_values) / max(1, len(confidence_values)), 4),
            "energy_delta_min": round(min(energy_deltas), 4) if energy_deltas else None,
            "energy_delta_max": round(max(energy_deltas), 4) if energy_deltas else None,
            "energy_delta_range": round(max(energy_deltas) - min(energy_deltas), 4) if len(energy_deltas) > 1 else 0.0,
            "md_job_ids": [item.get("md_job_id") for item in items],
        }
    return contexts


def _fes_proxy_by_job(records: list[dict]) -> dict[str, dict]:
    """Compute within-problem relative energy proxy for near-FEL labels.

    Args:
        records: Historical review records.

    Returns:
        Mapping from MD job ID to FES proxy payload.
    """

    by_problem: dict[str, list[dict]] = {}
    for record in records:
        final_energy = record.get("physical_feature_summary", {}).get("potential_energy_final")
        if _is_number(final_energy):
            by_problem.setdefault(str(record.get("problem_id")), []).append(record)
    proxies: dict[str, dict] = {}
    for problem_id, items in by_problem.items():
        energies = [float(item.get("physical_feature_summary", {}).get("potential_energy_final")) for item in items]
        min_energy = min(energies)
        max_energy = max(energies)
        span = max(max_energy - min_energy, 1.0)
        ordered_ids = [
            str(item.get("md_job_id"))
            for item in sorted(items, key=lambda value: float(value.get("physical_feature_summary", {}).get("potential_energy_final")))
        ]
        top_quartile_count = max(1, int(len(ordered_ids) * 0.25 + 0.999))
        top_ids = set(ordered_ids[:top_quartile_count])
        for item in items:
            md_job_id = str(item.get("md_job_id"))
            energy = float(item.get("physical_feature_summary", {}).get("potential_energy_final"))
            delta_from_min = energy - min_energy
            normalized_rank = delta_from_min / span
            proxies[md_job_id] = {
                "schema_version": "historical-fes-proxy-v1",
                "method": "relative_final_potential_energy_within_problem",
                "problem_id": problem_id,
                "support_count": len(items),
                "potential_energy_final": round(energy, 4),
                "delta_from_problem_min": round(delta_from_min, 4),
                "normalized_energy_rank": round(normalized_rank, 4),
                "near_fel_minimum": bool(md_job_id in top_ids and normalized_rank <= 0.25),
                "limitations": [
                    "This is a ranking proxy, not a converged free-energy estimate.",
                    "Potential energies are compared only within the same problem.",
                ],
            }
    return proxies


def _classify_job(
    job: dict,
    label: dict,
    file_status: dict,
    log_flags: dict,
    metrics: dict,
    physical_summary: dict | None = None,
    replicate_context: dict | None = None,
    fes_proxy: dict | None = None,
    conformation_item: dict | None = None,
) -> tuple[str, str]:
    """Classify a historical MD job by reuse value.

    Args:
        job: MD run summary job.
        label: Physical label payload.
        file_status: File availability summary.
        log_flags: Log-derived flags.
        metrics: Parsed MD metrics.
        physical_summary: Parsed physical feature summary.
        replicate_context: Candidate-level replicate agreement.
        fes_proxy: Within-problem free-energy proxy.
        conformation_item: Candidate-level mesoscopic conformation summary.

    Returns:
        Value class and rationale.
    """

    physical_summary = physical_summary or _physical_feature_summary(label, metrics)
    replicate_context = replicate_context or {}
    fes_proxy = fes_proxy or {}
    conformation_item = conformation_item or {}
    labels = label.get("labels", {}) if label else {}
    confidence = float(physical_summary.get("confidence", 0.0) or 0.0)
    stable = physical_summary.get("stable_after_relaxation")
    has_core = file_status.get("has_md_tpr") and file_status.get("has_md_log") and file_status.get("has_md_edr")
    has_analysis = bool(file_status.get("has_analysis_metrics"))
    agreement = str(replicate_context.get("agreement_status", "no_stability_signal"))
    near_fel = bool(fes_proxy.get("near_fel_minimum"))
    manifold_region = str(conformation_item.get("manifold_region") or "")
    precision_risk_state = bool(conformation_item.get("precision_risk_state"))
    low_support_state = bool(conformation_item.get("low_support_state"))
    long_or_replicated = (
        float(physical_summary.get("sampling_length_ps", 0.0) or 0.0) >= 100.0
        or int(replicate_context.get("known_stability_count", 0) or 0) >= 2
    )
    energy_parsed = physical_summary.get("potential_energy_status") == "parsed"
    trajectory_parsed = (
        physical_summary.get("trajectory_rmsd_status") == "parsed"
        or physical_summary.get("trajectory_rg_status") == "parsed"
    )
    if log_flags.get("fatal_error") and not has_analysis:
        return "discarded", "fatal log evidence and no parsed analysis metrics"
    if labels.get("md_preflight_rejected") or labels.get("md_failed"):
        return "low_value", "failure or preflight evidence is useful as negative physical-readiness signal"
    if job.get("status") != "succeeded" and not has_analysis:
        return "discarded", "job did not succeed and has no reusable analysis metrics"
    if not (file_status.get("has_md_edr") or has_analysis):
        return "discarded", "missing both energy/trajectory analysis evidence"
    if precision_risk_state and low_support_state:
        return "low_value", "mesoscopic state is both precision risky and low support"
    if (
        job.get("status") == "succeeded"
        and has_core
        and has_analysis
        and stable is True
        and energy_parsed
        and trajectory_parsed
        and near_fel
        and agreement in {"consistent_stable", "single_replicate"}
        and long_or_replicated
        and confidence >= 0.45
        and manifold_region not in {"high_risk_edge"}
    ):
        return "high_value", "successful MD with core files, parsed dynamics, near-FEL proxy, and replicate-compatible stability"
    if job.get("status") == "succeeded" and (has_core or has_analysis) and (stable is True or energy_parsed):
        return "medium_value", "successful MD with reusable stability or energy evidence"
    if label and stable is False:
        return "low_value", "negative or risk evidence is useful with low training weight"
    if metrics:
        return "medium_value", "parsed metrics are available even though job status is incomplete"
    return "discarded", "insufficient physical evidence for training reuse"


def _physical_feature_summary(label: dict, metrics: dict) -> dict:
    """Merge physical labels and metrics into one feature summary.

    Args:
        label: Physical label payload.
        metrics: Parsed MD metric payload.

    Returns:
        Compact feature summary for review and training labels.
    """

    labels = label.get("labels", {}) if label else {}
    quality = label.get("quality", {}) if label else {}
    return {
        "stable_after_relaxation": _coalesce(labels.get("stable_after_relaxation"), metrics.get("stable_after_relaxation")),
        "sampling_length_ps": _coalesce(labels.get("sampling_length_ps"), metrics.get("sampling_length_ps")),
        "confidence": _coalesce(quality.get("confidence"), metrics.get("confidence"), 0.0),
        "potential_energy_status": _coalesce(labels.get("potential_energy_status"), metrics.get("potential_energy_status")),
        "potential_energy_initial": _coalesce(labels.get("potential_energy_initial"), metrics.get("potential_energy_initial")),
        "potential_energy_final": _coalesce(labels.get("potential_energy_final"), metrics.get("potential_energy_final")),
        "potential_energy_delta": _coalesce(labels.get("potential_energy_delta"), metrics.get("potential_energy_delta")),
        "potential_energy_trend": _coalesce(labels.get("potential_energy_trend"), metrics.get("potential_energy_trend")),
        "trajectory_rmsd_status": _coalesce(labels.get("trajectory_rmsd_status"), metrics.get("trajectory_rmsd_status")),
        "trajectory_rmsd_initial_nm": _coalesce(labels.get("trajectory_rmsd_initial_nm"), metrics.get("trajectory_rmsd_initial_nm")),
        "trajectory_rmsd_final_nm": _coalesce(labels.get("trajectory_rmsd_final_nm"), metrics.get("trajectory_rmsd_final_nm")),
        "trajectory_rmsd_max_nm": _coalesce(labels.get("trajectory_rmsd_max_nm"), metrics.get("trajectory_rmsd_max_nm")),
        "trajectory_rmsd_drift_nm": _coalesce(labels.get("trajectory_rmsd_drift_nm"), metrics.get("trajectory_rmsd_drift_nm")),
        "trajectory_rg_status": _coalesce(labels.get("trajectory_rg_status"), metrics.get("trajectory_rg_status")),
        "trajectory_rg_final_nm": _coalesce(labels.get("trajectory_rg_final_nm"), metrics.get("trajectory_rg_final_nm")),
        "trajectory_rg_drift_nm": _coalesce(labels.get("trajectory_rg_drift_nm"), metrics.get("trajectory_rg_drift_nm")),
        "start_radius_of_gyration": _coalesce(labels.get("start_radius_of_gyration"), metrics.get("start_radius_of_gyration")),
        "energy_improved_or_plateau": _energy_improved_or_plateau(labels, metrics),
    }


def _derived_labels(
    physical_summary: dict,
    replicate_context: dict,
    fes_proxy: dict,
    file_status: dict,
    log_flags: dict,
    conformation_item: dict | None = None,
) -> dict:
    """Derive multiscale labels for training and review.

    Args:
        physical_summary: Merged physical metrics.
        replicate_context: Candidate-level replicate context.
        fes_proxy: Relative energy proxy.
        file_status: MD file availability summary.
        log_flags: Log-derived flags.
        conformation_item: Candidate-level conformation summary.

    Returns:
        Derived label dictionary aligned with the active-learning schema.
    """

    stable = physical_summary.get("stable_after_relaxation")
    agreement = str(replicate_context.get("agreement_status", "no_stability_signal"))
    confidence = float(physical_summary.get("confidence", 0.0) or 0.0)
    near_fel = bool(fes_proxy.get("near_fel_minimum"))
    conformation_item = conformation_item or {}
    manifold_region = str(conformation_item.get("manifold_region") or "")
    state_occupancy = _maybe_float(conformation_item.get("state_occupancy"))
    delta_g_proxy = _maybe_float(conformation_item.get("delta_g_proxy"))
    transition_proxy = _maybe_float(conformation_item.get("transition_proxy"))
    precision_risk_state = bool(conformation_item.get("precision_risk_state"))
    conformation_low_support = bool(conformation_item.get("low_support_state"))
    energy_ok = bool(physical_summary.get("energy_improved_or_plateau"))
    rmsd_final = _maybe_float(physical_summary.get("trajectory_rmsd_final_nm"))
    rmsd_drift = _maybe_float(physical_summary.get("trajectory_rmsd_drift_nm"))
    rg_drift = _maybe_float(physical_summary.get("trajectory_rg_drift_nm"))
    unstable_or_drifted = bool(
        stable is False
        or (rmsd_final is not None and rmsd_final > 0.4)
        or (rmsd_drift is not None and rmsd_drift > 0.2)
        or (rg_drift is not None and abs(rg_drift) > 0.25)
        or log_flags.get("fatal_error")
        or precision_risk_state
    )
    stable_basin = bool(
        stable is True
        and energy_ok
        and agreement in {"consistent_stable", "single_replicate"}
        and (manifold_region in {"stable_basin_core", "transition_edge", ""} or state_occupancy is None or state_occupancy >= 0.35)
    )
    high_uncertainty = bool(
        confidence < 0.45
        or agreement in {"mixed_replicates", "no_stability_signal"}
        or not file_status.get("has_analysis_metrics")
        or conformation_low_support
        or manifold_region in {"transition_edge", "uncertain_hole", "coverage_gap_region"}
    )
    replicate_low_support = bool(int(replicate_context.get("known_stability_count", 0) or 0) < 2)
    low_support_state = bool(replicate_low_support or conformation_low_support)
    transition_path = bool(
        not stable_basin
        and not log_flags.get("fatal_error")
        and (
            agreement == "mixed_replicates"
            or (rmsd_drift is not None and 0.1 <= abs(rmsd_drift) <= 0.3)
            or (transition_proxy is not None and transition_proxy >= 0.45)
            or manifold_region in {"transition_edge", "uncertain_hole"}
        )
    )
    near_fel_support = bool(near_fel or (delta_g_proxy is not None and delta_g_proxy <= 0.25 and stable_basin))
    return {
        "stable_basin": stable_basin,
        "unstable_or_drifted": unstable_or_drifted,
        "transition_path": transition_path,
        "near_fel_minimum": bool(stable_basin and near_fel_support),
        "high_uncertainty": high_uncertainty,
        "low_support_state": low_support_state,
        "coverage_gap": low_support_state or high_uncertainty,
        "mesoscopic_region": manifold_region or "unknown",
        "state_occupancy": state_occupancy,
        "delta_g_proxy": delta_g_proxy,
        "transition_proxy": transition_proxy,
        "precision_risk_state": precision_risk_state,
        "label_schema": "historical-md-multiscale-labels-v1",
    }


def _training_label(record: dict) -> dict:
    """Convert one usable review record into a training-label row.

    Args:
        record: Historical MD review record.

    Returns:
        Training label dictionary.
    """

    physical = record.get("physical_label") or {}
    labels = physical.get("labels", {}) if physical else {}
    physical_summary = record.get("physical_feature_summary", {})
    derived_labels = record.get("derived_labels", {})
    replicate_context = record.get("replicate_context", {})
    fes_proxy = record.get("fes_proxy", {})
    training_targets = record.get("training_targets") or _training_targets(
        record.get("value_class"),
        record.get("label_role"),
        derived_labels,
        record.get("sample_weight"),
        {
            "state_id": record.get("conformation_state_id"),
            "manifold_region": record.get("conformation_region") or derived_labels.get("mesoscopic_region"),
            "state_occupancy": record.get("state_occupancy"),
            "delta_g_proxy": record.get("delta_g_proxy"),
            "transition_proxy": record.get("transition_proxy"),
        },
    )
    return {
        "schema_version": "historical-md-training-label-v1",
        "candidate_id": record.get("candidate_id"),
        "md_job_id": record.get("md_job_id"),
        "source_iteration": record.get("source_iteration"),
        "problem_id": record.get("problem_id"),
        "structure_path": record.get("structure_path"),
        "label_role": record.get("label_role"),
        "value_class": record.get("value_class"),
        "sample_weight": record.get("sample_weight"),
        "trajectory_label_source": record.get("trajectory_label_source"),
        "trajectory_state_label_count": record.get("trajectory_state_label_count"),
        "trajectory_true_label_count": record.get("trajectory_true_label_count"),
        "trajectory_dominant_state_id": record.get("trajectory_dominant_state_id"),
        "trajectory_dominant_state_fraction": record.get("trajectory_dominant_state_fraction"),
        "stable_after_relaxation": physical_summary.get("stable_after_relaxation"),
        "potential_energy_status": physical_summary.get("potential_energy_status"),
        "potential_energy_delta": physical_summary.get("potential_energy_delta"),
        "potential_energy_final": physical_summary.get("potential_energy_final"),
        "trajectory_rmsd_final_nm": physical_summary.get("trajectory_rmsd_final_nm"),
        "trajectory_rmsd_drift_nm": physical_summary.get("trajectory_rmsd_drift_nm"),
        "trajectory_rg_final_nm": physical_summary.get("trajectory_rg_final_nm"),
        "trajectory_rg_drift_nm": physical_summary.get("trajectory_rg_drift_nm"),
        "confidence": physical_summary.get("confidence"),
        "derived_labels": derived_labels,
        "mesoscopic_state_id": record.get("conformation_state_id"),
        "mesoscopic_region": record.get("conformation_region") or derived_labels.get("mesoscopic_region"),
        "state_occupancy": record.get("state_occupancy"),
        "delta_g_proxy": record.get("delta_g_proxy"),
        "mean_state_ca_rmsd": record.get("mean_state_ca_rmsd"),
        "transition_proxy": record.get("transition_proxy"),
        "precision_risk_state": record.get("precision_risk_state"),
        "low_support_state": record.get("low_support_state"),
        "state_recommendation": record.get("state_recommendation"),
        "manifold_projection": record.get("manifold_projection", {}),
        "feature_profile": record.get("feature_profile", {}),
        "feature_names": record.get("feature_names", []),
        "feature_vector": record.get("feature_vector", []),
        "trajectory_label": record.get("trajectory_label", {}),
        "physical_feature_summary": physical_summary,
        "replicate_context": replicate_context,
        "fes_proxy": fes_proxy,
        "training_targets": training_targets,
        "evidence_paths": record.get("evidence_paths", []),
        "rationale": record.get("rationale"),
    }


def _file_status(gromacs_dir: Path, analysis_dir: Path) -> dict:
    """Summarize expected MD and analysis file availability.

    Args:
        gromacs_dir: GROMACS job directory.
        analysis_dir: Analysis directory.

    Returns:
        File status dictionary.
    """

    return {
        "has_md_xtc": (gromacs_dir / "md.xtc").exists(),
        "has_md_edr": (gromacs_dir / "md.edr").exists(),
        "has_md_tpr": (gromacs_dir / "md.tpr").exists(),
        "has_md_log": (gromacs_dir / "md.log").exists(),
        "has_md_gro": (gromacs_dir / "md.gro").exists(),
        "has_commands_log": (gromacs_dir / "commands.log").exists(),
        "has_analysis_metrics": (analysis_dir / "md_metrics.json").exists(),
        "has_trajectory_summary": (analysis_dir / "trajectory_summary.md").exists(),
    }


def _log_flags(gromacs_dir: Path) -> dict:
    """Extract coarse failure flags from MD logs.

    Args:
        gromacs_dir: GROMACS directory.

    Returns:
        Log flag dictionary.
    """

    text = ""
    for name in ["commands.log", "md.log"]:
        path = gromacs_dir / name
        if path.exists():
            text += path.read_text(encoding="utf-8", errors="replace")[-12000:].lower()
    return {
        "fatal_error": "fatal error" in text,
        "timeout": "timeout" in text or "timed out" in text,
        "returncode_nonzero": "returncode=0" not in text and "returncode=" in text,
        "finished_mdrun": "finished mdrun" in text or "writing final coordinates" in text,
    }


def _evidence_paths(run_dir: Path, gromacs_dir: Path, analysis_dir: Path) -> list[str]:
    """Collect existing evidence file paths relative to run_dir.

    Args:
        run_dir: Active run directory.
        gromacs_dir: GROMACS directory.
        analysis_dir: Analysis directory.

    Returns:
        Existing evidence paths.
    """

    paths = []
    for path in [
        gromacs_dir / "commands.log",
        gromacs_dir / "md.log",
        gromacs_dir / "md.edr",
        gromacs_dir / "md.tpr",
        gromacs_dir / "md.xtc",
        gromacs_dir / "md.gro",
        analysis_dir / "md_metrics.json",
        analysis_dir / "trajectory_summary.md",
        analysis_dir / "rmsd.xvg",
        analysis_dir / "gyrate.xvg",
        analysis_dir / "potential_energy.xvg",
    ]:
        if path.exists():
            paths.append(str(path.relative_to(run_dir)))
    return paths


def _sample_weight(
    value_class: str,
    label: dict,
    physical_summary: dict | None = None,
    replicate_context: dict | None = None,
    derived_labels: dict | None = None,
    conformation_item: dict | None = None,
) -> float:
    """Return training sample weight for one value class.

    Args:
        value_class: Review value class.
        label: Physical label payload.
        physical_summary: Parsed physical feature summary.
        replicate_context: Candidate-level replicate agreement.
        derived_labels: Multiscale derived labels.
        conformation_item: Candidate-level conformation summary.

    Returns:
        Numeric sample weight.
    """

    physical_summary = physical_summary or _physical_feature_summary(label, {})
    replicate_context = replicate_context or {}
    derived_labels = derived_labels or {}
    conformation_item = conformation_item or {}
    if value_class == "high_value":
        base = 1.0
    elif value_class == "medium_value":
        base = 0.6
    elif value_class == "low_value":
        base = 0.25
    else:
        return 0.0
    confidence = float(physical_summary.get("confidence", 0.0) or 0.0)
    confidence_factor = 0.5 + min(0.9, max(0.0, confidence)) * 0.5
    agreement = str(replicate_context.get("agreement_status", "no_stability_signal"))
    if agreement == "consistent_stable":
        base += 0.12
    elif agreement == "consistent_unstable":
        base += 0.05
    elif agreement == "mixed_replicates":
        base -= 0.12
    if derived_labels.get("near_fel_minimum"):
        base += 0.12
    if derived_labels.get("high_uncertainty"):
        base -= 0.08
    if derived_labels.get("unstable_or_drifted") and value_class != "low_value":
        base -= 0.15
    if conformation_item.get("manifold_region") == "stable_basin_core":
        base += 0.08
    if conformation_item.get("manifold_region") in {"transition_edge", "coverage_gap_region"}:
        base -= 0.05
    if conformation_item.get("manifold_region") == "high_risk_edge":
        base -= 0.12
    if bool(conformation_item.get("precision_risk_state")):
        base -= 0.08
    if bool(conformation_item.get("low_support_state")):
        base -= 0.04
    return round(max(0.05, min(1.0, base * confidence_factor)), 4)


def _label_role(value_class: str, label: dict, derived_labels: dict | None = None, conformation_item: dict | None = None) -> str:
    """Infer label role for training.

    Args:
        value_class: Review value class.
        label: Physical label payload.
        derived_labels: Multiscale derived labels.
        conformation_item: Candidate-level conformation summary.

    Returns:
        Label role string.
    """

    derived_labels = derived_labels or {}
    conformation_item = conformation_item or {}
    labels = label.get("labels", {}) if label else {}
    region = str(conformation_item.get("manifold_region") or "")
    if value_class == "discarded":
        return "discarded"
    if labels.get("md_preflight_rejected"):
        return "negative_physical_readiness"
    if region == "high_risk_edge" and not labels.get("stable_after_relaxation"):
        return "negative_mesoscopic_risk"
    if region == "uncertain_hole":
        return "uncertain_low_support_physics"
    if region == "transition_edge" and derived_labels.get("transition_path"):
        return "transition_or_exploration_target"
    if derived_labels.get("near_fel_minimum"):
        return "positive_near_fel_minimum"
    if derived_labels.get("transition_path"):
        return "transition_or_exploration_target"
    if derived_labels.get("unstable_or_drifted"):
        return "negative_unstable_or_drifted"
    if derived_labels.get("high_uncertainty"):
        return "uncertain_low_support_physics"
    if labels.get("stable_after_relaxation"):
        return "positive_stable_basin"
    return "negative_or_uncertain_physics"


def _training_targets(
    value_class: str,
    label_role: str,
    derived_labels: dict,
    sample_weight: float | None,
    conformation_item: dict | None = None,
) -> dict:
    """Build explicit training targets from review labels.

    Args:
        value_class: Historical review value class.
        label_role: Training role label.
        derived_labels: Derived multiscale label dictionary.
        sample_weight: Final sample weight.
        conformation_item: Candidate-level conformation summary.

    Returns:
        Training target dictionary.
    """

    conformation_item = conformation_item or {}
    region = str(conformation_item.get("manifold_region") or "")
    return {
        "prefer_for_generation": bool(derived_labels.get("stable_basin") or derived_labels.get("near_fel_minimum") or region == "stable_basin_core"),
        "avoid_for_generation": bool(
            derived_labels.get("unstable_or_drifted")
            or label_role == "negative_physical_readiness"
            or region == "high_risk_edge"
            or bool(conformation_item.get("precision_risk_state"))
        ),
        "explore_for_generation": bool(
            derived_labels.get("transition_path")
            or derived_labels.get("coverage_gap")
            or region in {"transition_edge", "uncertain_hole", "coverage_gap_region"}
        ),
        "stable_basin_target": bool(derived_labels.get("stable_basin")),
        "near_fel_target": bool(derived_labels.get("near_fel_minimum")),
        "transition_target": bool(derived_labels.get("transition_path")),
        "uncertainty_target": bool(derived_labels.get("high_uncertainty")),
        "mesoscopic_region_target": conformation_item.get("manifold_region"),
        "mesoscopic_state_id": conformation_item.get("state_id"),
        "state_occupancy": conformation_item.get("state_occupancy"),
        "delta_g_proxy": conformation_item.get("delta_g_proxy"),
        "transition_proxy": conformation_item.get("transition_proxy"),
        "value_class": value_class,
        "label_role": label_role,
        "sample_weight": sample_weight,
    }


def _value_class_counts(records: list[dict]) -> dict:
    """Count records by value class.

    Args:
        records: Review records.

    Returns:
        Count dictionary.
    """

    counts: dict[str, int] = {}
    for record in records:
        key = str(record.get("value_class"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _count_by(records: list[dict], field: str) -> dict:
    """Count values for an arbitrary record field.

    Args:
        records: Record list.
        field: Field name to count.

    Returns:
        Count dictionary keyed by field value.
    """

    counts: dict[str, int] = {}
    for record in records:
        key = str(record.get(field))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _render_report(inventory: dict, usable: dict, rejected: dict) -> str:
    """Render a Markdown historical MD review report.

    Args:
        inventory: Inventory payload.
        usable: Usable manifest.
        rejected: Rejected manifest.

    Returns:
        Markdown report text.
    """

    lines = [
        "# Historical MD Trajectory Review",
        "",
        f"- Run ID: `{inventory.get('run_id')}`",
        f"- Review iteration: {inventory.get('review_iteration')}",
        f"- Total reviewed records: {inventory.get('record_count')}",
        f"- Usable records: {usable.get('usable_count')}",
        f"- Rejected records: {rejected.get('rejected_count')}",
        f"- Value class counts: `{json.dumps(inventory.get('value_class_counts', {}), sort_keys=True)}`",
        f"- Mesoscopic region counts: `{json.dumps(inventory.get('manifold_region_counts', {}), sort_keys=True)}`",
        f"- Derived label counts: `{json.dumps(_derived_label_counts(inventory.get('records', [])), sort_keys=True)}`",
        "",
        "## Usable Records",
        "",
    ]
    for record in usable.get("records", [])[:200]:
        lines.append(
            f"- `{record.get('md_job_id')}` iter={record.get('source_iteration')} "
            f"candidate=`{record.get('candidate_id')}` value=`{record.get('value_class')}` "
            f"role=`{record.get('label_role')}` region=`{record.get('conformation_region')}` weight={record.get('sample_weight')}: {record.get('rationale')}"
        )
    if usable.get("usable_count", 0) > 200:
        lines.append(f"- ... truncated {usable.get('usable_count') - 200} additional usable records")
    lines.extend(["", "## Rejection Summary", ""])
    for record in rejected.get("records", [])[:100]:
        lines.append(
            f"- `{record.get('md_job_id')}` iter={record.get('source_iteration')} "
            f"candidate=`{record.get('candidate_id')}`: {record.get('rationale')}"
        )
    return "\n".join(lines) + "\n"


def _derived_label_counts(records: list[dict]) -> dict:
    """Count true values in derived label dictionaries.

    Args:
        records: Review records.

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


def _coalesce(*values):
    """Return the first non-null value.

    Args:
        values: Candidate values.

    Returns:
        First value that is not None.
    """

    for value in values:
        if value is not None:
            return value
    return None


def _energy_improved_or_plateau(labels: dict, metrics: dict) -> bool:
    """Return whether potential energy evidence improved or plateaued.

    Args:
        labels: Physical label values.
        metrics: Parsed metric values.

    Returns:
        True when energy trend or delta supports relaxation.
    """

    trend = _coalesce(labels.get("potential_energy_trend"), metrics.get("potential_energy_trend"))
    delta = _coalesce(labels.get("potential_energy_delta"), metrics.get("potential_energy_delta"))
    if trend == "decreasing_or_plateau":
        return True
    if _is_number(delta):
        return float(delta) <= 0.0
    return False


def _is_number(value) -> bool:
    """Return whether a value can be parsed as a finite float.

    Args:
        value: Candidate value.

    Returns:
        True when value is numeric.
    """

    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _maybe_float(value) -> float | None:
    """Parse a nullable float value.

    Args:
        value: Candidate value.

    Returns:
        Parsed float or None.
    """

    if not _is_number(value):
        return None
    return float(value)


def _next_review_index(run_dir: Path) -> int:
    """Return the next historical MD review index.

    Args:
        run_dir: Active run directory.

    Returns:
        One-based review index.
    """

    root = run_dir / "artifacts" / "historical_md_review"
    existing = [int(path.name.split("_")[-1]) for path in root.glob("review_*") if path.name.split("_")[-1].isdigit()]
    return max(existing, default=0) + 1


def _parse_iteration(iter_dir: Path) -> int | None:
    """Parse `iter_XXX` directory names.

    Args:
        iter_dir: Iteration directory path.

    Returns:
        Iteration number or None.
    """

    try:
        return int(iter_dir.name.split("_")[-1])
    except Exception:
        return None


def _problem_id_from_candidate(candidate_id: str) -> str:
    """Infer problem id from candidate id.

    Args:
        candidate_id: Workflow candidate id.

    Returns:
        Problem id string.
    """

    return str(candidate_id).split("_", 1)[0]


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON or return default.

    Args:
        path: JSON path.
        default: Fallback dictionary.

    Returns:
        Parsed JSON dictionary.
    """

    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _read_jsonl(path: Path) -> list[dict]:
    """Read JSONL records.

    Args:
        path: JSONL path.

    Returns:
        List of parsed records.
    """

    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    return records


# End of file: reviews historical MD trajectories and converts reusable evidence into training labels.
