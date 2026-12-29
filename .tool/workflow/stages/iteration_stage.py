from __future__ import annotations

import json
import math

from project_agents.schemas.structures import StructureManifest, StructureRecord
from project_tool.evaluation.metrics import validate_cif
from project_tool.evaluation.conformation import load_conformation_evidence
from project_tool.structure.mmcif import parse_mmcif_atoms
from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.db import insert_decision
from project_tool.runtime.core.run_context import RunContext
from project_tool.training.learning_closure import closure_truthfulness, proxy_or_unavailable_learning
from project_agents.schemas.methods import IterationDecision


class IterationStage(WorkflowStage):
    name = "IterationAgent"
    stage_name = "IterationStage"
    next_agent = "ReviewerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        total_iterations = int(settings.get("iterations", 1))
        if bool(settings.get("md_traj_review_mode")):
            return _run_md_traj_review_iteration(ctx, self.name, iteration, total_iterations, settings)
        metrics_path = ctx.run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"missing iteration metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        physical_summary = _load_physical_summary(ctx, iteration)
        boltz_schedule = _load_iteration_json(ctx, iteration, "boltz_sampling_schedule.json")
        v_phi_manifest = _load_run_json(ctx, f"artifacts/v_phi/iter_{iteration:03d}/v_phi_manifest.json")
        convergence_summary = _load_run_json(ctx, f"artifacts/convergence/iter_{iteration:03d}/convergence_summary.json")
        convergence_gate = _load_run_json(ctx, f"artifacts/convergence/iter_{iteration:03d}/convergence_gate.json")
        best = settings.get("best_iteration") or {}
        current_score = _combined_score(metrics, physical_summary)
        best_score = float(best.get("proxy_score", -1.0))
        selected = current_score >= best_score
        best_iteration = iteration if selected else int(best.get("iteration", iteration))
        next_strength = _next_strength(float(settings.get("diversification_strength", 1.0)), metrics, physical_summary)
        md_updates = _next_md_settings(settings, physical_summary, settings.get("planned_phase_state"))

        decision = IterationDecision(
            iteration=iteration,
            selected_as_best=selected,
            best_iteration=best_iteration,
            next_generator_backend=str(settings.get("generator_backend", "baseline")),
            next_diversification_strength=next_strength,
            rationale=_rationale(metrics, physical_summary, selected),
        )
        report_artifact = write_artifact(
            ctx,
            "experiment.iteration_report",
            f"artifacts/experiments/iter_{iteration:03d}/iteration_report.md",
            _render_report(decision, metrics, physical_summary, current_score, convergence_gate, convergence_summary),
            self.name,
        )
        config_artifact = write_artifact(
            ctx,
            "experiment.generation_config",
            f"artifacts/experiments/iter_{iteration:03d}/generation_config.json",
            json.dumps(
                {
                    "settings": settings,
                    "decision": decision.to_dict(),
                    "boltz_sampling_schedule": boltz_schedule,
                    "v_phi_status": v_phi_manifest,
                    "convergence_summary": convergence_summary,
                    "convergence_gate": convergence_gate,
                },
                ensure_ascii=False,
                indent=2,
            ),
            self.name,
        )
        decision_id = insert_decision(
            ctx.db_path,
            ctx.run_id,
            f"Iteration {iteration} proxy evaluation decision",
            report_artifact.path,
            [f"artifacts/experiments/iter_{iteration:03d}/metrics.json"],
        )

        updates = {
            "diversification_strength": next_strength,
            "last_iteration_flow_decision": convergence_gate.get("decision", "continue") if convergence_gate else "continue",
            "last_iteration_continue_reason": convergence_gate.get("continue_reason", "") if convergence_gate else "convergence gate artifact missing",
            "last_iteration_stop_reason": convergence_gate.get("stop_reason", "") if convergence_gate else "",
            **md_updates,
        }
        if bool(settings.get("resume_from_interrupted_iteration")) and int(settings.get("resume_iteration", 0) or 0) == iteration:
            updates["resume_from_interrupted_iteration"] = False
            updates["resume_completed_iteration"] = iteration
        if selected:
            updates["best_iteration"] = {"iteration": iteration, "proxy_score": current_score}
        ctx.update_run_settings(**updates)

        final_paths: list[str] = []
        if iteration >= total_iterations:
            final_paths = _write_final_selection(ctx, best_iteration, self.name)

        status = "succeeded"
        return StageResult(
            status=status,
            summary=f"Iteration {iteration}/{total_iterations} reviewed; best_iteration={best_iteration}.",
            created_artifacts=[report_artifact.path, config_artifact.path, *final_paths],
            messages=["Iteration decision is recorded."],
            next_actions=[_next_action_from_gate(convergence_gate)],
            metadata={
                "decision_id": decision_id,
                "iteration": iteration,
                "best_iteration": best_iteration,
                "selected_as_best": selected,
                "convergence_gate": convergence_gate,
            },
        )


def _load_physical_summary(ctx: RunContext, iteration: int) -> dict:
    path = ctx.run_dir / f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _run_md_traj_review_iteration(ctx: RunContext, agent_name: str, iteration: int, total_iterations: int, settings: dict) -> StageResult:
    """Record an iteration decision for historical MD review mode.

    Args:
        ctx: Active run context.
        agent_name: Producer agent name.
        iteration: Current iteration.
        total_iterations: Total iteration count.
        settings: Run settings.

    Returns:
        StageResult for review-mode iteration closure.
    """

    dataset = _load_run_json(ctx, f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json")
    adaptation = _load_run_json(ctx, f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json")
    adapter_summary = _load_run_json(ctx, f"artifacts/training/iter_{iteration:03d}/adapter_training_summary.json")
    v_phi_manifest = _load_run_json(ctx, f"artifacts/v_phi/iter_{iteration:03d}/v_phi_manifest.json")
    learning = _load_run_json(ctx, f"artifacts/learning/iter_{iteration:03d}/learning_update_manifest.json")
    closure = _safe_review_mode_closure(learning, adapter_summary, v_phi_manifest, settings)
    adapter_closure_eligible = _adapter_summary_closure_eligible(adapter_summary)
    adapter_blockers = adapter_summary.get("blockers") or adaptation.get("blockers") or []
    learning_evidence = learning.get("learning_evidence", {}) if isinstance(learning.get("learning_evidence"), dict) else {}
    learning_evidence_class = learning.get("learning_evidence_class") or learning_evidence.get("learning_evidence_class")
    closure_truth = closure_truthfulness(closure, learning_evidence)
    metrics = {
        "schema_version": "review-mode-metrics-v1",
        "iteration": iteration,
        "mode": "md_traj_review",
        "proxy_score": 1.0 if closure != "learning_not_closed" else 0.0,
        "diversity_score": None,
        "redundancy_rate": None,
        "invalid_file_count": 0,
        "historical_record_count": dataset.get("record_count", 0),
        "historical_train_count": dataset.get("train_count", 0),
        "learning_closure_status": closure,
        "learning_evidence_class": learning_evidence_class,
        "learning_closure_truthfulness": closure_truth,
        "adapter_closure_eligible": adapter_closure_eligible,
        "adapter_failure_blocker_count": len(adapter_blockers),
        "anti_overclaim": {
            "closed_by_adapter_claim_allowed": adapter_closure_eligible,
            "adapter_closure_claimed": closure == "closed_by_adapter",
            "adapter_overclaim_blocked": closure != "closed_by_adapter" and not adapter_closure_eligible,
        },
    }
    metrics_artifact = write_artifact(
        ctx,
        "evaluation.metrics",
        f"artifacts/experiments/iter_{iteration:03d}/metrics.json",
        json.dumps(metrics, ensure_ascii=False, indent=2),
        agent_name,
    )
    report_text = f"""# MD Trajectory Review Iteration {iteration}

- Mode: `md_traj_review`
- Historical dataset records: {dataset.get('record_count', 0)}
- Train / validation records: {dataset.get('train_count', 0)} / {dataset.get('validation_count', 0)}
- Label sources: {', '.join(dataset.get('label_sources', []))}
- Adapter status: `{adaptation.get('status', 'missing')}`
- Adapter checkpoint: `{adaptation.get('checkpoint_path')}`
- Adapter closure eligible: `{adapter_closure_eligible}`
- Adapter blockers: {', '.join(adapter_blockers or ['none'])}
- Adapter anti-overclaim: `{adapter_summary.get('anti_overclaim', {}).get('must_not_claim_closed_by_adapter', True)}`
- V_phi status: `{v_phi_manifest.get('status', 'missing')}`
- Learning closure status: `{closure}`
- Learning evidence class: `{learning_evidence_class or 'unknown'}`

This iteration reused historical MD trajectories only. It did not run new structure generation or new GROMACS simulation.

`closed_by_adapter` is reported only when `adapter_training_summary.json` is closure-eligible and checkpoint validation is valid.
"""
    report_artifact = write_artifact(
        ctx,
        "experiment.iteration_report",
        f"artifacts/experiments/iter_{iteration:03d}/iteration_report.md",
        report_text,
        agent_name,
    )
    config_artifact = write_artifact(
        ctx,
        "experiment.generation_config",
        f"artifacts/experiments/iter_{iteration:03d}/generation_config.json",
        json.dumps(
            {
                "settings": settings,
                "mode": "md_traj_review",
                "dataset": dataset,
                "boltz_adaptation": adaptation,
                "v_phi_status": v_phi_manifest,
                "learning_update": learning,
            },
            ensure_ascii=False,
            indent=2,
        ),
        agent_name,
    )
    decision_id = insert_decision(
        ctx.db_path,
        ctx.run_id,
        f"Historical MD review iteration {iteration}",
        report_artifact.path,
        [metrics_artifact.path],
    )
    ctx.update_run_settings(last_md_traj_review_iteration=iteration, learning_closure_status=closure)
    status = "succeeded" if closure != "learning_not_closed" else "needs_attention"
    return StageResult(
        status=status,
        summary=f"Historical MD review iteration {iteration}/{total_iterations} completed with closure={closure}.",
        created_artifacts=[metrics_artifact.path, report_artifact.path, config_artifact.path],
        messages=["Historical MD review iteration decision is recorded."],
        next_actions=["Use the learning update in the next normal active-learning continuation."],
        metadata={"decision_id": decision_id, "iteration": iteration, "learning_closure_status": closure},
    )


def _load_iteration_json(ctx: RunContext, iteration: int, filename: str) -> dict:
    """Load an iteration artifact JSON if present.

    Args:
        ctx: Active run context.
        iteration: Iteration number.
        filename: File name under the iteration experiment directory.

    Returns:
        Parsed JSON or empty dictionary.
    """

    return _load_run_json(ctx, f"artifacts/experiments/iter_{iteration:03d}/{filename}")


def _load_run_json(ctx: RunContext, relative_path: str) -> dict:
    """Load a run-relative JSON artifact if present.

    Args:
        ctx: Active run context.
        relative_path: Run-relative artifact path.

    Returns:
        Parsed JSON or empty dictionary.
    """

    path = ctx.run_dir / relative_path
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_review_mode_closure(learning: dict, adapter_summary: dict, v_phi_manifest: dict, settings: dict) -> str:
    """Return a non-overclaiming closure status for review-mode reports.

    Args:
        learning: Learning update manifest.
        adapter_summary: Adapter training summary.
        v_phi_manifest: V_phi manifest.
        settings: Current run settings.

    Returns:
        Safe closure status for metrics and iteration report.
    """

    requested = learning.get("learning_closure_status") or settings.get("learning_closure_status") or "learning_not_closed"
    evidence = learning.get("learning_evidence", {}) if isinstance(learning.get("learning_evidence"), dict) else {}
    evidence_class = learning.get("learning_evidence_class") or evidence.get("learning_evidence_class")
    if proxy_or_unavailable_learning(evidence_class) and requested in {"closed_by_adapter", "closed_by_v_phi", "policy_available"}:
        return "learning_not_closed"
    if requested == "closed_by_adapter" and not _adapter_summary_closure_eligible(adapter_summary):
        return "learning_not_closed"
    if requested == "closed_by_v_phi" and not (v_phi_manifest.get("status") == "trained_and_available" and v_phi_manifest.get("model_path")):
        return "learning_not_closed"
    if requested == "policy_available":
        rerank_policy = learning.get("rerank_policy") or {}
        if not (
            learning.get("rerank_policy_status") == "policy_available"
            or rerank_policy.get("rerank_policy_status") == "policy_available"
        ):
            return "learning_not_closed"
    return requested


def _adapter_summary_closure_eligible(adapter_summary: dict) -> bool:
    """Return whether adapter summary permits `closed_by_adapter`.

    Args:
        adapter_summary: Adapter training summary payload.

    Returns:
        True when adapter closure is validated and not blocked.
    """

    validation = adapter_summary.get("validation", {})
    checkpoint_validation = validation.get("checkpoint_validation", {})
    failure = adapter_summary.get("failure_diagnostics", {})
    return bool(
        adapter_summary.get("closure_eligible")
        and checkpoint_validation.get("valid")
        and not failure.get("closure_blocked")
    )


def _combined_score(metrics: dict, physical_summary: dict) -> float:
    proxy = float(metrics.get("proxy_score", 0.0))
    if not physical_summary:
        return proxy
    stable_fraction = float(physical_summary.get("stable_fraction", 0.0))
    confidence = float(physical_summary.get("mean_confidence", 0.0))
    return round(max(0.0, min(1.0, 0.70 * proxy + 0.20 * stable_fraction + 0.10 * confidence)), 4)


def _next_strength(current: float, metrics: dict, physical_summary: dict) -> float:
    if int(metrics.get("invalid_file_count", 0)) > 0:
        return round(max(0.25, current * 0.75), 3)
    if physical_summary and float(physical_summary.get("stable_fraction", 1.0)) < 0.35:
        return round(max(0.25, current * 0.85), 3)
    if float(metrics.get("redundancy_rate", 0.0)) > 0.25 or float(metrics.get("diversity_score", 0.0)) < 0.2:
        return round(min(2.0, current * 1.25), 3)
    return round(current, 3)


def _next_md_settings(settings: dict, physical_summary: dict, planned_phase_state: dict | None = None) -> dict:
    """Build next-iteration MD updates without overwriting planned phase controls.

    Args:
        settings: Current run settings.
        physical_summary: Physical label summary for the current iteration.
        planned_phase_state: Optional phase state planned by StrategyRevisionAgent.

    Returns:
        Run-settings updates filtered so planned phase/schedule keys remain authoritative.
    """

    if not physical_summary:
        return {}
    updates: dict = {}
    protected_keys = _planned_phase_protected_keys(settings, planned_phase_state)
    current_ps = float(settings.get("md_production_ps", 10000.0))
    confidence = float(physical_summary.get("mean_confidence", 0.0))
    stable_fraction = float(physical_summary.get("stable_fraction", 0.0))
    preflight_rejected = int(physical_summary.get("preflight_rejected_count", 0))
    current_replicates = int(settings.get("md_replicates_per_candidate", 2))
    if preflight_rejected > 0:
        updates["md_em_steps"] = int(max(int(settings.get("md_em_steps", 1000)), 1000))
        updates["md_nvt_ps"] = round(max(float(settings.get("md_nvt_ps", 100.0)), 100.0), 3)
        updates["md_npt_ps"] = round(max(float(settings.get("md_npt_ps", 100.0)), 100.0), 3)
        updates["md_production_ps"] = round(max(current_ps, 10000.0), 3)
        updates["md_replicates_per_candidate"] = max(current_replicates, 2)
        return {key: value for key, value in updates.items() if key not in protected_keys}
    if confidence < 0.35 and stable_fraction >= 0.5:
        updates["md_production_ps"] = round(min(20000.0, max(current_ps, 10000.0) * 1.25), 3)
    elif stable_fraction < 0.25:
        updates["md_em_steps"] = int(max(int(settings.get("md_em_steps", 1000)), 1000))
        updates["md_nvt_ps"] = round(max(float(settings.get("md_nvt_ps", 100.0)), 100.0), 3)
        updates["md_npt_ps"] = round(max(float(settings.get("md_npt_ps", 100.0)), 100.0), 3)
        updates["md_production_ps"] = round(max(current_ps, 10000.0), 3)
        updates["md_replicates_per_candidate"] = max(current_replicates, 2)
    elif stable_fraction >= 0.75 and confidence >= 0.4:
        updates["target_conformers_per_problem"] = int(min(10, max(4, int(settings.get("target_conformers_per_problem", 4) or 4))))
        updates["md_replicates_per_candidate"] = max(current_replicates, 2)
        updates["boltz_diffusion_samples"] = int(min(int(settings.get("boltz_max_diffusion_samples", 4) or 4), max(2, int(settings.get("boltz_diffusion_samples", 1) or 1))))
        updates["boltz_sampling_steps"] = int(min(int(settings.get("boltz_max_sampling_steps", 400) or 400), max(200, int(settings.get("boltz_sampling_steps", 200) or 200))))
    return {key: value for key, value in updates.items() if key not in protected_keys}


def _planned_phase_protected_keys(settings: dict, planned_phase_state: dict | None) -> set[str]:
    """Return settings keys owned by a planned phase/schedule.

    Args:
        settings: Current run settings.
        planned_phase_state: Optional phase-state payload.

    Returns:
        Keys that heuristic iteration updates must not overwrite.
    """

    protected: set[str] = set()
    current_iteration = int(settings.get("current_iteration", 0) or 0)
    phase_state = planned_phase_state if isinstance(planned_phase_state, dict) else {}
    phase_iteration = int(phase_state.get("iteration", settings.get("planned_phase_iteration", 0)) or 0) if phase_state else 0
    if phase_state and (not phase_iteration or not current_iteration or phase_iteration in {current_iteration, current_iteration + 1}):
        protected.update((phase_state.get("settings_update") or {}).keys())
    planned_schedule = settings.get("planned_boltz_sampling_schedule")
    if isinstance(planned_schedule, dict):
        schedule_iteration = int(planned_schedule.get("iteration", 0) or 0)
        if not schedule_iteration or not current_iteration or schedule_iteration in {current_iteration, current_iteration + 1}:
            protected.update((planned_schedule.get("settings_update") or {}).keys())
            nested_phase = planned_schedule.get("phase_state")
            if isinstance(nested_phase, dict):
                protected.update((nested_phase.get("settings_update") or {}).keys())
    return protected


def _rationale(metrics: dict, physical_summary: dict, selected: bool) -> str:
    if int(metrics.get("invalid_file_count", 0)) > 0:
        return "Invalid structures were observed, so the next iteration should reduce diversification strength."
    if physical_summary and int(physical_summary.get("preflight_rejected_count", 0)) > 0:
        return "MD preflight rejected oversized or resource-unsafe structures, so the next iteration should reduce diversification and avoid allocating MD to those candidates."
    if physical_summary and float(physical_summary.get("stable_fraction", 1.0)) < 0.35:
        return "MD-derived labels indicate low relaxation stability, so the next iteration should reduce diversification and strengthen relaxation protocol."
    if physical_summary and float(physical_summary.get("mean_confidence", 0.0)) < 0.35:
        return "MD-derived labels are low-confidence, so the next iteration should increase production length when the budget allows."
    if float(metrics.get("redundancy_rate", 0.0)) > 0.25:
        return "Conformers are redundant, so the next iteration should increase diversification."
    if selected:
        return "This iteration has the best proxy score observed so far."
    return "A previous iteration has a better proxy score."


def _render_report(
    decision: IterationDecision,
    metrics: dict,
    physical_summary: dict,
    combined_score: float,
    convergence_gate: dict | None = None,
    convergence_summary: dict | None = None,
) -> str:
    """Render the iteration report with convergence-gate reasons.

    Args:
        decision: Iteration decision payload.
        metrics: Evaluation metrics.
        physical_summary: Physical-label summary.
        combined_score: Proxy and physical combined score.
        convergence_gate: Optional convergence-gate payload.
        convergence_summary: Optional convergence summary with information gain.

    Returns:
        Markdown iteration report.
    """

    convergence_gate = convergence_gate or {}
    convergence_summary = convergence_summary or {}
    flow_decision = convergence_gate.get("decision", "continue")
    continue_reason = convergence_gate.get("continue_reason") or "convergence gate artifact missing or not yet evaluated"
    stop_reason = convergence_gate.get("stop_reason") or "n/a"
    information_gain = convergence_summary.get("information_gain", {})
    latest_gain = information_gain.get("latest", {}) if isinstance(information_gain, dict) else {}
    if not isinstance(latest_gain, dict):
        latest_gain = {}
    return f"""# Iteration {decision.iteration} Report

- Selected as best: `{decision.selected_as_best}`
- Best iteration: `{decision.best_iteration}`
- Next backend: `{decision.next_generator_backend}`
- Next diversification strength: `{decision.next_diversification_strength}`
- Convergence gate decision: `{flow_decision}`
- Continue reason: {continue_reason if flow_decision != "stop" else "n/a"}
- Stop reason: {stop_reason if flow_decision == "stop" else "n/a"}
- Proxy score: {metrics.get("proxy_score")}
- Combined proxy + physical score: {combined_score}
- Invalid file count: {metrics.get("invalid_file_count")}
- Diversity score: {metrics.get("diversity_score")}
- Redundancy rate: {metrics.get("redundancy_rate")}
- Physical label count: {physical_summary.get("label_count", 0)}
- Physical stable fraction: {physical_summary.get("stable_fraction", "n/a")}
- Physical mean confidence: {physical_summary.get("mean_confidence", "n/a")}
- MD preflight rejected count: {physical_summary.get("preflight_rejected_count", 0)}

## Information Gain

- Primary class: `{latest_gain.get("primary_class", "n/a")}`
- Gain sources: `{latest_gain.get("gain_sources", [])}`
- Repeated sampling / no new evidence: `{latest_gain.get("repeated_sampling", "n/a")}`
- Interpretation: {latest_gain.get("interpretation", "Convergence summary not attached to this report.")}

## Rationale

{decision.rationale}

## Reminder

This proxy score is not an official competition score and does not use hidden GT structures.
"""


def _next_action_from_gate(convergence_gate: dict | None) -> str:
    """Return next workflow action from the convergence gate.

    Args:
        convergence_gate: Convergence-gate payload.

    Returns:
        User-facing next-action string.
    """

    if convergence_gate and convergence_gate.get("decision") == "stop":
        return "Convergence gate passed; proceed to final review and submission packaging."
    if convergence_gate:
        return f"Continue active-learning iteration: {convergence_gate.get('continue_reason', 'gate did not pass')}"
    return "Run another generation/evaluation iteration or final review after convergence gate is available."


def _write_final_selection(ctx: RunContext, best_iteration: int, producer: str) -> list[str]:
    manifest_path = ctx.run_dir / f"artifacts/experiments/iter_{best_iteration:03d}/structure_manifest.json"
    metrics_path = ctx.run_dir / f"artifacts/experiments/iter_{best_iteration:03d}/metrics.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing best manifest: {manifest_path}")
    selected_manifest, selection_report = _select_score_aligned_manifest(ctx, manifest_path, producer)
    metrics = metrics_path.read_text(encoding="utf-8") if metrics_path.exists() else "{}"
    final_manifest = write_artifact(
        ctx,
        "structure.final_manifest",
        "artifacts/structures/final/structure_manifest.json",
        json.dumps(selected_manifest.to_dict(), ensure_ascii=False, indent=2),
        producer,
    )
    compatibility_manifest = write_artifact(
        ctx,
        "structure.manifest",
        "artifacts/structures/structure_manifest.json",
        json.dumps(selected_manifest.to_dict(), ensure_ascii=False, indent=2),
        producer,
    )
    final_metrics = write_artifact(
        ctx,
        "evaluation.final_metrics",
        "artifacts/evaluation/final_metrics.json",
        metrics,
        producer,
    )
    selection_artifact = write_artifact(
        ctx,
        "structure.final_selection_report",
        "artifacts/structures/final/selection_report.md",
        selection_report,
        producer,
    )
    return [final_manifest.path, compatibility_manifest.path, final_metrics.path, selection_artifact.path]


def _select_score_aligned_manifest(ctx: RunContext, manifest_path, producer: str) -> tuple[StructureManifest, str]:
    """Select a fold-preserving final manifest for coverage/precision balance.

    Args:
        ctx: Active run context.
        manifest_path: Candidate manifest path for the best iteration.
        producer: Stage name writing the final selection.

    Returns:
        A selected StructureManifest and markdown selection report.
    """

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = [StructureRecord(**record) for record in payload.get("records", [])]
    by_problem: dict[str, list[StructureRecord]] = {}
    for record in records:
        by_problem.setdefault(record.problem_id, []).append(record)
    iteration = int(manifest_path.parent.name.removeprefix("iter_"))
    physical_labels = _load_physical_labels(ctx, iteration)
    conformation = load_conformation_evidence(ctx.run_dir, iteration)
    conformation_by_candidate = conformation.get("by_candidate", {})
    conformation_problem_summaries = {item.get("problem_id"): item for item in conformation.get("problem_summaries", [])}

    selected: list[StructureRecord] = []
    lines = [
        "# Final Structure Selection",
        "",
        "Selection policy: state-aware cluster/FEL-balanced fold-preserving diversity.",
        "",
        "The official score balances coverage and precision, so this selector",
        "keeps one representative per conformation state when possible,",
        "retains additional valid conformers only when evidence is incomplete,",
        "and prefers states that are both MD-stable and close to the FEL proxy minimum. No hidden",
        "GT structures are used.",
        "",
    ]
    for problem_id, candidates in sorted(by_problem.items()):
        ranked = _rank_problem_candidates(ctx, candidates, physical_labels, conformation_by_candidate)
        chosen = _choose_final_candidates(problem_id, ranked, conformation_problem_summaries.get(problem_id, {}))
        chosen.sort(key=lambda record: record.conformer_id)
        selected.extend(chosen)
        lines.extend(
            [
                f"## Problem `{problem_id}`",
                "",
                f"- Candidate count: {len(candidates)}",
                f"- Selected count: {len(chosen)}",
                f"- Recommended conformer count: {conformation_problem_summaries.get(problem_id, {}).get('recommended_conformer_count', len(chosen))}",
                "",
            ]
        )
        for item in ranked:
            marker = "selected" if item["record"] in chosen else "rejected"
            lines.append(
                "- "
                f"`conf{item['record'].conformer_id}`: {marker}; "
                f"score={item['score']:.4f}; anchor_ca_rmsd={item['anchor_rmsd']}; "
                f"valid={item['valid']}; precision_risk={item.get('precision_risk', False)}; reason={item['reason']}"
            )
        lines.append("")

    manifest = StructureManifest(
        schema_version="structure-manifest-v1",
        run_id=str(payload.get("run_id", ctx.run_id)),
        records=selected,
    )
    return manifest, "\n".join(lines) + "\n"


def _rank_problem_candidates(ctx: RunContext, records: list[StructureRecord], physical_labels: dict[str, dict], conformation: dict[str, dict]) -> list[dict]:
    """Rank candidates for one problem with fold-preserving diversity.

    Args:
        ctx: Active run context.
        records: Candidate records for one problem.
        physical_labels: MD/physical labels keyed by candidate ID.

    Returns:
        List of ranking dictionaries sorted from best to worst.
    """

    valid_items = []
    fallback_items = []
    for record in sorted(records, key=lambda item: item.conformer_id):
        path = ctx.run_dir / record.cif_path
        validation = validate_cif(path, record.sequence_length)
        ca_coords = _ca_coords(path) if validation.valid else []
        item = {"record": record, "valid": validation.valid, "errors": validation.errors, "coords": ca_coords}
        if validation.valid and ca_coords:
            valid_items.append(item)
        else:
            fallback_items.append(item)
    if not valid_items:
        return [
            {
                "record": item["record"],
                "score": 0.0,
                "anchor_rmsd": "n/a",
                "valid": False,
                "reason": "; ".join(item["errors"] or ["invalid structure"]),
            }
            for item in fallback_items
        ]

    anchor = valid_items[0]["coords"]
    ranked: list[dict] = []
    for item in valid_items:
        rmsd = _ca_rmsd(anchor, item["coords"])
        candidate_id = _candidate_id(item["record"])
        physical_label = physical_labels.get(candidate_id, {})
        conformation_item = conformation.get(candidate_id, {})
        label_values = physical_label.get("labels", {})
        quality = physical_label.get("quality", {})
        md_stable = bool(label_values.get("stable_after_relaxation"))
        md_confidence = float(quality.get("confidence", 0.0) or 0.0)
        state_occupancy = float(conformation_item.get("state_occupancy", 0.0) or 0.0)
        delta_g_proxy = float(conformation_item.get("delta_g_proxy", 0.0) or 0.0)
        state_representative = conformation_item.get("selection_role") == "state_representative"
        low_support_state = bool(conformation_item.get("low_support_state", False))
        diversity_score = _moderate_diversity_score(rmsd)
        compactness_score = 1.0 - _compactness_outlier_penalty(item["coords"])
        clash_score = 1.0 - _ca_clash_proxy(item["coords"])
        anchor_bonus = 0.08 if item is valid_items[0] else 0.0
        md_bonus = 0.18 * md_confidence if md_stable else 0.04 * md_confidence
        state_bonus = 0.1 if state_representative else 0.0
        support_bonus = 0.05 * min(1.0, state_occupancy + max(0.0, 1.0 - delta_g_proxy / 4.0))
        low_support_penalty = 0.08 if low_support_state else 0.0
        score = max(
            0.0,
            min(1.0, 0.44 * diversity_score + 0.22 * compactness_score + 0.18 * clash_score + anchor_bonus + md_bonus + state_bonus + support_bonus - low_support_penalty),
        )
        ranked.append(
            {
                "record": item["record"],
                "score": score,
                "anchor_rmsd": round(rmsd, 4),
                "valid": True,
                "precision_risk": rmsd > 18.0 or low_support_state,
                "state_representative": state_representative,
                "state_occupancy": round(state_occupancy, 4),
                "delta_g_proxy": round(delta_g_proxy, 4),
                "low_support_state": low_support_state,
                "reason": _selection_reason(rmsd, score, md_stable, md_confidence, state_representative, low_support_state),
            }
        )
    for item in fallback_items:
        ranked.append(
            {
                "record": item["record"],
                "score": 0.0,
                "anchor_rmsd": "n/a",
                "valid": False,
                "precision_risk": True,
                "reason": "; ".join(item["errors"] or ["invalid structure"]),
            }
        )
    ranked.sort(key=lambda item: (item["valid"], item["score"], -item["record"].conformer_id), reverse=True)
    return ranked


def _choose_final_candidates(problem_id: str, ranked: list[dict], problem_summary: dict) -> list[StructureRecord]:
    """Choose final problem-level conformers from ranked state evidence.

    Args:
        problem_id: Problem identifier.
        ranked: Ranked candidate entries.
        problem_summary: Conformation problem summary.

    Returns:
        Selected structure records.
    """

    valid_ranked = [item for item in ranked if item.get("valid")]
    if not valid_ranked:
        return [ranked[0]["record"]] if ranked else []

    representatives = [item for item in valid_ranked if item.get("state_representative")]
    if not representatives:
        representatives = valid_ranked[:1]
    target_count = int(problem_summary.get("recommended_conformer_count", len(representatives)) or len(representatives))
    if len(valid_ranked) > 1:
        target_count = max(2, target_count)
    target_count = min(10, max(1, target_count))

    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    for item in sorted(representatives, key=lambda entry: (-entry["score"], entry["record"].conformer_id)):
        candidate_id = _candidate_id(item["record"])
        if candidate_id in chosen_ids:
            continue
        chosen.append(item)
        chosen_ids.add(candidate_id)
    for item in valid_ranked:
        if len(chosen) >= target_count:
            break
        candidate_id = _candidate_id(item["record"])
        if candidate_id in chosen_ids:
            continue
        if item.get("low_support_state") and len(valid_ranked) > target_count:
            continue
        chosen.append(item)
        chosen_ids.add(candidate_id)
    if len(chosen) < target_count:
        for item in valid_ranked:
            candidate_id = _candidate_id(item["record"])
            if candidate_id in chosen_ids:
                continue
            chosen.append(item)
            chosen_ids.add(candidate_id)
            if len(chosen) >= target_count:
                break
    chosen.sort(key=lambda item: (-item["score"], item["record"].conformer_id))
    return [item["record"] for item in chosen]


def _load_physical_labels(ctx: RunContext, iteration: int) -> dict[str, dict]:
    """Load physical labels for one iteration.

    Args:
        ctx: Active run context.
        iteration: Iteration number.

    Returns:
        Candidate-to-label map.
    """

    path = ctx.run_dir / f"artifacts/physical_labels/iter_{iteration:03d}/physical_labels.jsonl"
    if not path.exists():
        return {}
    labels: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        labels[str(payload.get("candidate_id"))] = payload
    return labels


def _candidate_id(record: StructureRecord) -> str:
    """Build a physical-label candidate ID from a structure record.

    Args:
        record: Structure manifest record.

    Returns:
        Candidate ID used by MD and physical-label artifacts.
    """

    return f"{record.problem_id}_iter{record.iteration:03d}_conf{record.conformer_id:02d}"


def _ca_coords(path) -> list[tuple[float, float, float]]:
    """Read CA coordinates from a structure file.

    Args:
        path: mmCIF path.

    Returns:
        CA coordinate tuples.
    """

    return [(atom.x, atom.y, atom.z) for atom in parse_mmcif_atoms(path) if atom.atom_name == "CA"]


def _ca_rmsd(a: list[tuple[float, float, float]], b: list[tuple[float, float, float]]) -> float:
    """Compute paired CA RMSD after rigid-body alignment.

    Args:
        a: First coordinate list.
        b: Second coordinate list.

    Returns:
        RMSD over paired coordinates, or a large penalty for incompatible lists.
    """

    if len(a) != len(b) or not a:
        return 999.0
    try:
        import numpy as np

        left = np.asarray(a, dtype=float)
        right = np.asarray(b, dtype=float)
        left_centered = left - left.mean(axis=0)
        right_centered = right - right.mean(axis=0)
        covariance = left_centered.T @ right_centered
        left_svd, _, right_svd_t = np.linalg.svd(covariance)
        correction = np.eye(3)
        correction[-1, -1] = np.sign(np.linalg.det(left_svd @ right_svd_t)) or 1.0
        rotation = left_svd @ correction @ right_svd_t
        diff = left_centered @ rotation - right_centered
        return float(np.sqrt((diff * diff).sum() / len(left)))
    except Exception:
        total = 0.0
        center_a = _centroid(a)
        center_b = _centroid(b)
        for ca, cb in zip(a, b):
            dx = (ca[0] - center_a[0]) - (cb[0] - center_b[0])
            dy = (ca[1] - center_a[1]) - (cb[1] - center_b[1])
            dz = (ca[2] - center_a[2]) - (cb[2] - center_b[2])
            total += dx * dx + dy * dy + dz * dz
        return math.sqrt(total / len(a))


def _centroid(coords: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Compute the centroid of coordinate tuples.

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


def _moderate_diversity_score(rmsd: float) -> float:
    """Score anchor RMSD with a moderate-diversity target window.

    Args:
        rmsd: CA RMSD relative to the first valid conformer.

    Returns:
        Score in [0, 1].
    """

    if rmsd < 0.5:
        return 0.45 + 0.4 * (rmsd / 0.5)
    if rmsd <= 6.0:
        return 1.0
    if rmsd <= 10.0:
        return max(0.2, 1.0 - ((rmsd - 6.0) / 4.0) * 0.8)
    return 0.05


def _compactness_outlier_penalty(coords: list[tuple[float, float, float]]) -> float:
    """Estimate compactness outlier risk from radius of gyration.

    Args:
        coords: CA coordinates.

    Returns:
        Penalty in [0, 1].
    """

    if not coords:
        return 1.0
    cx = sum(coord[0] for coord in coords) / len(coords)
    cy = sum(coord[1] for coord in coords) / len(coords)
    cz = sum(coord[2] for coord in coords) / len(coords)
    rg = math.sqrt(sum((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 for x, y, z in coords) / len(coords))
    expected = max(1.0, 2.2 * (len(coords) ** (1.0 / 3.0)))
    ratio = rg / expected
    if 0.6 <= ratio <= 1.8:
        return 0.0
    return min(1.0, abs(ratio - 1.2) / 2.0)


def _ca_clash_proxy(coords: list[tuple[float, float, float]]) -> float:
    """Estimate CA clash risk for a candidate.

    Args:
        coords: CA coordinates.

    Returns:
        Clash proxy in [0, 1].
    """

    if len(coords) < 3:
        return 1.0
    clashes = 0
    possible = 0
    for i, coord_i in enumerate(coords):
        for j in range(i + 2, len(coords)):
            coord_j = coords[j]
            possible += 1
            distance = math.sqrt(
                (coord_i[0] - coord_j[0]) ** 2
                + (coord_i[1] - coord_j[1]) ** 2
                + (coord_i[2] - coord_j[2]) ** 2
            )
            if distance < 2.0:
                clashes += 1
    return clashes / max(1, possible)


def _selection_reason(rmsd: float, score: float, md_stable: bool = False, md_confidence: float = 0.0, state_representative: bool = False, low_support_state: bool = False) -> str:
    """Render a compact selection rationale.

    Args:
        rmsd: Anchor RMSD.
        score: Final selector score.
        md_stable: Whether MD labels marked the candidate stable.
        md_confidence: MD label confidence.

    Returns:
        Human-readable reason.
    """

    md_note = f"; MD-stable confidence={md_confidence:.2f}" if md_stable else ""
    state_note = "; state representative" if state_representative else ""
    support_note = "; low-support state" if low_support_state else ""
    if rmsd > 18.0:
        return "precision-risk state" + md_note + state_note + support_note
    if rmsd < 0.5:
        return "near-anchor representative" + md_note + state_note + support_note
    if score >= 0.75:
        return "moderate fold-preserving diversity" + md_note + state_note + support_note
    return "lower-ranked physical plausibility/diversity balance" + md_note + state_note + support_note
