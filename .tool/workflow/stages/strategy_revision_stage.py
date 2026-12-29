from __future__ import annotations

import json

from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.db import insert_decision
from project_tool.runtime.core.run_context import RunContext
from project_tool.structure.boltz_schedule import build_boltz_sampling_schedule
from project_tool.structure.boltz_schedule import render_phase_state_report
from project_tool.structure.boltz_schedule import render_target_manifold_regions_report
from project_tool.training.boltz_adapter import inspect_boltz_checkpoint_usage
from project_tool.training.boltz_adapter import validate_adapter_checkpoint
from project_tool.workflow.base import StageResult, WorkflowStage


class StrategyRevisionStage(WorkflowStage):
    """Revise the research strategy from metrics, dataset, adaptation, and MD labels."""

    name = "StrategyRevisionAgent"
    stage_name = "StrategyRevisionStage"
    next_agent = "IterationAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Write an iteration-specific strategy revision artifact."""

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        metrics = _read_json(ctx.run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json", {})
        dataset = _read_json(ctx.run_dir / f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json", {})
        adaptation = _read_json(ctx.run_dir / f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json", {})
        physical = _read_json(ctx.run_dir / f"artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json", {})
        v_phi = _read_json(ctx.run_dir / f"artifacts/v_phi/iter_{iteration:03d}/v_phi_manifest.json", {})
        convergence = _read_json(ctx.run_dir / f"artifacts/convergence/iter_{iteration:03d}/convergence_summary.json", {})
        next_boltz_schedule = build_boltz_sampling_schedule(ctx.run_dir, iteration + 1, settings, evidence_iteration=iteration)
        revision = _build_revision(ctx, iteration, settings, metrics, dataset, adaptation, physical, v_phi, convergence, next_boltz_schedule)
        next_iteration = iteration + 1
        phase_state = next_boltz_schedule.get("phase_state", {})
        generation_targets = next_boltz_schedule.get("generation_targets", {})
        loss_weight_schedule = next_boltz_schedule.get("loss_weight_schedule", {})
        target_manifold_regions = next_boltz_schedule.get("target_manifold_regions", {})
        phase_decision_artifact = write_artifact(
            ctx,
            "planning.phase_decision",
            f"artifacts/planning/phase_decision_iter_{next_iteration:03d}.json",
            json.dumps(phase_state, ensure_ascii=False, indent=2),
            self.name,
        )
        phase_decision_report_artifact = write_artifact(
            ctx,
            "planning.phase_decision_report",
            f"artifacts/planning/phase_decision_iter_{next_iteration:03d}.md",
            revision["phase_decision_md"],
            self.name,
        )
        generation_targets_artifact = write_artifact(
            ctx,
            "planning.generation_targets",
            f"artifacts/planning/generation_targets_iter_{next_iteration:03d}.json",
            json.dumps(generation_targets, ensure_ascii=False, indent=2),
            self.name,
        )
        loss_weight_schedule_artifact = write_artifact(
            ctx,
            "planning.loss_weight_schedule",
            f"artifacts/planning/loss_weight_schedule_iter_{next_iteration:03d}.json",
            json.dumps(loss_weight_schedule, ensure_ascii=False, indent=2),
            self.name,
        )
        target_manifold_regions_artifact = write_artifact(
            ctx,
            "planning.target_manifold_regions",
            f"artifacts/planning/target_manifold_regions_iter_{next_iteration:03d}.json",
            json.dumps(target_manifold_regions, ensure_ascii=False, indent=2),
            self.name,
        )
        target_manifold_regions_report_artifact = write_artifact(
            ctx,
            "planning.target_manifold_regions_report",
            f"artifacts/planning/target_manifold_regions_iter_{next_iteration:03d}.md",
            render_target_manifold_regions_report(target_manifold_regions),
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "planning.strategy_revision",
            f"artifacts/planning/strategy_revision_iter_{iteration:03d}.md",
            revision["revision_md"],
            self.name,
        )
        json_artifact = write_artifact(
            ctx,
            "planning.strategy_revision_json",
            f"artifacts/planning/strategy_revision_iter_{iteration:03d}.json",
            json.dumps(revision, ensure_ascii=False, indent=2),
            self.name,
        )
        decision_id = insert_decision(
            ctx.db_path,
            ctx.run_id,
            f"Strategy revision iteration {iteration}",
            report_artifact.path,
            [
                f"artifacts/experiments/iter_{iteration:03d}/metrics.json",
                f"artifacts/training/iter_{iteration:03d}/dataset_manifest.json",
                f"artifacts/training/iter_{iteration:03d}/boltz_adaptation_manifest.json",
            ],
        )
        settings_update_payload = {
            **revision["settings_update"],
            **phase_state.get("settings_update", {}),
            "planned_boltz_sampling_schedule": next_boltz_schedule,
            "planned_phase_state": phase_state,
            "planned_generation_targets": generation_targets,
            "planned_loss_weight_schedule": loss_weight_schedule,
            "planned_target_manifold_regions": target_manifold_regions,
            "planned_phase_decision_path": phase_decision_artifact.path,
            "planned_phase_decision_report_path": phase_decision_report_artifact.path,
            "planned_generation_targets_path": generation_targets_artifact.path,
            "planned_loss_weight_schedule_path": loss_weight_schedule_artifact.path,
            "planned_target_manifold_regions_path": target_manifold_regions_artifact.path,
            "planned_target_manifold_regions_report_path": target_manifold_regions_report_artifact.path,
        }
        ctx.update_run_settings(**settings_update_payload)
        return StageResult(
            status="succeeded",
            summary=f"Strategy revision recorded for iteration {iteration}.",
            created_artifacts=[
                phase_decision_artifact.path,
                phase_decision_report_artifact.path,
                generation_targets_artifact.path,
                loss_weight_schedule_artifact.path,
                target_manifold_regions_artifact.path,
                target_manifold_regions_report_artifact.path,
                report_artifact.path,
                json_artifact.path,
            ],
            messages=["Strategy revision is ready for iteration decision."],
            next_actions=["Run IterationAgent."],
            metadata={"iteration": iteration, "decision_id": decision_id, "settings_update": revision["settings_update"]},
        )


def _build_revision(ctx: RunContext, iteration: int, settings: dict, metrics: dict, dataset: dict, adaptation: dict, physical: dict, v_phi: dict, convergence: dict, next_boltz_schedule: dict) -> dict:
    """Build deterministic strategy revision content.

    Args:
        ctx: Active run context used for checkpoint path validation.
        iteration: Current iteration.
        settings: Run settings.
        metrics: Evaluation metrics.
        dataset: Dataset manifest.
        adaptation: Boltz adaptation manifest.
        physical: Physical label summary.
        v_phi: V_phi manifest.
        convergence: Convergence summary.
        next_boltz_schedule: Proposed schedule for the next generation iteration.

    Returns:
        Strategy revision payload.
    """

    current_strength = float(settings.get("diversification_strength", 1.0))
    diversity = float(metrics.get("diversity_score", 0.0) or 0.0)
    invalid = int(metrics.get("invalid_file_count", 0) or 0)
    stable_fraction = float(physical.get("stable_fraction", 0.0) or 0.0) if physical else None
    adaptation_status = adaptation.get("status", "missing")
    if invalid > 0:
        next_strength = max(0.25, current_strength * 0.75)
        policy = "reduce invalid generation risk"
    elif stable_fraction is not None and stable_fraction < 0.35:
        next_strength = max(0.25, current_strength * 0.85)
        policy = "prefer conservative candidates for MD stability"
    elif diversity < 0.2:
        next_strength = min(2.0, current_strength * 1.2)
        policy = "increase conformational search diversity"
    else:
        next_strength = current_strength
        policy = "continue current candidate policy"
    phase_state = next_boltz_schedule.get("phase_state", {})
    phase_settings_update = phase_state.get("settings_update", {}) if isinstance(phase_state, dict) else {}
    generation_targets = next_boltz_schedule.get("generation_targets", {})
    loss_weight_schedule = next_boltz_schedule.get("loss_weight_schedule", {})
    target_manifold_regions = next_boltz_schedule.get("target_manifold_regions", {})
    information_gain = convergence.get("information_gain", {}) if isinstance(convergence.get("information_gain"), dict) else {}
    latest_gain = information_gain.get("latest", {}) if isinstance(information_gain.get("latest"), dict) else {}
    phase_decision_md = render_phase_state_report(phase_state) if phase_state else "# Phase Decision\n\n- Phase: `n/a`\n"
    settings_update = {
        "diversification_strength": round(next_strength, 3),
        "last_strategy_revision_iteration": iteration,
        "last_adaptation_status": adaptation_status,
        "last_information_gain_class": latest_gain.get("primary_class"),
        "last_information_gain_sources": latest_gain.get("gain_sources", []),
        "last_information_gain_repeated_sampling": latest_gain.get("repeated_sampling"),
        "planned_boltz_sampling_schedule": next_boltz_schedule,
        **next_boltz_schedule.get("settings_update", {}),
        **phase_settings_update,
    }
    if adaptation.get("status") == "succeeded" and adaptation.get("checkpoint_path"):
        checkpoint_validation = validate_adapter_checkpoint(
            adaptation.get("checkpoint_path"),
            expected_sha256=adaptation.get("checkpoint_sha256"),
            run_dir=ctx.run_dir,
        )
        settings_update["last_boltz_adapter_checkpoint_validation"] = checkpoint_validation
        if checkpoint_validation.get("valid"):
            checkpoint_path = checkpoint_validation.get("run_relative_path") or checkpoint_validation.get("resolved_path")
            checkpoint_usage = inspect_boltz_checkpoint_usage(
                checkpoint_path,
                expected_sha256=checkpoint_validation.get("sha256"),
                run_dir=ctx.run_dir,
            )
            settings_update["boltz_adapter_checkpoint_path"] = checkpoint_path
            settings_update["boltz_adapter_checkpoint_sha256"] = checkpoint_validation.get("sha256")
            settings_update["last_boltz_adapter_sha256"] = checkpoint_validation.get("sha256")
            settings_update["boltz_local_adapter_policy_path"] = checkpoint_path if checkpoint_usage.get("workflow_local_adapter_checkpoint") else None
            settings_update["boltz_local_adapter_policy_sha256"] = checkpoint_validation.get("sha256") if checkpoint_usage.get("workflow_local_adapter_checkpoint") else None
            settings_update["boltz_checkpoint_path"] = checkpoint_path if checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed") else None
            settings_update["boltz_checkpoint_sha256"] = checkpoint_validation.get("sha256") if checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed") else None
            settings_update["boltz_predict_checkpoint_arg_allowed"] = checkpoint_usage.get("boltz_predict_checkpoint_arg_allowed")
            settings_update["boltz_adapter_direct_predict_compatible"] = checkpoint_usage.get("direct_boltz_predict_checkpoint_compatible")
            settings_update["boltz_adapter_native_checkpoint"] = checkpoint_usage.get("native_boltz_checkpoint")
    if v_phi.get("status") == "trained_and_available" and v_phi.get("model_path"):
        settings_update["v_phi_model_path"] = v_phi.get("model_path")
        settings_update["v_phi_model_sha256"] = v_phi.get("model_sha256")
    revision_md = f"""# Strategy Revision Iteration {iteration}

## Evidence Read

- Proxy score: {metrics.get("proxy_score")}
- Diversity score: {metrics.get("diversity_score")}
- Invalid file count: {metrics.get("invalid_file_count")}
- Dataset records: {dataset.get("record_count", 0)}
- Train/validation: {dataset.get("train_count", 0)} / {dataset.get("validation_count", 0)}
- Adaptation status: `{adaptation_status}`
- Adaptation blockers: {", ".join(adaptation.get("blockers") or ["none"])}
- Physical label count: {physical.get("label_count", 0)}
- Stable fraction: {physical.get("stable_fraction", "n/a")}
- V_phi status: `{v_phi.get("status", "missing")}`
- Convergence states: {convergence.get("coverage", {}).get("state_count", "n/a")}
- Information-gain class: `{latest_gain.get("primary_class", "n/a")}`
- Information-gain sources: `{latest_gain.get("gain_sources", [])}`
- Repeated sampling / no new evidence: `{latest_gain.get("repeated_sampling", "n/a")}`
- Next Boltz phase: `{next_boltz_schedule.get("phase")}`
- Next Boltz sampling steps: {next_boltz_schedule.get("selected_parameters", {}).get("sampling_steps")}
- Next Boltz diffusion samples: {next_boltz_schedule.get("selected_parameters", {}).get("diffusion_samples")}
- Next Boltz step scale: {next_boltz_schedule.get("selected_parameters", {}).get("step_scale")}

## Phase Decision

- Planned phase: `{phase_state.get("phase", "n/a")}`
- Evidence iteration: `{phase_state.get("evidence_iteration", "n/a")}`
- Phase confidence: `{phase_state.get("phase_confidence", "n/a")}`
- Information gain proxy: `{phase_state.get("phase_information_gain_proxy", "n/a")}`
- Phase rationale: {phase_state.get("phase_rationale", "n/a")}
- Generation target count: {generation_targets.get("target_count", 0)}
- Target manifold region count: {target_manifold_regions.get("region_count", 0)}
- Target conformers per problem: {phase_settings_update.get("target_conformers_per_problem", "n/a")}
- MD replicates per candidate: {phase_settings_update.get("md_replicates_per_candidate", "n/a")}
- V_phi phase mode: `{phase_settings_update.get("v_phi_phase_mode", "n/a")}`
- Loss weights: {json.dumps(loss_weight_schedule.get("weights", {}), ensure_ascii=False)}

## Next Policy

{policy}

## Information-Gain Interpretation

- Primary class: `{latest_gain.get("primary_class", "n/a")}`
- Gain sources: `{latest_gain.get("gain_sources", [])}`
- Current values: `{latest_gain.get("current_values", {})}`
- Deltas: `{latest_gain.get("deltas", {})}`
- Interpretation: {latest_gain.get("interpretation", "Convergence summary did not provide an information-gain classification.")}
- Anti-overclaim: proxy-only metric changes and repeated sampling must not be described as physical active-learning closure.

## Settings Update

```json
{json.dumps(settings_update, ensure_ascii=False, indent=2)}
```

## First-Round Rule

When no MD labels exist, the Agent should explore possible conformations using
multiple Boltz seeds, sampling diversity, structural uncertainty, and proxy
geometry metrics. Once MD labels exist, they take priority as physical evidence.
"""
    return {
        "iteration": iteration,
        "policy": policy,
        "settings_update": settings_update,
        "phase_state": phase_state,
        "generation_targets": generation_targets,
        "loss_weight_schedule": loss_weight_schedule,
        "target_manifold_regions": target_manifold_regions,
        "phase_decision_md": phase_decision_md,
        "revision_md": revision_md,
    }


def _read_json(path, default: dict) -> dict:
    """Read JSON or return default when missing."""

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


# End of file: strategy revision stage for closing the active-learning loop.
