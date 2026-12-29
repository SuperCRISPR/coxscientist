from __future__ import annotations

import json
from pathlib import Path

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.run_context import RunContext
from project_agents.schemas.structures import StructureManifest, StructureRecord
from project_tool.evaluation.metrics import validate_cif
from project_tool.structure.backends import build_structure_backend
from project_tool.structure.backends import inspect_boltz_deployment
from project_tool.structure.boltz_schedule import apply_boltz_schedule_to_settings
from project_tool.structure.boltz_schedule import build_boltz_sampling_schedule
from project_tool.structure.boltz_schedule import render_boltz_schedule_report
from project_tool.structure.boltz_schedule import render_phase_state_report
from project_tool.structure.boltz_schedule import render_target_manifold_regions_report
from project_tool.structure.af3 import inspect_af3_deployment
from project_tool.training.rerank_apply import apply_policy_to_structure_records
from project_tool.training.rerank_apply import load_generation_rerank_policy
from project_tool.training.rerank_apply import render_rerank_application_report
from project_tool.training.local_adapter_policy import build_local_adapter_seed_decision
from project_tool.training.local_adapter_policy import render_local_adapter_policy_application_report
from project_tool.training.boltz_adapter import inspect_boltz_checkpoint_usage
from project_tool.training.boltz_adapter import validate_adapter_checkpoint
from project_tool.training.local_training_contracts import validate_local_v_phi_model
from project_tool.training.rerank_policy import validate_policy_artifact


class StructureGeneratorStage(WorkflowStage):
    name = "StructureGeneratorAgent"
    stage_name = "StructureGeneratorStage"
    next_agent = "EvaluatorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        task = ctx.load_task_payload()
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        backend_name = str(settings.get("generator_backend", "baseline"))
        created_paths: list[str] = []
        schedule = None
        schedule_source = "n/a"
        learning_update_used = None
        resume_enabled = bool(settings.get("resume_from_interrupted_iteration")) and int(settings.get("resume_iteration", 0) or 0) == iteration
        resume_source_settings_path = None
        if resume_enabled and not bool(settings.get("resume_cli_overrides_allowed")):
            settings, resume_source_settings_path = _load_resume_generation_settings(ctx, iteration, settings)
            backend_name = str(settings.get("generator_backend", backend_name))
        elif backend_name == "boltz" and not bool(settings.get("md_traj_review_mode")):
            settings, learning_update_used = _apply_latest_learning_update(ctx, iteration, settings)
        reused_count = 0
        generated_count = 0
        if backend_name == "boltz":
            cli_override_values = _active_cli_override_values(settings, iteration)
            schedule_path = ctx.run_dir / f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.json"
            planned_schedule = _planned_boltz_schedule_for_iteration(settings, iteration)
            if resume_enabled and schedule_path.exists():
                schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
                schedule_source = "resume_existing_iteration_artifact"
                schedule = _attach_planned_target_manifold_regions(schedule, settings, iteration)
                schedule = _apply_cli_override_protection_to_schedule(schedule, cli_override_values)
                settings = _apply_phase_settings_to_generation_settings(settings, schedule, iteration)
                settings = apply_boltz_schedule_to_settings(settings, schedule)
                settings = _restore_cli_override_settings(settings, cli_override_values)
                schedule_artifact = register_artifact(
                    ctx,
                    "structure.boltz_sampling_schedule",
                    f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.json",
                    self.name,
                )
                created_paths.append(schedule_artifact.path)
                schedule_report_path = ctx.run_dir / f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.md"
                if schedule_report_path.exists():
                    schedule_report_artifact = register_artifact(
                        ctx,
                        "structure.boltz_sampling_schedule_report",
                        f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.md",
                        self.name,
                    )
                else:
                    schedule_report_artifact = write_artifact(
                        ctx,
                        "structure.boltz_sampling_schedule_report",
                        f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.md",
                        render_boltz_schedule_report(schedule),
                        self.name,
                    )
                created_paths.append(schedule_report_artifact.path)
                ctx.update_run_settings(**_schedule_run_settings_update(schedule, settings, iteration, schedule_source))
            else:
                if planned_schedule:
                    schedule = planned_schedule
                    schedule_source = "planned_strategy_revision"
                else:
                    schedule = build_boltz_sampling_schedule(ctx.run_dir, iteration, settings)
                    schedule_source = "recomputed_from_latest_evidence"
                schedule = _attach_planned_target_manifold_regions(schedule, settings, iteration)
                schedule = _apply_cli_override_protection_to_schedule(schedule, cli_override_values)
                settings = _apply_phase_settings_to_generation_settings(settings, schedule, iteration)
                settings = apply_boltz_schedule_to_settings(settings, schedule)
                settings = _restore_cli_override_settings(settings, cli_override_values)
                ctx.update_run_settings(**_schedule_run_settings_update(schedule, settings, iteration, schedule_source))
                created_paths.extend(_write_boltz_schedule_artifacts(ctx, self.name, iteration, schedule))
            created_paths.extend(_register_planned_phase_artifacts(ctx, self.name, settings, iteration))
            created_paths.extend(_write_phase_execution_artifacts(ctx, self.name, iteration, schedule))
        if backend_name == "af3":
            status = inspect_af3_deployment(settings)
            status_artifact = write_artifact(
                ctx,
                "structure.af3_deployment_status",
                "artifacts/structures/af3_deployment_status.json",
                json.dumps(status.to_dict(), ensure_ascii=False, indent=2),
                self.name,
            )
            if status.blockers:
                return StageResult(
                    status="blocked",
                    summary="AF3 backend is not ready: " + "; ".join(status.blockers),
                    created_artifacts=[status_artifact.path],
                    messages=["AF3 deployment blockers must be resolved before production structure generation."],
                    next_actions=["Place official AF3 model parameters and configured databases under the AF3 deployment directory."],
                    metadata={"backend": backend_name, "af3_blockers": status.blockers},
                )
        if backend_name == "boltz":
            status = inspect_boltz_deployment(settings)
            status_artifact = write_artifact(
                ctx,
                "structure.boltz_deployment_status",
                "artifacts/structures/boltz_deployment_status.json",
                json.dumps(status, ensure_ascii=False, indent=2),
                self.name,
            )
            if status["blockers"]:
                return StageResult(
                    status="blocked",
                    summary="Boltz backend is not ready: " + "; ".join(status["blockers"]),
                    created_artifacts=[status_artifact.path],
                    messages=["Boltz model files must exist in the workspace cache before production structure generation."],
                    next_actions=["Download Boltz-2 files into `.cache/boltz/` and rerun with `--generator-backend boltz`."],
                    metadata={"backend": backend_name, "boltz_blockers": status["blockers"]},
                )
        backend = build_structure_backend(backend_name)
        records: list[StructureRecord] = []
        local_adapter_policy_decisions: list[dict] = []

        for problem in task["problems"]:
            problem_id = str(problem["problem_id"])
            requested_conformer_count = settings.get("target_conformers_per_problem")
            if requested_conformer_count is None:
                conformer_count = max(1, min(10, int(problem.get("conformer_count") or 1)))
            else:
                conformer_count = max(1, min(10, int(requested_conformer_count)))
            sequence = problem["sequence"]
            for conformer_id in range(1, conformer_count + 1):
                base_seed = int(settings.get("seed", 1000)) + iteration * 100 + conformer_id
                seed = base_seed
                local_adapter_seed_decision = None
                relative_path = f"artifacts/experiments/iter_{iteration:03d}/structures/{problem_id}/{problem_id}_conf{conformer_id}_pred.cif"
                existing_path = ctx.run_dir / relative_path
                if resume_enabled and _looks_like_complete_cif(existing_path, len(sequence)):
                    artifact = register_artifact(ctx, "structure.candidate", relative_path, self.name)
                    created_paths.append(artifact.path)
                    reused_count += 1
                    records.append(
                        StructureRecord(
                            problem_id=problem_id,
                            problem_name=problem["name"],
                            conformer_id=conformer_id,
                            sequence_length=len(sequence),
                            cif_path=artifact.path,
                            generator=f"{backend_name}_resume_reused_existing_cif",
                            dry_run_baseline=backend_name == "baseline",
                            iteration=iteration,
                            seed=seed,
                            backend=backend_name,
                            parameters={
                                "resume_reused_existing_cif": True,
                                "source_path": artifact.path,
                                "base_seed": base_seed,
                                "local_adapter_policy": local_adapter_seed_decision,
                                "boltz_schedule": schedule.get("selected_parameters") if schedule else None,
                                **_target_manifold_record_parameters(settings, schedule),
                            },
                        )
                    )
                    continue
                if backend_name == "boltz" and settings.get("boltz_local_adapter_policy_path"):
                    local_adapter_seed_decision = build_local_adapter_seed_decision(
                        run_dir=ctx.run_dir,
                        policy_path=settings.get("boltz_local_adapter_policy_path"),
                        expected_sha256=settings.get("boltz_local_adapter_policy_sha256"),
                        problem_id=problem_id,
                        sequence_length=len(sequence),
                        conformer_id=conformer_id,
                        backend_name=backend_name,
                        base_seed=base_seed,
                        settings=settings,
                    )
                    seed = int(local_adapter_seed_decision.get("selected_seed", base_seed))
                    local_adapter_policy_decisions.append(local_adapter_seed_decision)
                try:
                    generation_settings = dict(settings)
                    generation_settings.update(
                        {
                            "_progress_run_id": ctx.run_id,
                            "_progress_repo_root": str(ctx.repo_root),
                            "_progress_iteration": iteration,
                        }
                    )
                    generated = backend.generate(problem_id, sequence, conformer_id, seed, generation_settings)
                except Exception as exc:
                    return _write_generation_blocker(
                        ctx=ctx,
                        agent_name=self.name,
                        backend_name=backend_name,
                        iteration=iteration,
                        problem_id=problem_id,
                        conformer_id=conformer_id,
                        seed=seed,
                        error=exc,
                        created_paths=created_paths,
                    )
                if backend_name != "baseline" and generated.dry_run_baseline:
                    return StageResult(
                        status="blocked",
                        summary=f"Production backend {backend_name} returned a baseline fallback for problem {problem_id}; refusing silent fallback.",
                        created_artifacts=created_paths,
                        messages=["Configure a real structure-generation backend before production inference."],
                        next_actions=["Use AF3 with official parameters/databases, or provide an ESMFold command/AFDB mapping that does not fall back."],
                        metadata={"backend": backend_name, "problem_id": problem_id, "conformer_id": conformer_id},
                    )
                artifact = write_artifact(ctx, "structure.candidate", relative_path, generated.cif_text, self.name)
                created_paths.append(artifact.path)
                generated_count += 1
                records.append(
                    StructureRecord(
                        problem_id=problem_id,
                        problem_name=problem["name"],
                        conformer_id=conformer_id,
                        sequence_length=len(sequence),
                        cif_path=artifact.path,
                        generator=generated.generator,
                        dry_run_baseline=generated.dry_run_baseline,
                        iteration=iteration,
                        seed=seed,
                        backend=backend_name,
                        parameters={
                            **dict(generated.parameters or {}),
                            "base_seed": base_seed,
                            "local_adapter_policy": local_adapter_seed_decision,
                            **_target_manifold_record_parameters(settings, schedule),
                        },
                    )
                )

        if local_adapter_policy_decisions:
            policy_report = _write_local_adapter_policy_application_artifacts(
                ctx=ctx,
                agent_name=self.name,
                iteration=iteration,
                decisions=local_adapter_policy_decisions,
                settings=settings,
            )
            created_paths.extend(policy_report["created_artifacts"])
            if learning_update_used is not None:
                learning_update_used.update(policy_report["learning_update_fields"])
            ctx.update_run_settings(**policy_report["settings_update"])

        rerank_report = None
        unfiltered_records = records
        if learning_update_used and learning_update_used.get("rerank_policy_available"):
            records, rerank_report, rerank_artifacts = _apply_generation_rerank_policy(
                ctx=ctx,
                agent_name=self.name,
                iteration=iteration,
                records=records,
                learning_update_used=learning_update_used,
                settings=settings,
            )
            created_paths.extend(rerank_artifacts)
            learning_update_used.update(
                {
                    "rerank_used": rerank_report.get("status") == "applied" if rerank_report else False,
                    "rerank_application_status": rerank_report.get("status") if rerank_report else "policy_unavailable",
                    "rerank_input_candidate_count": rerank_report.get("input_candidate_count") if rerank_report else len(unfiltered_records),
                    "rerank_kept_candidate_count": rerank_report.get("kept_candidate_count") if rerank_report else len(records),
                    "rerank_rejected_candidate_count": rerank_report.get("rejected_candidate_count") if rerank_report else 0,
                }
            )
            ctx.update_run_settings(
                last_learning_update_used=learning_update_used,
                rerank_used=learning_update_used.get("rerank_used"),
                rerank_application_status=learning_update_used.get("rerank_application_status"),
                rerank_input_candidate_count=learning_update_used.get("rerank_input_candidate_count"),
                rerank_kept_candidate_count=learning_update_used.get("rerank_kept_candidate_count"),
                rerank_rejected_candidate_count=learning_update_used.get("rerank_rejected_candidate_count"),
            )
        if learning_update_used:
            artifact = write_artifact(
                ctx,
                "structure.learning_update_used",
                f"artifacts/experiments/iter_{iteration:03d}/learning_update_used.json",
                json.dumps(learning_update_used, ensure_ascii=False, indent=2),
                self.name,
            )
            created_paths.append(artifact.path)
        manifest = StructureManifest(
            schema_version="structure-manifest-v1",
            run_id=ctx.run_id,
            records=records,
        )
        manifest_artifact = write_artifact(
            ctx,
            "structure.manifest",
            f"artifacts/experiments/iter_{iteration:03d}/structure_manifest.json",
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
            self.name,
        )
        compatibility_manifest = write_artifact(
            ctx,
            "structure.manifest",
            "artifacts/structures/structure_manifest.json",
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
            self.name,
        )
        created_paths.append(manifest_artifact.path)
        created_paths.append(compatibility_manifest.path)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "structure_generation",
            (
                f"backend={backend_name} iteration={iteration} structures={len(records)} "
                f"pre_rerank_structures={len(unfiltered_records)} reused={reused_count} generated={generated_count} "
                f"resume={resume_enabled} schedule_phase={schedule.get('phase') if schedule else 'n/a'} "
                f"schedule_source={schedule_source} "
                f"rerank_status={(rerank_report or {}).get('status', 'not_used')}; "
                "proxy quality only unless backend is configured for real inference."
            ),
        )
        summary = f"Generated {len(records)} structure candidates with backend={backend_name}, iteration={iteration}."
        if rerank_report:
            summary = (
                f"Generated {len(unfiltered_records)} candidates and kept {len(records)} after "
                f"rerank/rejection with backend={backend_name}, iteration={iteration}."
            )
        if resume_enabled:
            summary = (
                f"Resumed iteration {iteration}: reused {reused_count} existing structure candidates "
                f"and generated {generated_count} missing candidates with backend={backend_name}."
            )
        return StageResult(
            status="succeeded",
            summary=summary,
            created_artifacts=created_paths,
            messages=["Structure candidates and manifest are ready for evaluation."],
            next_actions=["Run EvaluatorAgent."],
            metadata={
                "backend": backend_name,
                "iteration": iteration,
                "structure_count": len(records),
                "pre_rerank_structure_count": len(unfiltered_records),
                "boltz_schedule": schedule,
                "boltz_schedule_source": schedule_source,
                "learning_update_used": learning_update_used,
                "rerank_application": rerank_report,
                "resume_enabled": resume_enabled,
                "resume_source_settings_path": resume_source_settings_path,
                "reused_structure_count": reused_count,
                "generated_structure_count": generated_count,
                "local_adapter_policy_application": (
                    _local_adapter_policy_application_summary(local_adapter_policy_decisions)
                    if local_adapter_policy_decisions
                    else None
                ),
            },
        )


def _write_local_adapter_policy_application_artifacts(
    ctx: RunContext,
    agent_name: str,
    iteration: int,
    decisions: list[dict],
    settings: dict,
) -> dict:
    """Write artifacts summarizing local adapter policy generation steering.

    Args:
        ctx: Active run context.
        agent_name: Producer agent name.
        iteration: Current generation iteration.
        decisions: Per-conformer local adapter seed-steering decisions.
        settings: Run settings after learning-update consumption.

    Returns:
        Created artifact paths plus run-settings and learning-update fields.
    """

    summary = _local_adapter_policy_application_summary(decisions)
    report = {
        "schema_version": "boltz-local-adapter-policy-generation-application-v1",
        "run_id": ctx.run_id,
        "iteration": iteration,
        "status": "applied" if summary["applied_count"] > 0 else "policy_unavailable",
        "policy_path": settings.get("boltz_local_adapter_policy_path"),
        "policy_sha256": settings.get("boltz_local_adapter_policy_sha256"),
        "mode": "seed_steering",
        "decision_count": summary["decision_count"],
        "applied_count": summary["applied_count"],
        "behavior_changed_count": summary["behavior_changed_count"],
        "unavailable_count": summary["unavailable_count"],
        "decisions": decisions,
        "truthfulness_contract": {
            "native_boltz_model_updated": False,
            "direct_boltz_predict_checkpoint_compatible": False,
            "claim": "workflow-local adapter policy changed generation seed selection; native Boltz weights were not updated",
        },
    }
    json_artifact = write_artifact(
        ctx,
        "structure.local_adapter_policy_application",
        f"artifacts/experiments/iter_{iteration:03d}/local_adapter_policy_application.json",
        json.dumps(report, ensure_ascii=False, indent=2),
        agent_name,
    )
    markdown_artifact = write_artifact(
        ctx,
        "structure.local_adapter_policy_application_report",
        f"artifacts/experiments/iter_{iteration:03d}/local_adapter_policy_application.md",
        render_local_adapter_policy_application_report(report),
        agent_name,
    )
    append_agent_log(
        ctx.agent_log_path,
        agent_name,
        "local_adapter_policy_applied",
        (
            f"iteration={iteration} policy={settings.get('boltz_local_adapter_policy_path')} "
            f"decisions={summary['decision_count']} changed={summary['behavior_changed_count']}"
        ),
    )
    learning_update_fields = {
        "local_adapter_policy_used": summary["applied_count"] > 0,
        "local_adapter_policy_application_status": report["status"],
        "local_adapter_policy_behavior_changed_count": summary["behavior_changed_count"],
        "local_adapter_policy_application_path": json_artifact.path,
    }
    settings_update = {
        "local_adapter_policy_used": learning_update_fields["local_adapter_policy_used"],
        "local_adapter_policy_application_status": report["status"],
        "local_adapter_policy_behavior_changed_count": summary["behavior_changed_count"],
        "local_adapter_policy_application_path": json_artifact.path,
    }
    return {
        "created_artifacts": [json_artifact.path, markdown_artifact.path],
        "learning_update_fields": learning_update_fields,
        "settings_update": settings_update,
    }


def _local_adapter_policy_application_summary(decisions: list[dict]) -> dict:
    """Summarize local adapter policy seed-steering decisions.

    Args:
        decisions: Per-conformer decision payloads.

    Returns:
        Compact counts for metadata and status reporting.
    """

    applied_count = sum(1 for decision in decisions if decision.get("status") == "applied")
    behavior_changed_count = sum(1 for decision in decisions if decision.get("behavior_changed"))
    return {
        "decision_count": len(decisions),
        "applied_count": applied_count,
        "behavior_changed_count": behavior_changed_count,
        "unavailable_count": len(decisions) - applied_count,
    }


def _planned_boltz_schedule_for_iteration(settings: dict, iteration: int) -> dict | None:
    """Return the planned Boltz schedule when it applies to this generation.

    Args:
        settings: Current run settings.
        iteration: Current generation iteration.

    Returns:
        Planned schedule payload or None when missing/stale.
    """

    planned = settings.get("planned_boltz_sampling_schedule")
    if not isinstance(planned, dict):
        return None
    if int(planned.get("iteration", 0) or 0) != iteration:
        return None
    schedule = dict(planned)
    phase_state = _planned_phase_state_for_iteration(settings, iteration)
    if phase_state and not schedule.get("phase_state"):
        schedule["phase_state"] = phase_state
    schedule = _attach_planned_target_manifold_regions(schedule, settings, iteration)
    return schedule


def _planned_phase_state_for_iteration(settings: dict, iteration: int) -> dict:
    """Return the planned phase state for the requested generation iteration.

    Args:
        settings: Current run settings.
        iteration: Current generation iteration.

    Returns:
        Phase-state payload or an empty dictionary.
    """

    phase_state = settings.get("planned_phase_state")
    if not isinstance(phase_state, dict):
        return {}
    if int(phase_state.get("iteration", 0) or 0) != iteration:
        return {}
    return phase_state


def _planned_target_manifold_regions_for_iteration(settings: dict, iteration: int) -> dict:
    """Return the planned target-manifold regions for this generation iteration.

    Args:
        settings: Current run settings.
        iteration: Current generation iteration.

    Returns:
        Target-manifold payload or an empty dictionary when missing/stale.
    """

    for key in ("planned_target_manifold_regions", "planned_phase_target_manifold_regions"):
        payload = settings.get(key)
        if not isinstance(payload, dict):
            continue
        if int(payload.get("iteration", 0) or 0) == iteration:
            return payload
    phase_state = _planned_phase_state_for_iteration(settings, iteration)
    payload = phase_state.get("target_manifold_regions") if isinstance(phase_state, dict) else {}
    if isinstance(payload, dict) and int(payload.get("iteration", 0) or 0) == iteration:
        return payload
    return {}


def _target_manifold_regions_from_schedule(schedule: dict | None, settings: dict, iteration: int) -> dict:
    """Return target-manifold regions from schedule or matching planned settings.

    Args:
        schedule: Selected Boltz schedule, if any.
        settings: Current run settings.
        iteration: Current generation iteration.

    Returns:
        Target-manifold payload or an empty dictionary.
    """

    if isinstance(schedule, dict):
        payload = schedule.get("target_manifold_regions")
        if isinstance(payload, dict) and int(payload.get("iteration", 0) or 0) == iteration:
            return payload
        phase_state = schedule.get("phase_state")
        if isinstance(phase_state, dict):
            payload = phase_state.get("target_manifold_regions")
            if isinstance(payload, dict) and int(payload.get("iteration", 0) or 0) == iteration:
                return payload
    return _planned_target_manifold_regions_for_iteration(settings, iteration)


def _attach_planned_target_manifold_regions(schedule: dict, settings: dict, iteration: int) -> dict:
    """Attach planned target-manifold regions to a schedule when needed.

    Args:
        schedule: Selected or planned Boltz schedule.
        settings: Current run settings.
        iteration: Current generation iteration.

    Returns:
        Schedule copy with target-manifold regions attached when available.
    """

    updated = dict(schedule or {})
    target_regions = _target_manifold_regions_from_schedule(updated, settings, iteration)
    if not target_regions:
        return updated
    updated["target_manifold_regions"] = target_regions
    phase_state = updated.get("phase_state")
    if isinstance(phase_state, dict):
        nested_phase = dict(phase_state)
        nested_phase.setdefault("target_manifold_regions", target_regions)
        updated["phase_state"] = nested_phase
    return updated


def _apply_phase_settings_to_generation_settings(settings: dict, schedule: dict, iteration: int) -> dict:
    """Apply planned phase controls before structure generation.

    Args:
        settings: Current run settings.
        schedule: Boltz sampling schedule.
        iteration: Current generation iteration.

    Returns:
        Settings updated with phase controls for the current generation only.
    """

    updated = dict(settings)
    phase_state = schedule.get("phase_state") if isinstance(schedule, dict) else {}
    if not isinstance(phase_state, dict) or int(phase_state.get("iteration", 0) or 0) != iteration:
        phase_state = _planned_phase_state_for_iteration(settings, iteration)
    if phase_state:
        updated.update(phase_state.get("settings_update", {}))
        updated["planned_phase_state"] = phase_state
        updated["planned_generation_targets"] = phase_state.get("generation_targets", {})
        updated["planned_loss_weight_schedule"] = phase_state.get("loss_weight_schedule", {})
    target_regions = _target_manifold_regions_from_schedule(schedule, updated, iteration)
    if target_regions:
        updated["planned_target_manifold_regions"] = target_regions
        updated["target_manifold_regions"] = target_regions
        updated["boltz_target_manifold_regions"] = target_regions
        updated["v_phi_target_manifold_regions"] = target_regions
        updated["target_manifold_region_count"] = int(target_regions.get("region_count", 0) or 0)
        encoding = target_regions.get("encoding_summary", {}) if isinstance(target_regions.get("encoding_summary"), dict) else {}
        updated["target_manifold_condition_mode_counts"] = encoding.get("condition_mode_counts", {})
    return updated


_BOLTZ_SELECTED_TO_SETTING_KEY = {
    "sampling_steps": "boltz_sampling_steps",
    "diffusion_samples": "boltz_diffusion_samples",
    "recycling_steps": "boltz_recycling_steps",
    "max_parallel_samples": "boltz_max_parallel_samples",
    "num_workers": "boltz_num_workers",
    "preprocessing_threads": "boltz_preprocessing_threads",
    "devices": "boltz_devices",
    "accelerator": "boltz_accelerator",
    "timeout_seconds": "boltz_timeout_seconds",
    "use_msa_server": "boltz_use_msa_server",
    "msa_server_url": "boltz_msa_server_url",
    "no_kernels": "boltz_no_kernels",
    "step_scale": "boltz_step_scale",
}

_SETTING_KEY_TO_BOLTZ_SELECTED = {value: key for key, value in _BOLTZ_SELECTED_TO_SETTING_KEY.items()}


def _active_cli_override_values(settings: dict, iteration: int) -> dict:
    """Return explicit CLI overrides active for the current generation iteration.

    Args:
        settings: Current run settings.
        iteration: Current generation iteration.

    Returns:
        Mapping of protected run-setting keys to user-supplied values.
    """

    protection = settings.get("cli_override_protection")
    if not isinstance(protection, dict):
        return {}
    start = int(protection.get("start_iteration", iteration) or iteration)
    end = int(protection.get("end_iteration", start) or start)
    if iteration < start or iteration > end:
        return {}
    values = protection.get("values", {})
    if not isinstance(values, dict):
        return {}
    return {str(key): value for key, value in values.items()}


def _apply_cli_override_protection_to_schedule(schedule: dict, protected_values: dict) -> dict:
    """Apply explicit CLI overrides to a planned or recomputed Boltz schedule.

    Args:
        schedule: Schedule payload before execution.
        protected_values: User-supplied settings that must not be overwritten.

    Returns:
        Schedule copy with protected generation/runtime values restored.
    """

    if not protected_values:
        return schedule
    updated = dict(schedule or {})
    selected = dict(updated.get("selected_parameters") or {})
    schedule_settings = dict(updated.get("settings_update") or {})
    phase_state = dict(updated.get("phase_state") or {})
    phase_settings = dict(phase_state.get("settings_update") or {}) if phase_state else {}
    generation_controls = dict(phase_state.get("generation_controls") or {}) if phase_state else {}
    control_bundle = dict(phase_state.get("control_bundle") or {}) if phase_state else {}
    for setting_key, value in protected_values.items():
        selected_key = _SETTING_KEY_TO_BOLTZ_SELECTED.get(setting_key)
        if selected_key:
            selected[selected_key] = value
            if selected_key in generation_controls:
                generation_controls[selected_key] = value
        if setting_key in schedule_settings or setting_key.startswith("boltz_") or setting_key.startswith("md_") or setting_key == "target_conformers_per_problem":
            schedule_settings[setting_key] = value
        if setting_key in phase_settings or setting_key.startswith("md_") or setting_key == "target_conformers_per_problem":
            phase_settings[setting_key] = value
        if setting_key in control_bundle or setting_key.startswith("md_") or setting_key == "target_conformers_per_problem":
            control_bundle[setting_key] = value
    updated["selected_parameters"] = selected
    updated["settings_update"] = schedule_settings
    if phase_state:
        phase_state["settings_update"] = phase_settings
        if generation_controls:
            phase_state["generation_controls"] = generation_controls
        if control_bundle:
            phase_state["control_bundle"] = control_bundle
        updated["phase_state"] = phase_state
    updated["cli_override_protection_applied"] = {
        "keys": sorted(protected_values),
        "policy": "explicit continuation CLI values override planned phase and Boltz schedule values",
    }
    return updated


def _restore_cli_override_settings(settings: dict, protected_values: dict) -> dict:
    """Restore explicit CLI values after phase and schedule settings are applied.

    Args:
        settings: Candidate generation settings.
        protected_values: User-supplied settings that must remain exact.

    Returns:
        Settings copy with protected values restored.
    """

    if not protected_values:
        return settings
    updated = dict(settings)
    for key, value in protected_values.items():
        updated[key] = value
    updated["cli_override_protection_applied_keys"] = sorted(protected_values)
    return updated


def _schedule_run_settings_update(schedule: dict, settings: dict, iteration: int, source: str) -> dict:
    """Build run-settings updates after selecting a Boltz schedule.

    Args:
        schedule: Selected Boltz schedule.
        settings: Generation settings after phase application.
        iteration: Current generation iteration.
        source: Human-readable schedule source.

    Returns:
        Run-settings update payload.
    """

    updates = {}
    phase_state = schedule.get("phase_state") if isinstance(schedule, dict) else {}
    if isinstance(phase_state, dict) and int(phase_state.get("iteration", 0) or 0) == iteration:
        updates.update(phase_state.get("settings_update", {}))
        updates["planned_phase_state"] = phase_state
        updates["planned_generation_targets"] = phase_state.get("generation_targets", {})
        updates["planned_loss_weight_schedule"] = phase_state.get("loss_weight_schedule", {})
    target_regions = _target_manifold_regions_from_schedule(schedule, settings, iteration)
    if target_regions:
        updates["planned_target_manifold_regions"] = target_regions
        updates["target_manifold_regions"] = target_regions
        updates["boltz_target_manifold_regions"] = target_regions
        updates["v_phi_target_manifold_regions"] = target_regions
        updates["target_manifold_region_count"] = int(target_regions.get("region_count", 0) or 0)
        encoding = target_regions.get("encoding_summary", {}) if isinstance(target_regions.get("encoding_summary"), dict) else {}
        updates["target_manifold_condition_mode_counts"] = encoding.get("condition_mode_counts", {})
    updates.update(schedule.get("settings_update", {}))
    updates["boltz_sampling_schedule"] = schedule
    updates["last_boltz_schedule"] = schedule
    updates["last_boltz_schedule_source"] = source
    updates["last_boltz_schedule_phase"] = schedule.get("phase")
    updates["last_boltz_schedule_iteration"] = iteration
    protected_values = _active_cli_override_values(settings, iteration)
    updates = _restore_cli_override_settings(updates, protected_values)
    return updates


def _write_boltz_schedule_artifacts(ctx: RunContext, agent_name: str, iteration: int, schedule: dict) -> list[str]:
    """Write the executed Boltz schedule artifacts for this iteration.

    Args:
        ctx: Active run context.
        agent_name: Producer agent name.
        iteration: Current generation iteration.
        schedule: Selected Boltz schedule.

    Returns:
        Run-relative artifact paths.
    """

    schedule_artifact = write_artifact(
        ctx,
        "structure.boltz_sampling_schedule",
        f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.json",
        json.dumps(schedule, ensure_ascii=False, indent=2),
        agent_name,
    )
    schedule_report_artifact = write_artifact(
        ctx,
        "structure.boltz_sampling_schedule_report",
        f"artifacts/experiments/iter_{iteration:03d}/boltz_sampling_schedule.md",
        render_boltz_schedule_report(schedule),
        agent_name,
    )
    return [schedule_artifact.path, schedule_report_artifact.path]


def _register_planned_phase_artifacts(ctx: RunContext, agent_name: str, settings: dict, iteration: int) -> list[str]:
    """Register planning artifacts that supplied the current phase decision.

    Args:
        ctx: Active run context.
        agent_name: Producer agent name.
        settings: Current generation settings.
        iteration: Current generation iteration.

    Returns:
        Registered run-relative artifact paths.
    """

    if not _planned_phase_state_for_iteration(settings, iteration):
        return []
    registered: list[str] = []
    specs = [
        ("planning.phase_decision", "planned_phase_decision_path"),
        ("planning.phase_decision_report", "planned_phase_decision_report_path"),
        ("planning.generation_targets", "planned_generation_targets_path"),
        ("planning.loss_weight_schedule", "planned_loss_weight_schedule_path"),
        ("planning.target_manifold_regions", "planned_target_manifold_regions_path"),
        ("planning.target_manifold_regions_report", "planned_target_manifold_regions_report_path"),
    ]
    for artifact_type, key in specs:
        relative = _existing_run_relative_path(ctx.run_dir, settings.get(key))
        if not relative:
            continue
        artifact = register_artifact(ctx, artifact_type, relative, agent_name)
        registered.append(artifact.path)
    return registered


def _write_phase_execution_artifacts(ctx: RunContext, agent_name: str, iteration: int, schedule: dict | None) -> list[str]:
    """Write phase artifacts used by the current generation iteration.

    Args:
        ctx: Active run context.
        agent_name: Producer agent name.
        iteration: Current generation iteration.
        schedule: Selected Boltz schedule.

    Returns:
        Run-relative artifact paths.
    """

    if not schedule:
        return []
    phase_state = schedule.get("phase_state") if isinstance(schedule, dict) else {}
    if not isinstance(phase_state, dict) or not phase_state:
        return []
    generation_targets = schedule.get("generation_targets") or phase_state.get("generation_targets", {})
    loss_weight_schedule = schedule.get("loss_weight_schedule") or phase_state.get("loss_weight_schedule", {})
    target_regions = _target_manifold_regions_from_schedule(schedule, {}, iteration)
    artifacts = [
        write_artifact(
            ctx,
            "planning.phase_decision",
            f"artifacts/experiments/iter_{iteration:03d}/phase_decision.json",
            json.dumps(phase_state, ensure_ascii=False, indent=2),
            agent_name,
        ).path,
        write_artifact(
            ctx,
            "planning.phase_decision_report",
            f"artifacts/experiments/iter_{iteration:03d}/phase_decision.md",
            render_phase_state_report(phase_state),
            agent_name,
        ).path,
        write_artifact(
            ctx,
            "planning.generation_targets",
            f"artifacts/experiments/iter_{iteration:03d}/generation_targets.json",
            json.dumps(generation_targets, ensure_ascii=False, indent=2),
            agent_name,
        ).path,
        write_artifact(
            ctx,
            "planning.loss_weight_schedule",
            f"artifacts/experiments/iter_{iteration:03d}/loss_weight_schedule.json",
            json.dumps(loss_weight_schedule, ensure_ascii=False, indent=2),
            agent_name,
        ).path,
    ]
    if target_regions:
        artifacts.extend(
            [
                write_artifact(
                    ctx,
                    "planning.target_manifold_regions",
                    f"artifacts/experiments/iter_{iteration:03d}/target_manifold_regions.json",
                    json.dumps(target_regions, ensure_ascii=False, indent=2),
                    agent_name,
                ).path,
                write_artifact(
                    ctx,
                    "planning.target_manifold_regions_report",
                    f"artifacts/experiments/iter_{iteration:03d}/target_manifold_regions.md",
                    render_target_manifold_regions_report(target_regions),
                    agent_name,
                ).path,
            ]
        )
    return artifacts


def _target_manifold_record_parameters(settings: dict, schedule: dict | None) -> dict:
    """Build compact target-manifold provenance for one structure record.

    Args:
        settings: Generation settings after schedule application.
        schedule: Selected Boltz schedule.

    Returns:
        Compact parameters dictionary suitable for structure manifests.
    """

    iteration = int(settings.get("current_iteration", 0) or (schedule or {}).get("iteration", 0) or 0)
    target_regions = _target_manifold_regions_from_schedule(schedule, settings, iteration)
    if not target_regions:
        return {}
    encoding = target_regions.get("encoding_summary", {}) if isinstance(target_regions.get("encoding_summary"), dict) else {}
    coverage = target_regions.get("coverage_summary", {}) if isinstance(target_regions.get("coverage_summary"), dict) else {}
    region_ids = [
        str(region.get("region_id"))
        for region in target_regions.get("regions", [])
        if isinstance(region, dict)
    ]
    return {
        "target_manifold_regions": {
            "schema_version": target_regions.get("schema_version"),
            "iteration": target_regions.get("iteration"),
            "phase": target_regions.get("phase"),
            "region_count": target_regions.get("region_count"),
            "region_ids": region_ids,
            "condition_mode_counts": encoding.get("condition_mode_counts", {}),
            "coverage_summary": {
                "current_md_coverage_fraction": coverage.get("current_md_coverage_fraction"),
                "previous_md_coverage_fraction": coverage.get("previous_md_coverage_fraction"),
                "md_coverage_fraction_delta": coverage.get("md_coverage_fraction_delta"),
            },
        }
    }


def _existing_run_relative_path(run_dir: Path, path_value: object) -> str | None:
    """Return an existing run-relative artifact path.

    Args:
        run_dir: Active run directory.
        path_value: Run-relative or absolute path candidate.

    Returns:
        Run-relative path string, or None when missing/outside the run.
    """

    if not path_value:
        return None
    raw = Path(str(path_value)).expanduser()
    absolute = raw if raw.is_absolute() else run_dir / raw
    if not absolute.exists():
        return None
    try:
        return str(absolute.relative_to(run_dir))
    except ValueError:
        return None


def _write_generation_blocker(
    ctx: RunContext,
    agent_name: str,
    backend_name: str,
    iteration: int,
    problem_id: str,
    conformer_id: int,
    seed: int,
    error: Exception,
    created_paths: list[str],
) -> StageResult:
    """Write durable structure-generation failure artifacts and return a blocked stage result.

    Args:
        ctx: Active run context used for artifact and log writes.
        agent_name: Name of the workflow agent reporting the blocker.
        backend_name: Structure-generation backend that raised the exception.
        iteration: Current workflow iteration number.
        problem_id: Identifier of the protein/problem being generated.
        conformer_id: Conformer index that failed.
        seed: Random seed passed to the backend.
        error: Backend exception to summarize.
        created_paths: Artifacts already created before the failure.

    Returns:
        A blocked `StageResult` with artifact links and next actions.
    """

    error_message = str(error)
    blocker = {
        "schema_version": "structure-generation-blocker-v1",
        "backend": backend_name,
        "iteration": iteration,
        "problem_id": problem_id,
        "conformer_id": conformer_id,
        "seed": seed,
        "error_type": type(error).__name__,
        "error_message": error_message,
    }
    json_artifact = write_artifact(
        ctx,
        "structure.generation_blocker",
        f"artifacts/experiments/iter_{iteration:03d}/structure_generation_blocker.json",
        json.dumps(blocker, ensure_ascii=False, indent=2),
        agent_name,
    )
    markdown = "\n".join(
        [
            "# Structure Generation Blocker",
            "",
            f"- Backend: `{backend_name}`",
            f"- Iteration: `{iteration}`",
            f"- Problem: `{problem_id}`",
            f"- Conformer: `{conformer_id}`",
            f"- Seed: `{seed}`",
            f"- Error type: `{type(error).__name__}`",
            "",
            "## Error",
            "",
            "```text",
            error_message,
            "```",
            "",
            "## Recommended Next Actions",
            "",
            "- Reduce Boltz sampling cost for smoke runs before scaling up.",
            "- Increase `boltz_timeout_seconds` only after confirming GPU utilization and MSA latency.",
            "- Resume the run with explicit continuation settings instead of restarting from scratch.",
        ]
    )
    markdown_artifact = write_artifact(
        ctx,
        "structure.generation_blocker_report",
        f"artifacts/experiments/iter_{iteration:03d}/structure_generation_blocker.md",
        markdown,
        agent_name,
    )
    append_agent_log(
        ctx.agent_log_path,
        agent_name,
        "structure_generation_blocked",
        (
            f"backend={backend_name} iteration={iteration} problem={problem_id} "
            f"conformer={conformer_id} error={type(error).__name__}: {error_message[:500]}"
        ),
    )
    return StageResult(
        status="blocked",
        summary=f"Structure generation failed for {problem_id}_conf{conformer_id} with backend={backend_name}: {error_message}",
        created_artifacts=[*created_paths, json_artifact.path, markdown_artifact.path],
        messages=["Structure generation stopped at the first backend failure to avoid silent incomplete manifests."],
        next_actions=[
            "Inspect the structure generation blocker artifacts.",
            "Resume with lower Boltz sampling settings or a larger timeout after confirming hardware utilization.",
        ],
        metadata=blocker,
    )


def _apply_generation_rerank_policy(
    ctx: RunContext,
    agent_name: str,
    iteration: int,
    records: list[StructureRecord],
    learning_update_used: dict,
    settings: dict,
) -> tuple[list[StructureRecord], dict, list[str]]:
    """Apply a discovered rerank policy to generated structure records.

    Args:
        ctx: Active run context.
        agent_name: Stage name used for artifact writes.
        iteration: Current generation iteration.
        records: Structure records before candidate-level policy filtering.
        learning_update_used: Consumed learning-update provenance.
        settings: Current run settings.

    Returns:
        Filtered records, rerank application report, and created artifact paths.
    """

    created_paths = []
    policy_path = str(learning_update_used.get("rerank_policy_path") or "")
    policy, unavailable_reason = load_generation_rerank_policy(ctx.run_dir, policy_path)
    if policy is None:
        report = {
            "schema_version": "rerank-application-v1",
            "run_id": ctx.run_id,
            "iteration": iteration,
            "status": "policy_unavailable",
            "policy_path": policy_path,
            "unavailable_reason": unavailable_reason,
            "input_candidate_count": len(records),
            "kept_candidate_count": len(records),
            "rejected_candidate_count": 0,
            "candidate_decisions": [],
        }
        artifact = write_artifact(
            ctx,
            "structure.rerank_application",
            f"artifacts/experiments/iter_{iteration:03d}/rerank_application.json",
            json.dumps(report, ensure_ascii=False, indent=2),
            agent_name,
        )
        created_paths.append(artifact.path)
        return records, report, created_paths
    filtered_records, report = apply_policy_to_structure_records(
        records=records,
        policy=policy,
        policy_path=policy_path,
        run_id=ctx.run_id,
        iteration=iteration,
        settings=settings,
    )
    json_artifact = write_artifact(
        ctx,
        "structure.rerank_application",
        f"artifacts/experiments/iter_{iteration:03d}/rerank_application.json",
        json.dumps(report, ensure_ascii=False, indent=2),
        agent_name,
    )
    report_artifact = write_artifact(
        ctx,
        "structure.rerank_application_report",
        f"artifacts/experiments/iter_{iteration:03d}/rerank_application.md",
        render_rerank_application_report(report),
        agent_name,
    )
    created_paths.extend([json_artifact.path, report_artifact.path])
    append_agent_log(
        ctx.agent_log_path,
        agent_name,
        "rerank_policy_applied",
        (
            f"iteration={iteration} policy={policy_path} input={report.get('input_candidate_count')} "
            f"kept={report.get('kept_candidate_count')} rejected={report.get('rejected_candidate_count')}"
        ),
    )
    return filtered_records, report, created_paths


def _looks_like_complete_cif(path, expected_sequence_length: int) -> bool:
    """Return whether an existing CIF is safe to reuse during resume.

    Args:
        path: Candidate CIF path from a partially completed iteration.
        expected_sequence_length: Expected CA count for the target problem.

    Returns:
        True when the file exists and passes the same validation used for
        generated structures.
    """

    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return validate_cif(path, expected_sequence_length).valid
    except Exception:
        return False


def _load_resume_generation_settings(ctx: RunContext, iteration: int, current_settings: dict) -> tuple[dict, str | None]:
    """Load the interrupted iteration's original generation settings.

    Args:
        ctx: Active run context.
        iteration: Interrupted iteration number being resumed.
        current_settings: Current run settings containing continuation metadata.

    Returns:
        Settings to use for resumed generation and the source artifact path when
        available.
    """

    relative_path = f"artifacts/experiments/iter_{iteration:03d}/generation_config.json"
    config_path = ctx.run_dir / relative_path
    if not config_path.exists():
        return dict(current_settings), None
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        original_settings = dict(payload.get("settings", {}))
    except Exception:
        return dict(current_settings), None
    if not original_settings:
        return dict(current_settings), None
    preserved = dict(original_settings)
    preserved.update(
        {
            key: current_settings[key]
            for key in (
                "continuation_mode",
                "continuation_label",
                "continuation_started_at",
                "continuation_reason",
                "resume_only",
                "resume_incomplete_iteration",
                "resume_from_interrupted_iteration",
                "resume_iteration",
                "resume_new_iteration_budget",
                "resume_cli_overrides_allowed",
                "current_iteration",
                "iterations",
            )
            if key in current_settings
        }
    )
    return preserved, relative_path


def _apply_latest_learning_update(ctx: RunContext, iteration: int, settings: dict) -> tuple[dict, dict | None]:
    """Apply the latest successful learning update to Boltz generation settings.

    Args:
        ctx: Active run context.
        iteration: Current generation iteration.
        settings: Current run settings.

    Returns:
        Updated settings and a manifest describing the consumed learning update,
        or None when no successful update is available.
    """

    latest = _latest_learning_update(ctx, before_iteration=iteration)
    if not latest:
        return settings, None
    payload, relative_path = latest
    updated = dict(settings)
    used = {
        "source_manifest": relative_path,
        "source_iteration": payload.get("iteration"),
        "learning_closure_status": payload.get("learning_closure_status"),
        "adapter_checkpoint_path": payload.get("adapter_checkpoint_path"),
        "adapter_checkpoint_sha256": payload.get("adapter_checkpoint_sha256"),
        "adapter_checkpoint_available": False,
        "adapter_checkpoint_validation": None,
        "adapter_checkpoint_unavailable_reason": None,
        "adapter_checkpoint_usage": None,
        "adapter_direct_boltz_predict_checkpoint_compatible": False,
        "adapter_native_boltz_checkpoint": False,
        "adapter_used_as_boltz_predict_checkpoint": False,
        "boltz_local_adapter_policy_path": payload.get("boltz_local_adapter_policy_path"),
        "boltz_checkpoint_path": payload.get("boltz_checkpoint_path"),
        "v_phi_model_path": payload.get("v_phi_model_path"),
        "v_phi_model_sha256": payload.get("v_phi_model_sha256"),
        "v_phi_model_available": False,
        "v_phi_model_validation": None,
        "v_phi_model_unavailable_reason": None,
        "v_phi_backend_contract": payload.get("v_phi_backend_contract"),
        "v_phi_direct_boltz_generation_supported": False,
        "rerank_policy_path": payload.get("rerank_policy_path"),
        "rerank_policy_status": payload.get("rerank_policy_status"),
        "rerank_policy_rule_count": payload.get("rerank_policy_rule_count"),
        "rerank_policy_available": bool(payload.get("rerank_policy_available", False)),
        "rerank_used": False,
        "rerank_application_status": "not_discovered",
        "rerank_unavailable_reason": None,
    }
    checkpoint = payload.get("adapter_checkpoint_path")
    if checkpoint:
        checkpoint_summary = _learning_update_adapter_checkpoint_summary(ctx, payload)
        used["adapter_checkpoint_validation"] = checkpoint_summary.get("validation")
        if checkpoint_summary.get("available"):
            updated["boltz_adapter_checkpoint_path"] = checkpoint_summary.get("checkpoint_path")
            updated["boltz_adapter_checkpoint_sha256"] = checkpoint_summary.get("checkpoint_sha256")
            updated["boltz_adapter_checkpoint_validation"] = checkpoint_summary.get("validation")
            updated["boltz_local_adapter_policy_path"] = (
                checkpoint_summary.get("checkpoint_path")
                if checkpoint_summary.get("workflow_local_adapter_checkpoint")
                else None
            )
            updated["boltz_local_adapter_policy_sha256"] = (
                checkpoint_summary.get("checkpoint_sha256")
                if checkpoint_summary.get("workflow_local_adapter_checkpoint")
                else None
            )
            if checkpoint_summary.get("boltz_predict_checkpoint_arg_allowed"):
                updated["boltz_checkpoint_path"] = checkpoint_summary.get("checkpoint_path")
                updated["boltz_checkpoint_sha256"] = checkpoint_summary.get("checkpoint_sha256")
                used["adapter_used_as_boltz_predict_checkpoint"] = True
            else:
                updated["boltz_checkpoint_path"] = None
                updated["boltz_checkpoint_sha256"] = None
            used["adapter_checkpoint_path"] = checkpoint_summary.get("checkpoint_path")
            used["adapter_checkpoint_sha256"] = checkpoint_summary.get("checkpoint_sha256")
            used["adapter_checkpoint_available"] = True
            used["adapter_checkpoint_usage"] = checkpoint_summary.get("usage")
            used["adapter_direct_boltz_predict_checkpoint_compatible"] = bool(checkpoint_summary.get("direct_boltz_predict_checkpoint_compatible"))
            used["adapter_native_boltz_checkpoint"] = bool(checkpoint_summary.get("native_boltz_checkpoint"))
            used["boltz_local_adapter_policy_path"] = updated.get("boltz_local_adapter_policy_path")
            used["boltz_checkpoint_path"] = updated.get("boltz_checkpoint_path")
        else:
            used["adapter_checkpoint_available"] = False
            used["adapter_checkpoint_unavailable_reason"] = checkpoint_summary.get("reason")
    v_phi_model = payload.get("v_phi_model_path")
    if v_phi_model:
        v_phi_summary = _learning_update_v_phi_model_summary(ctx, payload)
        used["v_phi_model_validation"] = v_phi_summary.get("validation")
        if v_phi_summary.get("available"):
            updated["v_phi_model_path"] = v_phi_summary.get("model_path")
            updated["v_phi_model_sha256"] = v_phi_summary.get("model_sha256")
            used["v_phi_model_path"] = v_phi_summary.get("model_path")
            used["v_phi_model_sha256"] = v_phi_summary.get("model_sha256")
            used["v_phi_model_available"] = True
            used["v_phi_backend_contract"] = v_phi_summary.get("backend_contract")
            used["v_phi_direct_boltz_generation_supported"] = bool(v_phi_summary.get("direct_boltz_generation_supported"))
        else:
            used["v_phi_model_available"] = False
            used["v_phi_model_unavailable_reason"] = v_phi_summary.get("reason")
    policy_summary = _learning_update_policy_summary(ctx, payload)
    if policy_summary.get("available"):
        updated["rerank_policy_path"] = policy_summary.get("rerank_policy_path")
        updated["rerank_policy_status"] = policy_summary.get("rerank_policy_status")
        updated["rerank_policy_rule_count"] = policy_summary.get("rerank_policy_rule_count")
        updated["rerank_policy_available"] = True
        updated["rerank_used"] = False
        updated["rerank_application_status"] = "discovered_pending_generation_application"
        updated["rerank_unavailable_reason"] = None
        used.update(
            {
                "rerank_policy_path": policy_summary.get("rerank_policy_path"),
                "rerank_policy_status": policy_summary.get("rerank_policy_status"),
                "rerank_policy_rule_count": policy_summary.get("rerank_policy_rule_count"),
                "rerank_policy_schema_version": policy_summary.get("rerank_policy_schema_version"),
                "rerank_policy_validation": policy_summary.get("rerank_policy_validation"),
                "rerank_policy_available": True,
                "rerank_used": False,
                "rerank_application_status": "discovered_pending_generation_application",
                "rerank_unavailable_reason": None,
            }
        )
    elif payload.get("rerank_policy_path") or payload.get("rerank_policy_status"):
        updated["rerank_policy_path"] = payload.get("rerank_policy_path")
        updated["rerank_policy_status"] = payload.get("rerank_policy_status") or "policy_unavailable"
        updated["rerank_policy_rule_count"] = payload.get("rerank_policy_rule_count")
        updated["rerank_policy_available"] = False
        updated["rerank_used"] = False
        updated["rerank_application_status"] = "policy_unavailable"
        updated["rerank_unavailable_reason"] = policy_summary.get("reason") or "rerank policy is unavailable"
        used.update(
            {
                "rerank_policy_path": payload.get("rerank_policy_path"),
                "rerank_policy_status": payload.get("rerank_policy_status") or "policy_unavailable",
                "rerank_policy_rule_count": payload.get("rerank_policy_rule_count"),
                "rerank_policy_available": False,
                "rerank_used": False,
                "rerank_application_status": "policy_unavailable",
                "rerank_unavailable_reason": updated["rerank_unavailable_reason"],
            }
        )
    updated["last_learning_update_used"] = used
    ctx.update_run_settings(**updated)
    append_agent_log(
        ctx.agent_log_path,
        "StructureGeneratorAgent",
        "learning_update_applied",
        (
            f"iteration={iteration} source={relative_path} closure={payload.get('learning_closure_status')} "
            f"adapter={used.get('adapter_checkpoint_path') if used.get('adapter_checkpoint_available') else 'none'} "
            f"rerank_policy={used.get('rerank_policy_path') or 'none'} rerank_used={used.get('rerank_used')}"
        ),
    )
    return updated, used


def _latest_learning_update(ctx: RunContext, before_iteration: int) -> tuple[dict, str] | None:
    """Find the latest successful learning update before an iteration.

    Args:
        ctx: Active run context.
        before_iteration: Current generation iteration.

    Returns:
        Payload and relative path, or None.
    """

    root = ctx.run_dir / "artifacts" / "learning"
    candidates = []
    for path in sorted(root.glob("iter_*/learning_update_manifest.json")):
        try:
            source_iteration = int(path.parent.name.split("_")[-1])
        except Exception:
            continue
        if source_iteration >= before_iteration:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if payload.get("learning_closure_status") == "learning_not_closed":
            continue
        if not _learning_update_has_usable_signal(ctx, payload):
            continue
        candidates.append((source_iteration, payload, str(path.relative_to(ctx.run_dir))))
    if not candidates:
        return None
    _, payload, relative_path = sorted(candidates, key=lambda item: item[0])[-1]
    return payload, relative_path


def _learning_update_has_usable_signal(ctx: RunContext, payload: dict) -> bool:
    """Return whether a learning update can influence the next generation.

    Args:
        ctx: Active run context.
        payload: Parsed `learning_update_manifest.json` payload.

    Returns:
        True when an adapter checkpoint, V_phi model, or available rerank
        policy is recorded and locally usable.
    """

    if _learning_update_adapter_checkpoint_summary(ctx, payload).get("available"):
        return True
    v_phi_summary = _learning_update_v_phi_model_summary(ctx, payload)
    if v_phi_summary.get("available") and v_phi_summary.get("direct_boltz_generation_supported"):
        return True
    return bool(_learning_update_policy_summary(ctx, payload).get("available"))


def _learning_update_adapter_checkpoint_summary(ctx: RunContext, payload: dict) -> dict:
    """Validate adapter checkpoint provenance from a learning update.

    Args:
        ctx: Active run context.
        payload: Parsed `learning_update_manifest.json` payload.

    Returns:
        Serializable checkpoint summary with `available` and diagnostics.
    """

    checkpoint = payload.get("adapter_checkpoint_path")
    sha256 = payload.get("adapter_checkpoint_sha256")
    validation = validate_adapter_checkpoint(checkpoint, expected_sha256=sha256, run_dir=ctx.run_dir)
    usage = inspect_boltz_checkpoint_usage(checkpoint, expected_sha256=sha256, run_dir=ctx.run_dir)
    if not validation.get("valid"):
        return {
            "available": False,
            "checkpoint_path": checkpoint,
            "checkpoint_sha256": sha256,
            "validation": validation,
            "usage": usage,
            "reason": validation.get("blocker") or "adapter checkpoint is not locally usable",
        }
    return {
        "available": True,
        "checkpoint_path": validation.get("run_relative_path") or validation.get("resolved_path"),
        "checkpoint_sha256": validation.get("sha256"),
        "validation": validation,
        "usage": usage,
        "workflow_local_adapter_checkpoint": bool(usage.get("workflow_local_adapter_checkpoint")),
        "native_boltz_checkpoint": bool(usage.get("native_boltz_checkpoint")),
        "direct_boltz_predict_checkpoint_compatible": bool(usage.get("direct_boltz_predict_checkpoint_compatible")),
        "boltz_predict_checkpoint_arg_allowed": bool(usage.get("boltz_predict_checkpoint_arg_allowed")),
    }


def _learning_update_v_phi_model_summary(ctx: RunContext, payload: dict) -> dict:
    """Validate V_phi model provenance from a learning update.

    Args:
        ctx: Active run context.
        payload: Parsed `learning_update_manifest.json` payload.

    Returns:
        Serializable V_phi model summary with `available` and diagnostics.
    """

    model_path = payload.get("v_phi_model_path")
    model_sha256 = payload.get("v_phi_model_sha256")
    backend_contract = payload.get("v_phi_backend_contract") if isinstance(payload.get("v_phi_backend_contract"), dict) else {}
    direct_supported = bool(backend_contract.get("custom_v_phi_model_file_consumed_by_boltz"))
    resolved_path = None
    if model_path:
        path = Path(str(model_path)).expanduser()
        resolved_path = path if path.is_absolute() else ctx.run_dir / path
    validation = validate_local_v_phi_model(resolved_path, expected_sha256=model_sha256)
    if not validation.get("valid"):
        return {
            "available": False,
            "model_path": model_path,
            "model_sha256": model_sha256,
            "validation": validation,
            "backend_contract": backend_contract,
            "direct_boltz_generation_supported": direct_supported,
            "reason": validation.get("blocker") or "V_phi model is not locally usable",
        }
    return {
        "available": True,
        "model_path": validation.get("resolved_path"),
        "model_sha256": validation.get("sha256"),
        "validation": validation,
        "backend_contract": backend_contract,
        "direct_boltz_generation_supported": direct_supported,
    }


def _learning_update_policy_summary(ctx: RunContext, payload: dict) -> dict:
    """Validate and summarize rerank policy provenance from a learning update.

    Args:
        ctx: Active run context.
        payload: Parsed `learning_update_manifest.json` payload.

    Returns:
        Serializable policy summary with `available` and, when unavailable,
        a diagnostic `reason`.
    """

    policy_path = payload.get("rerank_policy_path") or (payload.get("rerank_policy") or {}).get("rerank_policy_path")
    status = payload.get("rerank_policy_status") or (payload.get("rerank_policy") or {}).get("rerank_policy_status")
    rule_count = payload.get("rerank_policy_rule_count") or (payload.get("rerank_policy") or {}).get("rerank_policy_rule_count")
    if status != "policy_available":
        return {
            "available": False,
            "rerank_policy_path": policy_path,
            "rerank_policy_status": status,
            "rerank_policy_rule_count": rule_count,
            "reason": "rerank policy status is not policy_available",
        }
    if int(rule_count or 0) <= 0:
        return {
            "available": False,
            "rerank_policy_path": policy_path,
            "rerank_policy_status": status,
            "rerank_policy_rule_count": rule_count,
            "reason": "rerank policy has no rules",
        }
    if not policy_path:
        return {
            "available": False,
            "rerank_policy_status": status,
            "rerank_policy_rule_count": rule_count,
            "reason": "rerank policy path is missing",
        }
    resolved_path = Path(str(policy_path)).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = ctx.run_dir / resolved_path
    if not resolved_path.exists() or resolved_path.stat().st_size == 0:
        return {
            "available": False,
            "rerank_policy_path": policy_path,
            "rerank_policy_status": status,
            "rerank_policy_rule_count": rule_count,
            "reason": f"rerank policy artifact is missing or empty: {policy_path}",
        }
    try:
        policy_payload = json.loads(resolved_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "available": False,
            "rerank_policy_path": policy_path,
            "rerank_policy_status": status,
            "rerank_policy_rule_count": rule_count,
            "reason": f"failed to parse rerank policy artifact: {type(exc).__name__}: {exc}",
        }
    validation_errors = validate_policy_artifact(policy_payload)
    if validation_errors:
        return {
            "available": False,
            "rerank_policy_path": policy_path,
            "rerank_policy_status": status,
            "rerank_policy_rule_count": rule_count,
            "rerank_policy_validation": {"schema_valid": False, "errors": validation_errors},
            "reason": "rerank policy artifact failed schema validation",
        }
    return {
        "available": True,
        "rerank_policy_path": str(policy_path),
        "rerank_policy_schema_version": policy_payload.get("schema_version"),
        "rerank_policy_status": policy_payload.get("status"),
        "rerank_policy_rule_count": len(policy_payload.get("rules", [])),
        "rerank_policy_validation": {"schema_valid": True, "errors": []},
    }


# End of file: workflow stage for structure generation and blocker reporting.
