from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / ".tool"))
    sys.path.insert(0, str(repo_root))
    from venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
    from agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded
else:
    repo_root = Path(__file__).resolve().parents[2]
    from project_tool.venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
    from project_tool.agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded

ensure_project_tool_loaded()
ensure_project_agents_loaded()

from project_tool.cli.common import build_agent, build_llm_runtime, default_training_wrapper_command  # noqa: E402
from project_tool.runtime.core.continuation import (  # noqa: E402
    build_continuation_context,
    find_incomplete_iteration,
    find_latest_completed_iteration,
    find_latest_iteration,
    next_continuation_index,
)
from project_tool.runtime.core.db import count_rows, latest_artifact_path, update_run_status  # noqa: E402
from project_tool.runtime.core.agent_log import append_agent_log  # noqa: E402
from project_tool.runtime.core.run_context import RunContext  # noqa: E402
from project_tool.runtime.core.status import update_status  # noqa: E402
from project_tool.runtime.core.time import utc_now  # noqa: E402
from project_tool.runtime.core.artifact_io import write_artifact  # noqa: E402


STANDARD_TRAINING_PIPELINES = {
    "active_md_research_v1",
    "autonomous_research_v1",
    "manager_replan_v1",
    "manager_replan_light",
}


def run(args: argparse.Namespace) -> int:
    """Continue an existing research run in place.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Process exit code.
    """

    ctx = RunContext.from_cwd(args.run_id)
    if not ctx.run_dir.exists():
        raise FileNotFoundError(f"run directory does not exist: {ctx.run_dir}")
    if not (ctx.config_dir / "task.json").exists():
        raise FileNotFoundError(f"cannot continue run without config/task.json: {ctx.run_dir}")
    ctx.ensure_layout()
    if args.resume_only and args.continuation_iterations != 1:
        raise ValueError("--resume-only resumes exactly one interrupted iteration; do not combine it with --continuation-iterations.")
    if args.md_traj_review_mode and args.continuation_iterations != 1:
        raise ValueError("--MD_traj_review_mode is a single-iteration review/training mode; use --continuation-iterations 1.")
    if args.md_traj_review_mode and args.resume_only:
        raise ValueError("--MD_traj_review_mode creates a new review iteration and cannot be combined with --resume-only.")

    latest_iteration = find_latest_iteration(ctx.run_dir)
    latest_completed_iteration = find_latest_completed_iteration(ctx.run_dir)
    incomplete_iteration = find_incomplete_iteration(ctx.run_dir)
    resume_incomplete_iteration = incomplete_iteration is not None
    if args.md_traj_review_mode and resume_incomplete_iteration:
        raise ValueError("Refusing --MD_traj_review_mode while an incomplete iteration exists; resume or finish it first.")
    start_iteration = incomplete_iteration if resume_incomplete_iteration else max(1, latest_iteration + 1)
    if args.resume_only and not resume_incomplete_iteration:
        print(f"no incomplete iteration found for run {ctx.run_id}; nothing to resume")
        return 0
    continuation_index = next_continuation_index(ctx.run_dir)
    continuation_label = f"continuation_{continuation_index:03d}"
    previous_settings = ctx.load_run_settings()
    requested_iterations = max(0, int(args.continuation_iterations))
    previous_total_iterations = int(previous_settings.get("iterations", latest_iteration or 1))
    production_training_enabled = args.pipeline in STANDARD_TRAINING_PIPELINES
    if args.resume_only:
        continuation_iterations = 1 if resume_incomplete_iteration else 0
    elif resume_incomplete_iteration and requested_iterations > 0:
        remaining_original_budget = max(1, previous_total_iterations - start_iteration + 1)
        continuation_iterations = max(requested_iterations, remaining_original_budget)
    else:
        continuation_iterations = requested_iterations
    resumed_iteration_budget = 1 if resume_incomplete_iteration and continuation_iterations > 0 else 0
    new_iteration_budget = max(0, continuation_iterations - resumed_iteration_budget)
    end_iteration = start_iteration + continuation_iterations - 1
    settings_update = {
        "continuation_mode": True,
        "continuation_label": continuation_label,
        "continuation_started_at": utc_now(),
        "continuation_reason": args.reason,
        "resume_only": bool(args.resume_only),
        "continuation_mode_kind": "resume_interrupted_iteration" if args.resume_only else "continue_after_feedback",
        "md_traj_review_mode": bool(args.md_traj_review_mode),
        "continuation_feedback_file": args.feedback_file,
        "continuation_findings_file": args.findings_file,
        "previous_latest_iteration": latest_iteration,
        "previous_latest_completed_iteration": latest_completed_iteration,
        "resume_incomplete_iteration": resume_incomplete_iteration,
        "resume_iteration": incomplete_iteration,
        "continuation_start_iteration": start_iteration,
        "requested_continuation_iterations": requested_iterations,
        "effective_continuation_iterations": continuation_iterations,
        "iterations": max(previous_total_iterations, end_iteration if continuation_iterations else latest_iteration),
        "current_iteration": start_iteration if continuation_iterations else max(1, latest_iteration),
    }
    if args.md_traj_review_mode:
        settings_update["enable_boltz_finetune"] = True
        settings_update["enable_v_phi"] = True
    if production_training_enabled or args.md_traj_review_mode:
        settings_update["boltz_train_command"] = previous_settings.get("boltz_train_command") or default_training_wrapper_command("train_boltz.py")
        settings_update["v_phi_train_command"] = previous_settings.get("v_phi_train_command") or default_training_wrapper_command("train_v_phi.py")
    if production_training_enabled:
        if "enable_boltz_finetune" not in previous_settings:
            settings_update["enable_boltz_finetune"] = True
        if "enable_v_phi" not in previous_settings:
            settings_update["enable_v_phi"] = True
    if args.enable_trajectory_analysis_auto_execute:
        settings_update["trajectory_analysis_auto_execute"] = True
    elif args.disable_trajectory_analysis_auto_execute:
        settings_update["trajectory_analysis_auto_execute"] = False
    elif not resume_incomplete_iteration and "trajectory_analysis_auto_execute" not in previous_settings:
        settings_update["trajectory_analysis_auto_execute"] = True
    if resume_incomplete_iteration:
        settings_update["resume_from_interrupted_iteration"] = True
        settings_update["resume_iteration"] = incomplete_iteration
        settings_update["resume_new_iteration_budget"] = new_iteration_budget
    if args.boltz_use_msa_server and args.boltz_no_msa_server:
        raise ValueError("Use only one of --boltz-use-msa-server or --boltz-no-msa-server.")
    if args.boltz_no_kernels and args.boltz_use_kernels:
        raise ValueError("Use only one of --boltz-no-kernels or --boltz-use-kernels.")
    allow_resume_overrides = (not resume_incomplete_iteration) or bool(args.allow_resume_overrides)
    if not allow_resume_overrides:
        _reject_resume_overrides(args)
    if allow_resume_overrides:
        _apply_cli_overrides(args, settings_update)
        cli_override_values = _collect_cli_override_values(args)
        settings_update["explicit_cli_override_keys"] = sorted(cli_override_values)
        settings_update["explicit_cli_override_values"] = cli_override_values
        settings_update["cli_override_protection"] = {
            "schema_version": "continuation-cli-override-protection-v1",
            "continuation_label": continuation_label,
            "start_iteration": start_iteration,
            "end_iteration": end_iteration if continuation_iterations else start_iteration,
            "keys": sorted(cli_override_values),
            "values": cli_override_values,
            "scope": "continuation",
        }
    settings_update["resume_cli_overrides_allowed"] = allow_resume_overrides
    ctx.update_run_settings(**settings_update)

    continuation_context = build_continuation_context(
        ctx,
        feedback_file=args.feedback_file,
        findings_file=args.findings_file,
    )
    continuation_context["requested_pipeline"] = args.pipeline
    continuation_context["md_traj_review_mode"] = bool(args.md_traj_review_mode)
    continuation_context["requested_continuation_iterations"] = requested_iterations
    continuation_context["effective_continuation_iterations"] = continuation_iterations
    continuation_context["resume_plan"] = {
        "resume_incomplete_iteration": resume_incomplete_iteration,
        "resume_iteration": incomplete_iteration,
        "latest_iteration": latest_iteration,
        "latest_completed_iteration": latest_completed_iteration,
        "start_iteration": start_iteration,
        "target_end_iteration": end_iteration if continuation_iterations else latest_iteration,
        "new_iteration_budget": new_iteration_budget,
        "preserve_existing_settings": True,
        "skip_replan_before_resume": resume_incomplete_iteration,
        "resume_only": bool(args.resume_only),
        "post_resume_new_iteration_budget": new_iteration_budget,
    }
    request_artifact = write_artifact(
        ctx,
        "orchestration.continuation_request",
        f"artifacts/orchestration/continuation_request_{continuation_index:03d}.json",
        json.dumps(continuation_context, ensure_ascii=False, indent=2),
        "ContinuationCLI",
    )

    llm_runtime = build_llm_runtime(args)
    final_status = "succeeded"
    last_llm_error = None
    try:
        final_status, last_llm_error = _run_continuation_pipeline(
            ctx=ctx,
            llm_runtime=llm_runtime,
            pipeline=args.pipeline,
            continuation_iterations=continuation_iterations,
            start_iteration=start_iteration,
            skip_pre_agents=resume_incomplete_iteration,
            package_submission_after_iterations=not bool(args.resume_only),
            md_traj_review_mode=bool(args.md_traj_review_mode),
        )
        update_status(
            ctx.status_path,
            status=final_status,
            current_stage="complete",
            pipeline=f"continue:{args.pipeline}",
            md_traj_review_mode=bool(args.md_traj_review_mode),
            continuation_request=request_artifact.path,
            continuation_start_iteration=start_iteration,
            continuation_iterations=continuation_iterations,
            artifact_count=count_rows(ctx.db_path, "artifacts"),
            message_count=count_rows(ctx.db_path, "agent_messages"),
            latest_report=latest_artifact_path(ctx.db_path, "report"),
            llm_mode=llm_runtime.settings.mode,
            model=llm_runtime.settings.model,
            last_llm_error=last_llm_error,
        )
        update_run_status(ctx.db_path, ctx.run_id, final_status, utc_now())
    except Exception as exc:
        update_status(
            ctx.status_path,
            status="failed",
            latest_error=str(exc),
            pipeline=f"continue:{args.pipeline}",
            continuation_request=request_artifact.path,
            llm_mode=llm_runtime.settings.mode,
            model=llm_runtime.settings.model,
            last_llm_error=str(exc),
        )
        update_run_status(ctx.db_path, ctx.run_id, "failed", utc_now())
        raise
    print(f"run continued: {ctx.run_dir}")
    return 0


def _run_continuation_pipeline(
    ctx: RunContext,
    llm_runtime,
    pipeline: str,
    continuation_iterations: int,
    start_iteration: int,
    skip_pre_agents: bool = False,
    package_submission_after_iterations: bool = True,
    md_traj_review_mode: bool = False,
) -> tuple[str, str | None]:
    """Execute the continuation stage sequence.

    Args:
        ctx: Existing run context.
        llm_runtime: Configured LLM runtime.
        pipeline: Continuation pipeline name.
        continuation_iterations: Number of new iteration loops to run.
        start_iteration: First new iteration number.
        skip_pre_agents: Whether to skip replan stages and resume directly
            inside the iteration loop.
        package_submission_after_iterations: Whether to package submissions
            after the loop. Disabled for pure interrupted-iteration resume.
        md_traj_review_mode: Whether to run the historical MD review/training
            pipeline instead of new generation and new MD.

    Returns:
        Final status and optional last LLM fallback/error string.
    """

    final_status = "succeeded"
    last_llm_error = None
    if not skip_pre_agents and not md_traj_review_mode:
        for agent_name in _pre_agents(pipeline):
            status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
            last_llm_error = llm_error or last_llm_error
            if status != "succeeded":
                final_status = status
            if status == "blocked":
                return "blocked", last_llm_error

    if continuation_iterations > 0:
        total_iterations = start_iteration + continuation_iterations - 1
        for iteration in range(start_iteration, total_iterations + 1):
            ctx.update_run_settings(current_iteration=iteration, iterations=total_iterations)
            agent_names = _md_traj_review_iteration_agents() if md_traj_review_mode else _iteration_agents(pipeline)
            for agent_name in agent_names:
                if (
                    not md_traj_review_mode
                    and agent_name == "StrategyRevisionAgent"
                    and _prepare_convergence_gate_stop(ctx, iteration)
                ):
                    append_agent_log(
                        ctx.agent_log_path,
                        "ContinuationCLI",
                        "stage_skipped_by_convergence_gate",
                        f"iteration={iteration} skipped={agent_name}",
                    )
                    continue
                status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
                last_llm_error = llm_error or last_llm_error
                if status != "succeeded":
                    final_status = status
                if status == "blocked":
                    return "blocked", last_llm_error
                if (
                    not md_traj_review_mode
                    and agent_name == "IterationAgent"
                    and _convergence_gate_stop_requested(ctx, iteration)
                ):
                    append_agent_log(
                        ctx.agent_log_path,
                        "ContinuationCLI",
                        "convergence_early_stop",
                        f"iteration={iteration} gate_decision=stop",
                    )
                    break
            if not md_traj_review_mode and _convergence_gate_stop_requested(ctx, iteration):
                break

    post_agents = _md_traj_review_post_agents() if md_traj_review_mode else _post_agents(
        pipeline,
        continuation_iterations,
        package_submission_after_iterations,
    )
    for agent_name in post_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error
    return final_status, last_llm_error


def _run_agent(ctx: RunContext, llm_runtime, agent_name: str) -> tuple[str, str | None]:
    """Run a single workflow stage and extract LLM fallback metadata.

    Args:
        ctx: Active run context.
        llm_runtime: Configured LLM runtime.
        agent_name: Registered stage public name.

    Returns:
        Stage status and optional LLM fallback reason.
    """

    if _reuse_completed_interrupted_stage(ctx, agent_name):
        return "succeeded", None
    result = build_agent(agent_name, llm_runtime=llm_runtime).execute(ctx)
    llm_meta = result.metadata.get("llm", {})
    llm_error = None
    if llm_meta.get("fallback_reason") and llm_meta.get("fallback_reason") != "llm_mode_off":
        llm_error = llm_meta["fallback_reason"]
    return result.status, llm_error


_RESUME_REUSABLE_STAGE_ARTIFACTS = {
    "StructureGeneratorAgent": [
        "artifacts/experiments/iter_{iteration:03d}/structure_manifest.json",
    ],
    "EvaluatorAgent": [
        "artifacts/experiments/iter_{iteration:03d}/metrics.json",
        "artifacts/experiments/iter_{iteration:03d}/evaluation_report.md",
    ],
    "DatasetBuilderAgent": [
        "artifacts/training/iter_{iteration:03d}/dataset_manifest.json",
        "artifacts/training/iter_{iteration:03d}/dataset_report.md",
    ],
    "ActiveLearningStrategyAgent": [
        "artifacts/active_learning/iter_{iteration:03d}/md_query_batch.json",
        "artifacts/md/iter_{iteration:03d}/md_coverage_report.json",
    ],
    "MDProtocolAgent": [
        "artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json",
        "artifacts/md/iter_{iteration:03d}/md_protocol_report.md",
    ],
    "GromacsJobAgent": [
        "artifacts/md/iter_{iteration:03d}/md_run_summary.json",
    ],
    "MDAnalysisAgent": [
        "artifacts/md/iter_{iteration:03d}/md_analysis_summary.json",
        "artifacts/physical_labels/iter_{iteration:03d}/physical_labels.jsonl",
        "artifacts/physical_labels/iter_{iteration:03d}/label_quality_report.md",
    ],
    "TrajectoryAnalysisAgent": [
        "artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_manifest.json",
        "artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_decision.json",
        "artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_schedule.json",
        "artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_execution.json",
    ],
    "PhysicalLabelAgent": [
        "artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.json",
        "artifacts/physical_labels/iter_{iteration:03d}/physical_label_summary.md",
        "artifacts/physical_labels/iter_{iteration:03d}/physical_labels_merged.jsonl",
        "artifacts/physical_labels/iter_{iteration:03d}/physical_label_trajectory_merge.json",
    ],
    "ConformationEvidenceAgent": [
        "artifacts/conformation/iter_{iteration:03d}/conformation_evidence.json",
        "artifacts/conformation/iter_{iteration:03d}/conformation_report.md",
    ],
    "ConvergenceAnalysisAgent": [
        "artifacts/convergence/iter_{iteration:03d}/convergence_summary.json",
        "artifacts/convergence/iter_{iteration:03d}/feature_matrix.json",
        "artifacts/convergence/iter_{iteration:03d}/convergence_report.md",
        "artifacts/convergence/iter_{iteration:03d}/convergence_gate.json",
    ],
    "StrategyRevisionAgent": [
        "artifacts/planning/strategy_revision_iter_{iteration:03d}.json",
        "artifacts/planning/strategy_revision_iter_{iteration:03d}.md",
    ],
}


def _reuse_completed_interrupted_stage(ctx: RunContext, agent_name: str) -> bool:
    """Reuse completed stage artifacts during interrupted-iteration resume.

    Args:
        ctx: Active run context.
        agent_name: Public stage name about to run.

    Returns:
        True when the stage was already completed for the interrupted iteration.
    """

    settings = ctx.load_run_settings()
    if not bool(settings.get("resume_from_interrupted_iteration")):
        return False
    iteration = int(settings.get("current_iteration", 0) or 0)
    resume_iteration = int(settings.get("resume_iteration", 0) or 0)
    if iteration <= 0 or iteration != resume_iteration:
        return False
    artifacts = _RESUME_REUSABLE_STAGE_ARTIFACTS.get(agent_name)
    if not artifacts:
        return False
    paths = [ctx.run_dir / template.format(iteration=iteration) for template in artifacts]
    if not all(_artifact_complete(path) for path in paths):
        return False
    if agent_name == "StructureGeneratorAgent" and not _structure_manifest_complete(ctx, iteration):
        return False
    if agent_name == "GromacsJobAgent" and not _md_run_summary_complete(ctx, iteration):
        return False
    _apply_resume_reuse_settings(ctx, agent_name, iteration)
    ctx.mark_agent_executed(agent_name, status="resume_reused")
    append_agent_log(
        ctx.agent_log_path,
        agent_name,
        "resume_stage_reused",
        f"iteration={iteration} reused_existing_artifacts={','.join(str(path.relative_to(ctx.run_dir)) for path in paths)}",
    )
    return True


def _artifact_complete(path: Path) -> bool:
    """Return whether a resume artifact exists and is parseable when needed.

    Args:
        path: Artifact path.

    Returns:
        True for non-empty text artifacts and parseable JSON artifacts.
    """

    if not path.exists() or not path.is_file() or path.stat().st_size == 0:
        return False
    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return False
    return True


def _structure_manifest_complete(ctx: RunContext, iteration: int) -> bool:
    """Validate that an existing structure manifest points to present CIFs.

    Args:
        ctx: Active run context.
        iteration: Interrupted iteration.

    Returns:
        True when all manifest records have non-empty structure files.
    """

    manifest_path = ctx.run_dir / f"artifacts/experiments/iter_{iteration:03d}/structure_manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    records = payload.get("records", [])
    if not records:
        return False
    for record in records:
        cif_path = record.get("cif_path")
        if not cif_path:
            return False
        path = ctx.run_dir / str(cif_path)
        if not path.exists() or not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def _md_run_summary_complete(ctx: RunContext, iteration: int) -> bool:
    """Validate that an existing MD run summary accounts for protocol jobs.

    Args:
        ctx: Active run context.
        iteration: Interrupted iteration.

    Returns:
        True when the summary has terminal job records for the protocol bundle.
    """

    summary_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_run_summary.json"
    protocol_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else {}
    except Exception:
        return False
    summary_jobs = summary.get("jobs", [])
    protocol_jobs = protocol.get("jobs", [])
    if protocol_jobs and len(summary_jobs) < len(protocol_jobs):
        return False
    terminal = {"succeeded", "failed", "skipped"}
    return all(str(job.get("status")) in terminal for job in summary_jobs)


def _apply_resume_reuse_settings(ctx: RunContext, agent_name: str, iteration: int) -> None:
    """Replay lightweight settings side effects for reused stages.

    Args:
        ctx: Active run context.
        agent_name: Reused public stage name.
        iteration: Interrupted iteration.

    Returns:
        None.
    """

    if agent_name == "ConformationEvidenceAgent":
        payload = _read_json(ctx.run_dir / f"artifacts/conformation/iter_{iteration:03d}/conformation_evidence.json", {})
        ctx.update_run_settings(
            last_conformation_state_count=sum(int(item.get("state_count", 0)) for item in payload.get("problem_summaries", [])),
            last_conformation_sampling_sufficient=payload.get("sampling_sufficiency", {}).get("sufficient_for_selection"),
        )
    elif agent_name == "ConvergenceAnalysisAgent":
        payload = _read_json(ctx.run_dir / f"artifacts/convergence/iter_{iteration:03d}/convergence_summary.json", {})
        gate = _read_json(ctx.run_dir / f"artifacts/convergence/iter_{iteration:03d}/convergence_gate.json", {})
        ctx.update_run_settings(
            last_convergence_state_count=payload.get("coverage", {}).get("state_count"),
            last_convergence_gate_decision=gate.get("decision"),
            last_convergence_gate_should_stop=bool(gate.get("should_stop")),
            last_convergence_continue_reason=gate.get("continue_reason"),
            last_convergence_stop_reason=gate.get("stop_reason"),
            last_convergence_gate_path=gate.get("gate_path"),
        )
    elif agent_name == "StrategyRevisionAgent":
        payload = _read_json(ctx.run_dir / f"artifacts/planning/strategy_revision_iter_{iteration:03d}.json", {})
        updates = payload.get("settings_update")
        if isinstance(updates, dict):
            ctx.update_run_settings(**updates)


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON with fallback.

    Args:
        path: JSON path.
        default: Default payload.

    Returns:
        Parsed JSON or default.
    """

    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _prepare_convergence_gate_stop(ctx: RunContext, iteration: int) -> bool:
    """Prepare the active iteration to stop at the convergence gate.

    Args:
        ctx: Active run context.
        iteration: Current iteration.

    Returns:
        True when StrategyRevisionAgent should be skipped and IterationAgent
        should treat this iteration as final.
    """

    if not _convergence_gate_stop_requested(ctx, iteration):
        return False
    settings = ctx.load_run_settings()
    if int(settings.get("iterations", iteration) or iteration) != iteration:
        ctx.update_run_settings(
            iterations=iteration,
            convergence_early_stop_iteration=iteration,
            convergence_early_stop_prepared=True,
        )
    return True


def _convergence_gate_stop_requested(ctx: RunContext, iteration: int) -> bool:
    """Return whether the convergence gate requests early stop.

    Args:
        ctx: Active run context.
        iteration: Current iteration.

    Returns:
        True when a valid gate artifact requests stop and no override disables it.
    """

    settings = ctx.load_run_settings()
    if bool(settings.get("disable_convergence_early_stop")):
        return False
    gate = _read_json(ctx.run_dir / f"artifacts/convergence/iter_{iteration:03d}/convergence_gate.json", {})
    return gate.get("decision") == "stop" and bool(gate.get("should_stop"))


def _apply_cli_overrides(args: argparse.Namespace, settings_update: dict) -> None:
    """Apply user-supplied CLI overrides to run settings.

    Args:
        args: Parsed CLI arguments.
        settings_update: Mutable settings update dictionary.

    Returns:
        None. The dictionary is updated in place.
    """

    if args.generator_backend:
        settings_update["generator_backend"] = args.generator_backend
    if args.target_conformers_per_problem is not None:
        settings_update["target_conformers_per_problem"] = args.target_conformers_per_problem
    if args.boltz_command:
        settings_update["boltz_command"] = args.boltz_command
    if args.boltz_cache_dir:
        settings_update["boltz_cache_dir"] = args.boltz_cache_dir
    if args.boltz_use_msa_server:
        settings_update["boltz_use_msa_server"] = True
    if args.boltz_no_msa_server:
        settings_update["boltz_use_msa_server"] = False
    if args.boltz_msa_server_url:
        settings_update["boltz_msa_server_url"] = args.boltz_msa_server_url
    if args.boltz_sampling_steps is not None:
        settings_update["boltz_sampling_steps"] = int(args.boltz_sampling_steps)
    if args.boltz_diffusion_samples is not None:
        settings_update["boltz_diffusion_samples"] = int(args.boltz_diffusion_samples)
    if args.boltz_recycling_steps is not None:
        settings_update["boltz_recycling_steps"] = int(args.boltz_recycling_steps)
    if args.boltz_step_scale is not None:
        settings_update["boltz_step_scale"] = float(args.boltz_step_scale)
    if args.boltz_max_sampling_steps is not None:
        settings_update["boltz_max_sampling_steps"] = int(args.boltz_max_sampling_steps)
    if args.boltz_max_diffusion_samples is not None:
        settings_update["boltz_max_diffusion_samples"] = int(args.boltz_max_diffusion_samples)
    if args.disable_boltz_auto_schedule:
        settings_update["boltz_auto_schedule"] = False
    if args.enable_boltz_auto_schedule:
        settings_update["boltz_auto_schedule"] = True
    if args.boltz_checkpoint_path:
        settings_update["boltz_checkpoint_path"] = args.boltz_checkpoint_path
    if args.boltz_timeout_seconds is not None:
        settings_update["boltz_timeout_seconds"] = int(args.boltz_timeout_seconds)
    if args.boltz_no_kernels:
        settings_update["boltz_no_kernels"] = True
    if args.boltz_use_kernels:
        settings_update["boltz_no_kernels"] = False
    if args.gmx_command:
        settings_update["gmx_command"] = args.gmx_command
    if args.gmx_library_path:
        settings_update["gmx_library_path"] = args.gmx_library_path
    if args.md_max_jobs is not None:
        settings_update["md_max_jobs"] = int(args.md_max_jobs)
    if args.md_coverage_policy is not None:
        settings_update["md_coverage_policy"] = args.md_coverage_policy
    if args.md_replicates_per_candidate is not None:
        settings_update["md_replicates_per_candidate"] = int(args.md_replicates_per_candidate)
    if args.md_min_required_coverage_fraction is not None:
        settings_update["md_min_required_coverage_fraction"] = float(args.md_min_required_coverage_fraction)
    if args.md_wait_timeout_seconds is not None:
        settings_update["md_wait_timeout_seconds"] = int(args.md_wait_timeout_seconds)
    if args.md_production_ps is not None:
        settings_update["md_production_ps"] = float(args.md_production_ps)
    if args.md_nvt_ps is not None:
        settings_update["md_nvt_ps"] = float(args.md_nvt_ps)
    if args.md_npt_ps is not None:
        settings_update["md_npt_ps"] = float(args.md_npt_ps)
    if args.md_output_interval_steps is not None:
        settings_update["md_output_interval_steps"] = int(args.md_output_interval_steps)
    if args.md_em_steps is not None:
        settings_update["md_em_steps"] = int(args.md_em_steps)
    if args.enable_boltz_finetune:
        settings_update["enable_boltz_finetune"] = True
    if args.boltz_train_command:
        settings_update["boltz_train_command"] = args.boltz_train_command
    if args.boltz_use_potentials:
        settings_update["boltz_use_potentials"] = True
    if args.boltz_no_potentials:
        settings_update["boltz_use_potentials"] = False
    if args.enable_v_phi:
        settings_update["enable_v_phi"] = True
    if args.disable_v_phi:
        settings_update["enable_v_phi"] = False
    if args.v_phi_model_path:
        settings_update["v_phi_model_path"] = args.v_phi_model_path
    if args.v_phi_train_command:
        settings_update["v_phi_train_command"] = args.v_phi_train_command
    if args.boltz_potential_args:
        settings_update["boltz_potential_args"] = args.boltz_potential_args
    if args.enable_trajectory_analysis_auto_execute:
        settings_update["trajectory_analysis_auto_execute"] = True
    if args.disable_trajectory_analysis_auto_execute:
        settings_update["trajectory_analysis_auto_execute"] = False


def _collect_cli_override_values(args: argparse.Namespace) -> dict:
    """Collect explicit CLI overrides as run-setting keys and values.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Dictionary of settings keys explicitly supplied by the user.
    """

    values = {}
    scalar_specs = [
        ("generator_backend", "generator_backend", str),
        ("target_conformers_per_problem", "target_conformers_per_problem", int),
        ("boltz_command", "boltz_command", str),
        ("boltz_cache_dir", "boltz_cache_dir", str),
        ("boltz_msa_server_url", "boltz_msa_server_url", str),
        ("boltz_sampling_steps", "boltz_sampling_steps", int),
        ("boltz_diffusion_samples", "boltz_diffusion_samples", int),
        ("boltz_recycling_steps", "boltz_recycling_steps", int),
        ("boltz_step_scale", "boltz_step_scale", float),
        ("boltz_max_sampling_steps", "boltz_max_sampling_steps", int),
        ("boltz_max_diffusion_samples", "boltz_max_diffusion_samples", int),
        ("boltz_checkpoint_path", "boltz_checkpoint_path", str),
        ("boltz_timeout_seconds", "boltz_timeout_seconds", int),
        ("gmx_command", "gmx_command", str),
        ("gmx_library_path", "gmx_library_path", str),
        ("md_max_jobs", "md_max_jobs", int),
        ("md_coverage_policy", "md_coverage_policy", str),
        ("md_replicates_per_candidate", "md_replicates_per_candidate", int),
        ("md_min_required_coverage_fraction", "md_min_required_coverage_fraction", float),
        ("md_wait_timeout_seconds", "md_wait_timeout_seconds", int),
        ("md_production_ps", "md_production_ps", float),
        ("md_nvt_ps", "md_nvt_ps", float),
        ("md_npt_ps", "md_npt_ps", float),
        ("md_output_interval_steps", "md_output_interval_steps", int),
        ("md_em_steps", "md_em_steps", int),
        ("boltz_train_command", "boltz_train_command", str),
        ("v_phi_model_path", "v_phi_model_path", str),
        ("v_phi_train_command", "v_phi_train_command", str),
        ("boltz_potential_args", "boltz_potential_args", str),
    ]
    for arg_name, setting_key, converter in scalar_specs:
        value = getattr(args, arg_name)
        if value is not None:
            values[setting_key] = converter(value)
    bool_specs = [
        ("boltz_use_msa_server", "boltz_use_msa_server", True),
        ("boltz_no_msa_server", "boltz_use_msa_server", False),
        ("enable_boltz_auto_schedule", "boltz_auto_schedule", True),
        ("disable_boltz_auto_schedule", "boltz_auto_schedule", False),
        ("boltz_no_kernels", "boltz_no_kernels", True),
        ("boltz_use_kernels", "boltz_no_kernels", False),
        ("enable_boltz_finetune", "enable_boltz_finetune", True),
        ("boltz_use_potentials", "boltz_use_potentials", True),
        ("boltz_no_potentials", "boltz_use_potentials", False),
        ("enable_v_phi", "enable_v_phi", True),
        ("disable_v_phi", "enable_v_phi", False),
        ("enable_trajectory_analysis_auto_execute", "trajectory_analysis_auto_execute", True),
        ("disable_trajectory_analysis_auto_execute", "trajectory_analysis_auto_execute", False),
    ]
    for arg_name, setting_key, value in bool_specs:
        if bool(getattr(args, arg_name)):
            values[setting_key] = value
    return values


def _reject_resume_overrides(args: argparse.Namespace) -> None:
    """Reject generation/runtime overrides during pure interrupted resume.

    Args:
        args: Parsed CLI arguments.

    Returns:
        None.

    Raises:
        ValueError: If a user supplied a setting that would change generation,
            MD, training, or steering behavior for the interrupted iteration.
    """

    override_names = [
        "generator_backend",
        "target_conformers_per_problem",
        "boltz_command",
        "boltz_cache_dir",
        "boltz_use_msa_server",
        "boltz_no_msa_server",
        "boltz_msa_server_url",
        "boltz_sampling_steps",
        "boltz_diffusion_samples",
        "boltz_recycling_steps",
        "boltz_step_scale",
        "boltz_max_sampling_steps",
        "boltz_max_diffusion_samples",
        "enable_boltz_auto_schedule",
        "disable_boltz_auto_schedule",
        "boltz_checkpoint_path",
        "boltz_timeout_seconds",
        "boltz_no_kernels",
        "boltz_use_kernels",
        "gmx_command",
        "gmx_library_path",
        "md_max_jobs",
        "md_coverage_policy",
        "md_replicates_per_candidate",
        "md_min_required_coverage_fraction",
        "md_wait_timeout_seconds",
        "md_production_ps",
        "md_nvt_ps",
        "md_npt_ps",
        "md_output_interval_steps",
        "md_em_steps",
        "enable_boltz_finetune",
        "boltz_train_command",
        "boltz_use_potentials",
        "boltz_no_potentials",
        "enable_v_phi",
        "disable_v_phi",
        "v_phi_model_path",
        "v_phi_train_command",
        "boltz_potential_args",
        "enable_trajectory_analysis_auto_execute",
        "disable_trajectory_analysis_auto_execute",
    ]
    supplied = [name for name in override_names if _override_supplied(args, name)]
    if supplied:
        formatted = ", ".join(f"--{name.replace('_', '-')}" for name in supplied)
        raise ValueError(
            "Refusing to change generation/runtime settings while resuming an incomplete iteration. "
            f"Remove these options for pure resume, or pass --allow-resume-overrides explicitly: {formatted}"
        )


def _override_supplied(args: argparse.Namespace, name: str) -> bool:
    """Return whether a CLI override was supplied.

    Args:
        args: Parsed CLI arguments.
        name: argparse destination name.

    Returns:
        True when a non-default override value is present.
    """

    value = getattr(args, name)
    if isinstance(value, bool):
        return value
    return value is not None


def _pre_agents(pipeline: str) -> list[str]:
    """Return pre-iteration continuation stages.

    Args:
        pipeline: Continuation pipeline name.

    Returns:
        Ordered stage names.
    """

    if pipeline == "manager_replan_v1":
        return [
            "GeneralManagerAgent",
            "LiteratureSearchAgent",
            "PaperReaderAgent",
            "ReferenceRepoAgent",
            "MethodSelectorAgent",
            "PlannerAgent",
            "CodingTaskAgent",
        ]
    if pipeline == "manager_replan_light":
        return ["GeneralManagerAgent", "PlannerAgent", "CodingTaskAgent"]
    raise ValueError(f"unknown continuation pipeline: {pipeline}")


def _iteration_agents(pipeline: str) -> list[str]:
    """Return per-iteration continuation stages.

    Args:
        pipeline: Continuation pipeline name.

    Returns:
        Ordered stage names.
    """

    common = [
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ActiveLearningStrategyAgent",
        "MDProtocolAgent",
        "GromacsJobAgent",
        "MDAnalysisAgent",
        "TrajectoryAnalysisAgent",
        "PhysicalLabelAgent",
        "ConformationEvidenceAgent",
        "DatasetBuilderAgent",
        "BoltzFineTuneAgent",
        "VPhiPotentialAgent",
        "ConvergenceAnalysisAgent",
        "StrategyRevisionAgent",
        "IterationAgent",
    ]
    if pipeline in {"manager_replan_v1", "manager_replan_light"}:
        return common
    raise ValueError(f"unknown continuation pipeline: {pipeline}")


def _md_traj_review_iteration_agents() -> list[str]:
    """Return stages for historical MD trajectory review mode.

    Args:
        None.

    Returns:
        Ordered stage names that do not launch new structure generation or MD.
    """

    return [
        "HistoricalMDTrajectoryReviewAgent",
        "DatasetBuilderAgent",
        "BoltzFineTuneAgent",
        "VPhiPotentialAgent",
        "StrategyRevisionAgent",
        "IterationAgent",
    ]


def _md_traj_review_post_agents() -> list[str]:
    """Return post stages for historical MD trajectory review mode.

    Args:
        None.

    Returns:
        Ordered reporting and curation stage names.
    """

    return ["ReviewerAgent", "ReportWriterAgent", "WorkflowAuditAgent", "KnowledgeCuratorAgent"]


def _post_agents(pipeline: str, continuation_iterations: int, package_submission_after_iterations: bool = True) -> list[str]:
    """Return final continuation stages.

    Args:
        pipeline: Continuation pipeline name.
        continuation_iterations: Number of new iteration loops requested.
        package_submission_after_iterations: Whether to run the packager.

    Returns:
        Ordered stage names.
    """

    if pipeline in {"manager_replan_v1", "manager_replan_light"}:
        agents = ["ReviewerAgent", "ReportWriterAgent", "WorkflowAuditAgent"]
        if continuation_iterations > 0 and package_submission_after_iterations:
            agents.append("SubmissionPackagerAgent")
        agents.append("KnowledgeCuratorAgent")
        return agents
    raise ValueError(f"unknown continuation pipeline: {pipeline}")


def main() -> int:
    """Parse CLI arguments and continue a run.

    Args:
        None.

    Returns:
        Process exit code.
    """

    parser = argparse.ArgumentParser(description="Continue an existing multi-agent research run in place.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pipeline", choices=["manager_replan_v1", "manager_replan_light"], default="manager_replan_v1")
    parser.add_argument("--continuation-iterations", type=int, default=1)
    parser.add_argument("--feedback-file", default="temp_prompt.md")
    parser.add_argument("--findings-file", default=".review/workflow_findings.json")
    parser.add_argument("--reason", default="score_feedback_replan")
    parser.add_argument("--resume-only", action="store_true")
    parser.add_argument("--allow-resume-overrides", action="store_true")
    parser.add_argument("--MD_traj_review_mode", "--md-traj-review-mode", dest="md_traj_review_mode", action="store_true")
    parser.add_argument("--llm-mode", choices=["off", "optional", "required"], default="optional")
    parser.add_argument("--model", default=None)
    parser.add_argument("--disable-tracing", action="store_true")
    parser.add_argument("--generator-backend", choices=["baseline", "esmfold", "afdb", "af3", "boltz"], default=None)
    parser.add_argument("--target-conformers-per-problem", type=int, default=None)
    parser.add_argument("--boltz-command", default=None)
    parser.add_argument("--boltz-cache-dir", default=None)
    parser.add_argument("--boltz-use-msa-server", action="store_true")
    parser.add_argument("--boltz-no-msa-server", action="store_true")
    parser.add_argument("--boltz-msa-server-url", default=None)
    parser.add_argument("--boltz-sampling-steps", type=int, default=None)
    parser.add_argument("--boltz-diffusion-samples", type=int, default=None)
    parser.add_argument("--boltz-recycling-steps", type=int, default=None)
    parser.add_argument("--boltz-step-scale", type=float, default=None)
    parser.add_argument("--boltz-max-sampling-steps", type=int, default=None)
    parser.add_argument("--boltz-max-diffusion-samples", type=int, default=None)
    parser.add_argument("--enable-boltz-auto-schedule", action="store_true")
    parser.add_argument("--disable-boltz-auto-schedule", action="store_true")
    parser.add_argument("--boltz-checkpoint-path", default=None)
    parser.add_argument("--boltz-timeout-seconds", type=int, default=None)
    parser.add_argument("--boltz-no-kernels", action="store_true")
    parser.add_argument("--boltz-use-kernels", action="store_true")
    parser.add_argument("--gmx-command", default=None)
    parser.add_argument("--gmx-library-path", default=None)
    parser.add_argument("--md-max-jobs", type=int, default=None)
    parser.add_argument("--md-coverage-policy", choices=["all_valid_candidates", "top_k"], default=None)
    parser.add_argument("--md-replicates-per-candidate", type=int, default=None)
    parser.add_argument("--md-min-required-coverage-fraction", type=float, default=None)
    parser.add_argument("--md-wait-timeout-seconds", type=int, default=None)
    parser.add_argument("--md-production-ps", type=float, default=None)
    parser.add_argument("--md-nvt-ps", type=float, default=None)
    parser.add_argument("--md-npt-ps", type=float, default=None)
    parser.add_argument("--md-output-interval-steps", type=int, default=None)
    parser.add_argument("--md-em-steps", type=int, default=None)
    parser.add_argument("--enable-trajectory-analysis-auto-execute", action="store_true")
    parser.add_argument("--disable-trajectory-analysis-auto-execute", action="store_true")
    parser.add_argument("--enable-boltz-finetune", action="store_true")
    parser.add_argument("--boltz-train-command", default=None)
    parser.add_argument("--boltz-use-potentials", action="store_true")
    parser.add_argument("--boltz-no-potentials", action="store_true")
    parser.add_argument("--enable-v-phi", action="store_true")
    parser.add_argument("--disable-v-phi", action="store_true")
    parser.add_argument("--v-phi-model-path", default=None)
    parser.add_argument("--v-phi-train-command", default=None)
    parser.add_argument(
        "--boltz-potential-args",
        default=None,
        help="Advanced optional Boltz CLI args template for custom Boltz builds; standard Boltz uses --boltz-use-potentials without extra args.",
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: resumes existing runs with manager-led replanning and new iterations.
