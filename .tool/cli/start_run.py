from __future__ import annotations

import argparse
import os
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

from project_tool.cli.common import PIPELINES, build_agent, build_llm_runtime, default_training_wrapper_command
from project_tool.runtime.core.db import count_rows, latest_artifact_path, update_run_status
from project_tool.runtime.core.run_context import RunContext, is_timestamp_run_id
from project_tool.runtime.core.status import update_status
from project_tool.runtime.core.time import utc_now


def timestamp_run_id_arg(value: str) -> str:
    """Validate a timestamp run ID CLI argument.

    Args:
        value: Candidate run directory name.

    Returns:
        The validated run ID.

    Raises:
        argparse.ArgumentTypeError: If the value does not use `YYYYMMDD_HHMMSS`.
    """
    if not is_timestamp_run_id(value):
        raise argparse.ArgumentTypeError("must use timestamp format YYYYMMDD_HHMMSS")
    return value


STANDARD_TRAINING_PIPELINES = {"active_md_research_v1", "autonomous_research_v1"}


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id) if args.run_id else RunContext.from_cwd_timestamp()
    ctx.bootstrap(Path(args.task_dir), Path(args.competition_md))
    pipeline = getattr(args, "pipeline", "planning")
    production_training_enabled = pipeline in STANDARD_TRAINING_PIPELINES
    enable_boltz_finetune = bool(getattr(args, "enable_boltz_finetune", False))
    if getattr(args, "disable_boltz_finetune", False):
        enable_boltz_finetune = False
    elif production_training_enabled:
        enable_boltz_finetune = True
    enable_v_phi = bool(getattr(args, "enable_v_phi", False))
    if getattr(args, "disable_v_phi", False):
        enable_v_phi = False
    elif production_training_enabled:
        enable_v_phi = True
    trajectory_auto_execute = bool(getattr(args, "enable_trajectory_analysis_auto_execute", False))
    if getattr(args, "disable_trajectory_analysis_auto_execute", False):
        trajectory_auto_execute = False
    elif production_training_enabled:
        trajectory_auto_execute = True
    ctx.write_run_settings(
        {
            "generator_backend": getattr(args, "generator_backend", "baseline"),
            "iterations": int(getattr(args, "iterations", 1)),
            "current_iteration": 1,
            "seed": int(getattr(args, "seed", 1000)),
            "diversification_strength": float(getattr(args, "diversification_strength", 1.0)),
            "target_conformers_per_problem": getattr(args, "target_conformers_per_problem", None),
            "esmfold_command": getattr(args, "esmfold_command", None),
            "af3_root": getattr(args, "af3_root", None),
            "af3_source_dir": getattr(args, "af3_source_dir", None),
            "af3_models_dir": getattr(args, "af3_models_dir", None),
            "af3_databases_dir": getattr(args, "af3_databases_dir", None),
            "af3_inputs_dir": getattr(args, "af3_inputs_dir", None),
            "af3_outputs_dir": getattr(args, "af3_outputs_dir", None),
            "af3_logs_dir": getattr(args, "af3_logs_dir", None),
            "af3_docker_image": getattr(args, "af3_docker_image", None),
            "af3_command": getattr(args, "af3_command", None),
            "boltz_command": getattr(args, "boltz_command", None),
            "boltz_cache_dir": getattr(args, "boltz_cache_dir", None) or os.environ.get("BOLTZ_CACHE") or ".cache/boltz",
            "boltz_sampling_steps": int(getattr(args, "boltz_sampling_steps", 200)),
            "boltz_diffusion_samples": int(getattr(args, "boltz_diffusion_samples", 1)),
            "boltz_recycling_steps": int(getattr(args, "boltz_recycling_steps", 3)),
            "boltz_step_scale": getattr(args, "boltz_step_scale", None),
            "boltz_max_sampling_steps": int(getattr(args, "boltz_max_sampling_steps", None) or getattr(args, "boltz_sampling_steps", 200)),
            "boltz_max_diffusion_samples": int(getattr(args, "boltz_max_diffusion_samples", None) or getattr(args, "boltz_diffusion_samples", 1)),
            "boltz_auto_schedule": not bool(getattr(args, "disable_boltz_auto_schedule", False)),
            "boltz_max_parallel_samples": int(getattr(args, "boltz_max_parallel_samples", 1)),
            "boltz_num_workers": int(getattr(args, "boltz_num_workers", 2)),
            "boltz_preprocessing_threads": int(getattr(args, "boltz_preprocessing_threads", 1)),
            "boltz_devices": int(getattr(args, "boltz_devices", 1)),
            "boltz_accelerator": getattr(args, "boltz_accelerator", "gpu"),
            "boltz_timeout_seconds": int(getattr(args, "boltz_timeout_seconds", 3600)),
            "boltz_use_msa_server": bool(getattr(args, "boltz_use_msa_server", False)),
            "boltz_msa_server_url": getattr(args, "boltz_msa_server_url", None),
            "boltz_no_kernels": bool(getattr(args, "boltz_no_kernels", False)),
            "boltz_checkpoint_path": getattr(args, "boltz_checkpoint_path", None),
            "boltz_use_potentials": bool(getattr(args, "boltz_use_potentials", False)),
            "enable_v_phi": enable_v_phi,
            "v_phi_model_path": getattr(args, "v_phi_model_path", None),
            "afdb_accession_map_path": getattr(args, "afdb_accession_map", None),
            "afdb_cache_dir": getattr(args, "afdb_cache_dir", ".cache/afdb"),
            "afdb_timeout_seconds": int(getattr(args, "afdb_timeout_seconds", 30)),
            "literature_timeout_seconds": int(getattr(args, "literature_timeout_seconds", 20)),
            "literature_limit_per_source": int(getattr(args, "literature_limit_per_source", 5)),
            "literature_rank_limit": int(getattr(args, "literature_rank_limit", 12)),
            "gmx_command": getattr(args, "gmx_command", None) or os.environ.get("GMX_COMMAND") or "gmx",
            "gmx_library_path": getattr(args, "gmx_library_path", None) or os.environ.get("GMX_LD_LIBRARY_PATH"),
            "md_max_jobs": int(getattr(args, "md_max_jobs", 0)),
            "md_coverage_policy": getattr(args, "md_coverage_policy", "all_valid_candidates"),
            "md_replicates_per_candidate": int(getattr(args, "md_replicates_per_candidate", 2)),
            "md_min_required_coverage_fraction": float(getattr(args, "md_min_required_coverage_fraction", 1.0)),
            "md_wait_timeout_seconds": int(getattr(args, "md_wait_timeout_seconds", 172800)),
            "md_production_ps": float(getattr(args, "md_production_ps", 10000.0)),
            "md_nvt_ps": float(getattr(args, "md_nvt_ps", 100.0)),
            "md_npt_ps": float(getattr(args, "md_npt_ps", 100.0)),
            "md_dt_ps": float(getattr(args, "md_dt_ps", 0.002)),
            "md_output_interval_steps": int(getattr(args, "md_output_interval_steps", 5000)),
            "md_em_steps": int(getattr(args, "md_em_steps", 1000)),
            "md_temperature_k": float(getattr(args, "md_temperature_k", 300.0)),
            "md_pressure_bar": float(getattr(args, "md_pressure_bar", 1.0)),
            "md_cutoff_nm": float(getattr(args, "md_cutoff_nm", 1.2)),
            "md_grompp_maxwarn": int(getattr(args, "md_grompp_maxwarn", 3)),
            "md_force_field": getattr(args, "md_force_field", "amber99sb-ildn"),
            "md_water_model": getattr(args, "md_water_model", "tip3p"),
            "md_box_type": getattr(args, "md_box_type", "dodecahedron"),
            "md_box_distance_nm": float(getattr(args, "md_box_distance_nm", 1.0)),
            "md_ion_concentration_molar": float(getattr(args, "md_ion_concentration_molar", 0.15)),
            "md_neutralize": bool(getattr(args, "md_neutralize", True)),
            "md_min_atom_count": int(getattr(args, "md_min_atom_count", 3)),
            "md_max_structure_dimension_nm": float(getattr(args, "md_max_structure_dimension_nm", 30.0)),
            "md_max_structure_aspect_ratio": float(getattr(args, "md_max_structure_aspect_ratio", 20.0)),
            "md_max_estimated_box_volume_nm3": float(getattr(args, "md_max_estimated_box_volume_nm3", 25000.0)),
            "md_max_estimated_solvent_atoms": int(getattr(args, "md_max_estimated_solvent_atoms", 2_000_000)),
            "md_solvent_atoms_per_nm3": float(getattr(args, "md_solvent_atoms_per_nm3", 100.0)),
            "trajectory_analysis_auto_execute": trajectory_auto_execute,
            "reference_repos": list(getattr(args, "reference_repo", []) or []),
            "reference_repo_limit": int(getattr(args, "reference_repo_limit", 3)),
            "reference_repo_cache_dir": getattr(args, "reference_repo_cache_dir", None) or ".cache/reference_repos",
            "skip_reference_clone": bool(getattr(args, "skip_reference_clone", False)),
            "enable_boltz_finetune": enable_boltz_finetune,
            "boltz_train_command": getattr(args, "boltz_train_command", None) or default_training_wrapper_command("train_boltz.py"),
            "boltz_adapter_dir": getattr(args, "boltz_adapter_dir", None),
            "v_phi_train_command": getattr(args, "v_phi_train_command", None) or default_training_wrapper_command("train_v_phi.py"),
            "boltz_potential_args": getattr(args, "boltz_potential_args", None),
            "training_max_items": int(getattr(args, "training_max_items", 64)),
            "validation_fraction": float(getattr(args, "validation_fraction", 0.2)),
            "lora_rank": int(getattr(args, "lora_rank", 8)),
            "lora_alpha": int(getattr(args, "lora_alpha", 16)),
            "training_max_steps": int(getattr(args, "training_max_steps", 50)),
            "training_batch_size": int(getattr(args, "training_batch_size", 1)),
            "training_crop_size": int(getattr(args, "training_crop_size", 384)),
        }
    )
    llm_runtime = build_llm_runtime(args)
    try:
        final_status = "succeeded"
        last_llm_error = None
        if pipeline == "real_research_v1":
            final_status, last_llm_error = _run_real_research_v1(ctx, llm_runtime)
        elif pipeline == "active_md_research_v1":
            final_status, last_llm_error = _run_active_md_research_v1(ctx, llm_runtime)
        elif pipeline == "autonomous_research_v1":
            final_status, last_llm_error = _run_autonomous_research_v1(ctx, llm_runtime)
        else:
            for agent_name in PIPELINES[pipeline]:
                result = build_agent(agent_name, llm_runtime=llm_runtime).execute(ctx)
                llm_meta = result.metadata.get("llm", {})
                if llm_meta.get("fallback_reason") and llm_meta.get("fallback_reason") != "llm_mode_off":
                    last_llm_error = llm_meta["fallback_reason"]
                if result.status != "succeeded":
                    final_status = result.status
                if result.status == "blocked":
                    break
        update_status(
            ctx.status_path,
            status=final_status,
            current_stage="complete",
            pipeline=pipeline,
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
            llm_mode=llm_runtime.settings.mode,
            model=llm_runtime.settings.model,
            last_llm_error=str(exc),
        )
        update_run_status(ctx.db_path, ctx.run_id, "failed", utc_now())
        raise
    print(f"run completed: {ctx.run_dir}")
    return 0


def _run_agent(ctx: RunContext, llm_runtime, agent_name: str) -> tuple[str, str | None]:
    result = build_agent(agent_name, llm_runtime=llm_runtime).execute(ctx)
    llm_meta = result.metadata.get("llm", {})
    llm_error = None
    if llm_meta.get("fallback_reason") and llm_meta.get("fallback_reason") != "llm_mode_off":
        llm_error = llm_meta["fallback_reason"]
    return result.status, llm_error


def _run_real_research_v1(ctx: RunContext, llm_runtime) -> tuple[str, str | None]:
    final_status = "succeeded"
    last_llm_error = None
    pre_agents = [
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
    ]
    post_agents = [
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ]
    for agent_name in pre_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error

    settings = ctx.load_run_settings()
    iterations = max(1, min(3, int(settings.get("iterations", 1))))
    for iteration in range(1, iterations + 1):
        ctx.update_run_settings(current_iteration=iteration, iterations=iterations)
        for agent_name in ["StructureGeneratorAgent", "EvaluatorAgent", "IterationAgent"]:
            status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
            last_llm_error = llm_error or last_llm_error
            if status != "succeeded":
                final_status = status
            if status == "blocked":
                return "blocked", last_llm_error

    for agent_name in post_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error
    return final_status, last_llm_error


def _run_active_md_research_v1(ctx: RunContext, llm_runtime) -> tuple[str, str | None]:
    final_status = "succeeded"
    last_llm_error = None
    pre_agents = [
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
    ]
    post_agents = [
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ]
    for agent_name in pre_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error

    settings = ctx.load_run_settings()
    iterations = max(1, min(3, int(settings.get("iterations", 1))))
    for iteration in range(1, iterations + 1):
        ctx.update_run_settings(current_iteration=iteration, iterations=iterations)
        for agent_name in [
            "StructureGeneratorAgent",
            "EvaluatorAgent",
            "DatasetBuilderAgent",
            "BoltzFineTuneAgent",
            "ActiveLearningStrategyAgent",
            "MDProtocolAgent",
            "GromacsJobAgent",
            "MDAnalysisAgent",
            "PhysicalLabelAgent",
            "ConformationEvidenceAgent",
            "VPhiPotentialAgent",
            "ConvergenceAnalysisAgent",
            "StrategyRevisionAgent",
            "IterationAgent",
        ]:
            status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
            last_llm_error = llm_error or last_llm_error
            if status != "succeeded":
                final_status = status
            if status == "blocked":
                return "blocked", last_llm_error

    for agent_name in post_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error
    return final_status, last_llm_error


def _run_autonomous_research_v1(ctx: RunContext, llm_runtime) -> tuple[str, str | None]:
    """Run the GeneralManager-led autonomous research lifecycle.

    Args:
        ctx: Active run context.
        llm_runtime: Configured LLM runtime.

    Returns:
        Final status and optional last LLM error.
    """

    final_status = "succeeded"
    last_llm_error = None
    pre_agents = [
        "GeneralManagerAgent",
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "ReferenceRepoAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
    ]
    post_agents = [
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
        "SubmissionPackagerAgent",
        "KnowledgeCuratorAgent",
    ]
    for agent_name in pre_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error

    settings = ctx.load_run_settings()
    iterations = max(1, min(5, int(settings.get("iterations", 1))))
    for iteration in range(1, iterations + 1):
        ctx.update_run_settings(current_iteration=iteration, iterations=iterations)
        for agent_name in [
            "StructureGeneratorAgent",
            "EvaluatorAgent",
            "DatasetBuilderAgent",
            "BoltzFineTuneAgent",
            "ActiveLearningStrategyAgent",
            "MDProtocolAgent",
            "GromacsJobAgent",
            "MDAnalysisAgent",
            "PhysicalLabelAgent",
            "ConformationEvidenceAgent",
            "VPhiPotentialAgent",
            "ConvergenceAnalysisAgent",
            "StrategyRevisionAgent",
            "IterationAgent",
        ]:
            status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
            last_llm_error = llm_error or last_llm_error
            if status != "succeeded":
                final_status = status
            if status == "blocked":
                return "blocked", last_llm_error

    for agent_name in post_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
        if status == "blocked":
            return "blocked", last_llm_error
    return final_status, last_llm_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Start a local multi-agent research run.")
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--competition-md", required=True)
    parser.add_argument(
        "--run-id",
        default=None,
        type=timestamp_run_id_arg,
        help="Timestamp run directory under runs/. Defaults to YYYYMMDD_HHMMSS.",
    )
    parser.add_argument("--llm-mode", choices=["off", "optional", "required"], default="optional")
    parser.add_argument("--model", default=None)
    parser.add_argument("--disable-tracing", action="store_true")
    parser.add_argument("--pipeline", choices=sorted(PIPELINES), default="planning")
    parser.add_argument("--generator-backend", choices=["baseline", "esmfold", "afdb", "af3", "boltz"], default="baseline")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--diversification-strength", type=float, default=1.0)
    parser.add_argument("--target-conformers-per-problem", type=int, default=None)
    parser.add_argument("--esmfold-command", default=None)
    parser.add_argument("--af3-root", default="/media/sshuser/ExtData1/data/AF3")
    parser.add_argument("--af3-source-dir", default=None)
    parser.add_argument("--af3-models-dir", default=None)
    parser.add_argument("--af3-databases-dir", default=None)
    parser.add_argument("--af3-inputs-dir", default=None)
    parser.add_argument("--af3-outputs-dir", default=None)
    parser.add_argument("--af3-logs-dir", default=None)
    parser.add_argument("--af3-docker-image", default=None)
    parser.add_argument("--af3-command", default=None)
    parser.add_argument("--boltz-command", default=None)
    parser.add_argument("--boltz-cache-dir", default=None)
    parser.add_argument("--boltz-sampling-steps", type=int, default=200)
    parser.add_argument("--boltz-diffusion-samples", type=int, default=1)
    parser.add_argument("--boltz-recycling-steps", type=int, default=3)
    parser.add_argument("--boltz-step-scale", type=float, default=None)
    parser.add_argument("--boltz-max-sampling-steps", type=int, default=None)
    parser.add_argument("--boltz-max-diffusion-samples", type=int, default=None)
    parser.add_argument("--disable-boltz-auto-schedule", action="store_true")
    parser.add_argument("--boltz-max-parallel-samples", type=int, default=1)
    parser.add_argument("--boltz-num-workers", type=int, default=2)
    parser.add_argument("--boltz-preprocessing-threads", type=int, default=1)
    parser.add_argument("--boltz-devices", type=int, default=1)
    parser.add_argument("--boltz-accelerator", choices=["gpu", "cpu", "tpu"], default="gpu")
    parser.add_argument("--boltz-timeout-seconds", type=int, default=3600)
    parser.add_argument("--boltz-use-msa-server", action="store_true")
    parser.add_argument("--boltz-msa-server-url", default=None)
    parser.add_argument("--boltz-no-kernels", action="store_true")
    parser.add_argument("--boltz-checkpoint-path", default=None)
    parser.add_argument("--boltz-use-potentials", action="store_true")
    parser.add_argument("--enable-v-phi", action="store_true")
    parser.add_argument("--v-phi-model-path", default=None)
    parser.add_argument("--afdb-accession-map", default=None)
    parser.add_argument("--afdb-cache-dir", default=".cache/afdb")
    parser.add_argument("--afdb-timeout-seconds", type=int, default=30)
    parser.add_argument("--literature-timeout-seconds", type=int, default=20)
    parser.add_argument("--literature-limit-per-source", type=int, default=5)
    parser.add_argument("--literature-rank-limit", type=int, default=12)
    parser.add_argument("--gmx-command", default=None)
    parser.add_argument("--gmx-library-path", default=None)
    parser.add_argument("--md-max-jobs", type=int, default=0, help="Hard cap on total replicate MD jobs; 0 means cover all valid candidates.")
    parser.add_argument("--md-coverage-policy", choices=["all_valid_candidates", "top_k"], default="all_valid_candidates")
    parser.add_argument("--md-replicates-per-candidate", type=int, default=2)
    parser.add_argument("--md-min-required-coverage-fraction", type=float, default=1.0)
    parser.add_argument("--md-wait-timeout-seconds", type=int, default=172800, help="Per GROMACS command timeout; 0 waits indefinitely.")
    parser.add_argument("--md-production-ps", type=float, default=10000.0)
    parser.add_argument("--md-nvt-ps", type=float, default=100.0)
    parser.add_argument("--md-npt-ps", type=float, default=100.0)
    parser.add_argument("--md-dt-ps", type=float, default=0.002)
    parser.add_argument("--md-output-interval-steps", type=int, default=5000, help="GROMACS nstxout-compressed/nstenergy/nstlog interval in integration steps.")
    parser.add_argument("--md-em-steps", type=int, default=1000)
    parser.add_argument("--md-temperature-k", type=float, default=300.0)
    parser.add_argument("--md-pressure-bar", type=float, default=1.0)
    parser.add_argument("--md-cutoff-nm", type=float, default=1.2)
    parser.add_argument("--md-grompp-maxwarn", type=int, default=3)
    parser.add_argument("--md-force-field", default="amber99sb-ildn")
    parser.add_argument("--md-water-model", default="tip3p")
    parser.add_argument("--md-box-type", default="dodecahedron")
    parser.add_argument("--md-box-distance-nm", type=float, default=1.0)
    parser.add_argument("--md-ion-concentration-molar", type=float, default=0.15)
    parser.add_argument("--md-neutralize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--md-min-atom-count", type=int, default=3)
    parser.add_argument("--md-max-structure-dimension-nm", type=float, default=30.0)
    parser.add_argument("--md-max-structure-aspect-ratio", type=float, default=20.0)
    parser.add_argument("--md-max-estimated-box-volume-nm3", type=float, default=25000.0)
    parser.add_argument("--md-max-estimated-solvent-atoms", type=int, default=2_000_000)
    parser.add_argument("--md-solvent-atoms-per-nm3", type=float, default=100.0)
    parser.add_argument("--enable-trajectory-analysis-auto-execute", action="store_true")
    parser.add_argument("--disable-trajectory-analysis-auto-execute", action="store_true")
    parser.add_argument("--reference-repo", action="append", default=[])
    parser.add_argument("--reference-repo-limit", type=int, default=3)
    parser.add_argument("--reference-repo-cache-dir", default=".cache/reference_repos")
    parser.add_argument("--skip-reference-clone", action="store_true")
    parser.add_argument("--enable-boltz-finetune", action="store_true")
    parser.add_argument("--disable-boltz-finetune", action="store_true")
    parser.add_argument("--boltz-train-command", default=None)
    parser.add_argument("--boltz-adapter-dir", default=None)
    parser.add_argument("--v-phi-train-command", default=None)
    parser.add_argument(
        "--boltz-potential-args",
        default=None,
        help="Advanced optional Boltz CLI args template for custom Boltz builds; standard Boltz uses --boltz-use-potentials without extra args.",
    )
    parser.add_argument("--training-max-items", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--training-max-steps", type=int, default=50)
    parser.add_argument("--training-batch-size", type=int, default=1)
    parser.add_argument("--training-crop-size", type=int, default=384)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: starts timestamped local research runs through the workspace `.venv`.
