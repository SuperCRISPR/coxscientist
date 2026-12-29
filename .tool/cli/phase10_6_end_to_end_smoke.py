from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import stat
import sys
from typing import Any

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

from project_tool.runtime.core import db
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.status import write_status
from project_tool.runtime.core.time import utc_now
from project_tool.structure.backends import BOLTZ2_CANONICAL_MOLS
from project_tool.training.boltz_adapter import validate_adapter_checkpoint
from project_tool.training.local_training_contracts import validate_local_v_phi_model
from project_tool.workflow.stages.boltz_finetune_stage import BoltzFineTuneStage
from project_tool.workflow.stages.structure_generator_stage import StructureGeneratorStage
from project_tool.workflow.stages.v_phi_stage import VPhiPotentialStage


SMOKE_AGENT_NAME = "Phase10EndToEndSmoke"
SUCCESS_SOURCE_MANIFEST = "artifacts/learning/iter_001/learning_update_manifest.json"
INVALID_SOURCE_MANIFEST = "artifacts/learning/iter_002/learning_update_manifest.json"


def run(args: argparse.Namespace) -> int:
    """Run the Phase 10.6 isolated end-to-end workflow smoke.

    Args:
        args: Parsed CLI arguments containing a synthetic run ID and force flag.

    Returns:
        Process exit code. Zero means all smoke checks passed.
    """

    run_id = args.run_id or _default_run_id()
    ctx = _prepare_context(run_id, force=bool(args.force))
    print(f"[phase10.6] run_id={ctx.run_id}")
    print("[phase10.6] preparing synthetic task, labels, dataset, and fake Boltz runtime")
    fake_boltz = _write_fake_boltz_runtime(ctx)
    _write_task_payload(ctx)
    _write_initial_settings(ctx, fake_boltz)
    _write_training_inputs(ctx, iteration=1)

    print("[phase10.6] running iter_001 BoltzFineTuneAgent with repo-local trainer")
    boltz_result = BoltzFineTuneStage().execute(ctx)
    print(f"[phase10.6] BoltzFineTuneAgent status={boltz_result.status}")

    print("[phase10.6] running iter_001 VPhiPotentialAgent with repo-local trainer")
    v_phi_result = VPhiPotentialStage().execute(ctx)
    print(f"[phase10.6] VPhiPotentialAgent status={v_phi_result.status}")

    learning_update = _load_json(ctx.run_dir / SUCCESS_SOURCE_MANIFEST)
    _prepare_generation_iteration(ctx, iteration=2)

    print("[phase10.6] running iter_002 StructureGeneratorAgent against valid learning update")
    generation_result = StructureGeneratorStage().execute(ctx)
    print(f"[phase10.6] StructureGeneratorAgent iter_002 status={generation_result.status}")
    iter2_used = _load_json(ctx.run_dir / "artifacts/experiments/iter_002/learning_update_used.json")
    iter2_manifest = _load_json(ctx.run_dir / "artifacts/experiments/iter_002/structure_manifest.json")
    invocations_after_iter2 = _load_invocations(ctx)
    iter2_argv = invocations_after_iter2[-1]["argv"] if invocations_after_iter2 else []

    print("[phase10.6] writing invalid newer learning update to verify guard behavior")
    invalid_learning_update = _write_invalid_learning_update(ctx, learning_update)
    _prepare_generation_iteration(ctx, iteration=3)

    print("[phase10.6] running iter_003 StructureGeneratorAgent; invalid newer update must be skipped")
    guarded_generation_result = StructureGeneratorStage().execute(ctx)
    print(f"[phase10.6] StructureGeneratorAgent iter_003 status={guarded_generation_result.status}")
    iter3_used = _load_json(ctx.run_dir / "artifacts/experiments/iter_003/learning_update_used.json")
    invocations_after_iter3 = _load_invocations(ctx)
    iter3_argv = invocations_after_iter3[-1]["argv"] if invocations_after_iter3 else []

    report = _build_report(
        ctx=ctx,
        boltz_result_status=boltz_result.status,
        v_phi_result_status=v_phi_result.status,
        generation_result_status=generation_result.status,
        guarded_generation_result_status=guarded_generation_result.status,
        learning_update=learning_update,
        invalid_learning_update=invalid_learning_update,
        iter2_used=iter2_used,
        iter3_used=iter3_used,
        iter2_manifest=iter2_manifest,
        iter2_argv=iter2_argv,
        iter3_argv=iter3_argv,
        invocation_count=len(invocations_after_iter3),
    )
    _write_report(ctx, report)
    if not report["passed"]:
        print(json.dumps(report["checks"], ensure_ascii=False, indent=2, sort_keys=True))
        raise SystemExit("Phase 10.6 smoke failed; see artifacts/reviews/phase10_6_end_to_end_smoke.json")
    print("[phase10.6] passed")
    print(f"[phase10.6] report={ctx.run_dir / 'artifacts/reviews/phase10_6_end_to_end_smoke.json'}")
    return 0


def _prepare_context(run_id: str, force: bool) -> RunContext:
    """Create a synthetic run context without mutating production runs.

    Args:
        run_id: Synthetic run ID to create below `runs/`.
        force: Whether an existing synthetic run directory may be deleted first.

    Returns:
        Initialized RunContext with layout, status, and database rows.
    """

    ctx = RunContext.from_cwd(run_id)
    if ctx.run_dir.exists():
        if not force:
            raise FileExistsError(f"run directory already exists; pass --force to replace synthetic smoke run: {ctx.run_dir}")
        _remove_synthetic_run(ctx.run_dir, run_id)
    ctx.ensure_layout()
    task_path = "config/task.json"
    db.upsert_run(ctx.db_path, ctx.run_id, "initialized", task_path, "synthetic_phase10_6", utc_now())
    write_status(
        ctx.status_path,
        {
            "run_id": ctx.run_id,
            "status": "initialized",
            "current_stage": "phase10_6_smoke_bootstrap",
            "executed_agents": [],
            "latest_error": None,
        },
    )
    return ctx


def _remove_synthetic_run(run_dir: Path, run_id: str) -> None:
    """Delete an existing smoke run directory after strict run ID validation.

    Args:
        run_dir: Directory to delete.
        run_id: Run ID supplied by the caller.

    Returns:
        None.
    """

    if not run_id.startswith("smoke_"):
        raise ValueError(f"refusing to delete non-smoke run directory: {run_id}")
    if run_dir.name != run_id or run_dir.parent.name != "runs":
        raise ValueError(f"refusing to delete path outside runs/{{smoke_*}}: {run_dir}")
    shutil.rmtree(run_dir)


def _write_task_payload(ctx: RunContext) -> None:
    """Write a minimal synthetic task payload for Boltz generation.

    Args:
        ctx: Active smoke run context.

    Returns:
        None.
    """

    payload = {
        "run_id": ctx.run_id,
        "task_dir": "synthetic_phase10_6",
        "competition_md": "synthetic_phase10_6",
        "created_at": utc_now(),
        "problems": [
            {
                "problem_id": "phase10p1",
                "name": "Phase 10.6 smoke protein",
                "sequence": "ACDEFGHIKLMNPQRSTVWYACDEFGHIK",
                "chain_count": 1,
                "conformer_count": 1,
                "source_file": "synthetic_phase10_6.json",
            }
        ],
    }
    _write_json(ctx.config_dir / "task.json", payload)


def _write_initial_settings(ctx: RunContext, fake_boltz: Path) -> None:
    """Write initial settings for training iteration one.

    Args:
        ctx: Active smoke run context.
        fake_boltz: Fake Boltz executable used to avoid real inference.

    Returns:
        None.
    """

    settings = {
        "generator_backend": "boltz",
        "iterations": 3,
        "current_iteration": 1,
        "target_conformers_per_problem": 1,
        "seed": 7001,
        "md_traj_review_mode": True,
        "enable_boltz_finetune": True,
        "enable_v_phi": True,
        "boltz_train_command": None,
        "v_phi_train_command": None,
        "boltz_command": str(fake_boltz),
        "boltz_cache_dir": str(ctx.run_dir / "cache" / "boltz"),
        "boltz_sampling_steps": 8,
        "boltz_diffusion_samples": 1,
        "boltz_recycling_steps": 1,
        "boltz_max_parallel_samples": 1,
        "boltz_num_workers": 1,
        "boltz_preprocessing_threads": 1,
        "boltz_devices": 1,
        "boltz_accelerator": "cpu",
        "boltz_timeout_seconds": 120,
        "boltz_use_msa_server": False,
        "boltz_no_kernels": True,
        "boltz_use_potentials": True,
        "rerank_min_keep_per_problem": 1,
        "rerank_max_reject_fraction_per_problem": 0.0,
    }
    ctx.write_run_settings(settings)


def _write_training_inputs(ctx: RunContext, iteration: int) -> None:
    """Write synthetic dataset and MD-derived labels for repo-local trainers.

    Args:
        ctx: Active smoke run context.
        iteration: Iteration number that will train adapter and V_phi artifacts.

    Returns:
        None.
    """

    train_dir = ctx.run_dir / "artifacts" / "training" / f"iter_{iteration:03d}"
    conformation_dir = ctx.run_dir / "artifacts" / "conformation" / f"iter_{iteration:03d}"
    train_dir.mkdir(parents=True, exist_ok=True)
    conformation_dir.mkdir(parents=True, exist_ok=True)
    records = _training_records()
    dataset = {
        "schema_version": "training-dataset-manifest-v1",
        "iteration": iteration,
        "dataset_mode": "historical_md_review",
        "record_count": len(records),
        "train_count": 2,
        "validation_count": 1,
        "source_iterations": [iteration],
        "label_sources": ["historical_md_review", "true_trajectory_analysis"],
        "physical_summary": {"stable_fraction": 0.5, "mean_confidence": 0.81},
        "train": records[:2],
        "validation": records[2:],
    }
    _write_json(train_dir / "dataset_manifest.json", dataset)
    labels = _historical_labels(iteration)
    (train_dir / "historical_md_training_labels.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in labels),
        encoding="utf-8",
    )
    conformation = {
        "schema_version": "conformation-evidence-v1",
        "iteration": iteration,
        "by_candidate": {
            item["candidate_id"]: {
                "candidate_id": item["candidate_id"],
                "structure_path": item["cif_path"],
                "state_id": item["mesoscopic_region"],
                "manifold_region": item["mesoscopic_region"],
                "state_occupancy": item["feature_profile"]["state_occupancy"],
                "delta_g_proxy": item["feature_profile"]["delta_g_proxy"],
                "transition_proxy": item["feature_profile"]["transition_proxy"],
            }
            for item in records
        },
        "candidates": [{"candidate_id": item["candidate_id"]} for item in records],
    }
    _write_json(conformation_dir / "conformation_evidence.json", conformation)


def _training_records() -> list[dict[str, Any]]:
    """Build deterministic adapter training records.

    Args:
        None.

    Returns:
        List of dataset records with positive, negative, and explore targets.
    """

    return [
        {
            "candidate_id": "phase10p1_conf1_stable",
            "problem_id": "phase10p1",
            "sequence_length": 29,
            "cif_path": "artifacts/experiments/iter_001/structures/phase10p1/stable.cif",
            "backend": "boltz",
            "mesoscopic_region": "stable_basin_core",
            "feature_vector": [0.08, 0.16, 0.28, 0.36],
            "feature_profile": {"state_occupancy": 0.78, "delta_g_proxy": -1.15, "transition_proxy": 0.04},
            "adapter_training_target": {
                "target_role": "positive",
                "positive_negative_label": 1,
                "sample_weight": 1.5,
                "loss_weight": 1.5,
                "target_confidence": 0.9,
                "stability_score": 0.94,
            },
        },
        {
            "candidate_id": "phase10p1_conf2_unstable",
            "problem_id": "phase10p1",
            "sequence_length": 29,
            "cif_path": "artifacts/experiments/iter_001/structures/phase10p1/unstable.cif",
            "backend": "boltz",
            "mesoscopic_region": "high_risk_edge",
            "feature_vector": [0.72, 0.52, 0.22, 0.1],
            "feature_profile": {"state_occupancy": 0.11, "delta_g_proxy": 1.75, "transition_proxy": 0.82},
            "adapter_training_target": {
                "target_role": "negative",
                "positive_negative_label": 0,
                "sample_weight": 1.3,
                "loss_weight": 1.3,
                "target_confidence": 0.84,
                "stability_score": 0.1,
            },
        },
        {
            "candidate_id": "phase10p1_conf3_transition",
            "problem_id": "phase10p1",
            "sequence_length": 29,
            "cif_path": "artifacts/experiments/iter_001/structures/phase10p1/transition.cif",
            "backend": "boltz",
            "mesoscopic_region": "transition_edge",
            "feature_vector": [0.28, 0.44, 0.4, 0.24],
            "feature_profile": {"state_occupancy": 0.32, "delta_g_proxy": 0.2, "transition_proxy": 0.61},
            "adapter_training_target": {
                "target_role": "explore",
                "positive_negative_label": 1,
                "sample_weight": 0.8,
                "loss_weight": 0.8,
                "target_confidence": 0.58,
                "stability_score": 0.48,
            },
        },
    ]


def _historical_labels(iteration: int) -> list[dict[str, Any]]:
    """Build synthetic MD-derived labels for V_phi and rerank training.

    Args:
        iteration: Source iteration for labels.

    Returns:
        List of historical MD training labels.
    """

    return [
        {
            "schema_version": "historical-md-training-label-v1",
            "candidate_id": "phase10p1_conf1_stable",
            "md_job_id": "md_phase10_stable",
            "source_iteration": iteration,
            "stable_after_relaxation": True,
            "confidence": 0.9,
            "value_class": "high_value",
            "sample_weight": 1.5,
            "label_role": "positive",
            "mesoscopic_region": "stable_basin_core",
            "state_occupancy": 0.78,
            "delta_g_proxy": -1.15,
            "transition_proxy": 0.04,
            "feature_vector": [0.08, 0.16, 0.28, 0.36],
            "feature_profile": {"state_occupancy": 0.78, "delta_g_proxy": -1.15, "transition_proxy": 0.04},
            "derived_labels": {"stable_basin": True, "near_fel_minimum": True, "unstable_or_drifted": False},
            "training_targets": {"prefer_for_generation": True, "avoid_for_generation": False, "explore_for_generation": False},
        },
        {
            "schema_version": "historical-md-training-label-v1",
            "candidate_id": "phase10p1_conf2_unstable",
            "md_job_id": "md_phase10_unstable",
            "source_iteration": iteration,
            "stable_after_relaxation": False,
            "confidence": 0.84,
            "value_class": "low_value",
            "sample_weight": 1.3,
            "label_role": "negative",
            "mesoscopic_region": "high_risk_edge",
            "state_occupancy": 0.11,
            "delta_g_proxy": 1.75,
            "transition_proxy": 0.82,
            "feature_vector": [0.72, 0.52, 0.22, 0.1],
            "feature_profile": {"state_occupancy": 0.11, "delta_g_proxy": 1.75, "transition_proxy": 0.82},
            "derived_labels": {"stable_basin": False, "near_fel_minimum": False, "unstable_or_drifted": True},
            "training_targets": {"prefer_for_generation": False, "avoid_for_generation": True, "explore_for_generation": False},
        },
    ]


def _write_fake_boltz_runtime(ctx: RunContext) -> Path:
    """Write a fake Boltz executable and minimal cache for isolated smoke use.

    Args:
        ctx: Active smoke run context.

    Returns:
        Path to the fake Boltz executable.
    """

    cache_dir = ctx.run_dir / "cache" / "boltz"
    mols_dir = cache_dir / "mols"
    mols_dir.mkdir(parents=True, exist_ok=True)
    for name in ["mols.tar", "boltz2_conf.ckpt", "boltz2_aff.ckpt"]:
        (cache_dir / name).write_text(f"synthetic {name}\n", encoding="utf-8")
    for token in BOLTZ2_CANONICAL_MOLS:
        (mols_dir / f"{token}.pkl").write_text("synthetic molecule\n", encoding="utf-8")
    bin_dir = ctx.run_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    fake_boltz = bin_dir / "fake_boltz.py"
    fake_boltz.write_text(_fake_boltz_script(ctx), encoding="utf-8")
    fake_boltz.chmod(fake_boltz.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return fake_boltz


def _fake_boltz_script(ctx: RunContext) -> str:
    """Render the fake Boltz executable source.

    Args:
        ctx: Active smoke run context used to hard-code the invocation log path.

    Returns:
        Python script text that emulates `boltz predict` enough for this smoke.
    """

    return f"""#!/usr/bin/env python3
from pathlib import Path
import json
import sys

run_dir = Path({str(ctx.run_dir)!r})
log_path = run_dir / "cache" / "boltz_invocations.jsonl"
log_path.parent.mkdir(parents=True, exist_ok=True)
log_path.open("a", encoding="utf-8").write(json.dumps({{"argv": sys.argv[1:]}}, ensure_ascii=False) + "\\n")
if len(sys.argv) < 4 or sys.argv[1] != "predict":
    raise SystemExit(2)
input_path = Path(sys.argv[2])
out_dir = None
for index, arg in enumerate(sys.argv):
    if arg == "--out_dir" and index + 1 < len(sys.argv):
        out_dir = Path(sys.argv[index + 1])
        break
if out_dir is None:
    raise SystemExit(3)
stem = input_path.stem
prediction_dir = out_dir / f"boltz_results_{{stem}}" / "predictions" / stem
prediction_dir.mkdir(parents=True, exist_ok=True)
(prediction_dir / f"{{stem}}_model_0.cif").write_text(
    "data_phase10_6\\n#\\nloop_\\n_atom_site.group_PDB\\n_atom_site.id\\n_atom_site.type_symbol\\n"
    "_atom_site.label_atom_id\\n_atom_site.label_comp_id\\n_atom_site.auth_asym_id\\n"
    "_atom_site.auth_seq_id\\n_atom_site.Cartn_x\\n_atom_site.Cartn_y\\n_atom_site.Cartn_z\\n"
    "ATOM 1 C CA ALA A 1 0.0 0.0 0.0\\n#\\n",
    encoding="utf-8",
)
print("fake boltz completed", flush=True)
"""


def _prepare_generation_iteration(ctx: RunContext, iteration: int) -> None:
    """Switch settings to normal generation and clear stale direct artifacts.

    Args:
        ctx: Active smoke run context.
        iteration: Generation iteration to execute.

    Returns:
        None.
    """

    planned_schedule = _planned_transition_schedule(iteration)
    ctx.update_run_settings(
        current_iteration=iteration,
        iterations=max(iteration, int(ctx.load_run_settings().get("iterations", iteration))),
        md_traj_review_mode=False,
        generator_backend="boltz",
        target_conformers_per_problem=1,
        boltz_checkpoint_path=None,
        boltz_adapter_checkpoint_path=None,
        boltz_adapter_checkpoint_sha256=None,
        boltz_checkpoint_sha256=None,
        boltz_adapter_checkpoint_validation=None,
        v_phi_model_path=None,
        v_phi_model_sha256=None,
        rerank_policy_path=None,
        rerank_policy_available=False,
        rerank_used=False,
        last_learning_update_used=None,
        planned_boltz_sampling_schedule=planned_schedule,
        planned_phase_state=planned_schedule["phase_state"],
    )


def _planned_transition_schedule(iteration: int) -> dict[str, Any]:
    """Build a minimal planned transition schedule that keeps V_phi enabled.

    Args:
        iteration: Generation iteration that will consume the schedule.

    Returns:
        Planned Boltz schedule payload consumed by StructureGeneratorStage.
    """

    phase_settings = {
        "target_conformers_per_problem": 1,
        "boltz_use_potentials": True,
        "v_phi_phase_mode": "mixed_bias",
    }
    phase_state = {
        "schema_version": "boltz-phase-state-v1",
        "iteration": iteration,
        "evidence_iteration": max(0, iteration - 1),
        "phase": "transition",
        "phase_rank": 1,
        "phase_rationale": "Phase 10.6 smoke pins transition mode to verify V_phi generation-hook consumption.",
        "phase_information_gain_proxy": 0.5,
        "phase_confidence": 0.75,
        "settings_update": phase_settings,
        "generation_controls": {
            "sampling_steps": 8,
            "diffusion_samples": 1,
            "recycling_steps": 1,
            "max_parallel_samples": 1,
            "step_scale": 1.5,
        },
        "generation_targets": {
            "schema_version": "boltz-generation-targets-v1",
            "iteration": iteration,
            "phase": "transition",
            "target_count": 1,
        },
        "loss_weight_schedule": {
            "schema_version": "boltz-loss-weight-schedule-v1",
            "iteration": iteration,
            "phase": "transition",
        },
    }
    return {
        "schema_version": "boltz-sampling-schedule-v1",
        "iteration": iteration,
        "evidence_iteration": max(0, iteration - 1),
        "phase": "transition",
        "auto_schedule_enabled": False,
        "selected_parameters": {
            "sampling_steps": 8,
            "diffusion_samples": 1,
            "recycling_steps": 1,
            "max_parallel_samples": 1,
            "step_scale": 1.5,
            "num_workers": 1,
            "preprocessing_threads": 1,
            "devices": 1,
            "accelerator": "cpu",
            "timeout_seconds": 120,
            "use_msa_server": False,
            "msa_server_url": None,
            "no_kernels": True,
        },
        "settings_update": {
            "boltz_sampling_steps": 8,
            "boltz_diffusion_samples": 1,
            "boltz_recycling_steps": 1,
            "boltz_max_parallel_samples": 1,
            "boltz_step_scale": 1.5,
            "boltz_num_workers": 1,
            "boltz_preprocessing_threads": 1,
            "boltz_devices": 1,
            "boltz_accelerator": "cpu",
            "boltz_timeout_seconds": 120,
            "boltz_use_msa_server": False,
            "boltz_no_kernels": True,
        },
        "phase_state": phase_state,
        "generation_targets": phase_state["generation_targets"],
        "loss_weight_schedule": phase_state["loss_weight_schedule"],
        "target_manifold_regions": {},
        "rationale": phase_state["phase_rationale"],
    }


def _write_invalid_learning_update(ctx: RunContext, source: dict[str, Any]) -> dict[str, Any]:
    """Write a newer learning-update manifest with invalid sha256 provenance.

    Args:
        ctx: Active smoke run context.
        source: Valid learning-update manifest from iteration one.

    Returns:
        Invalid manifest payload written at iteration two.
    """

    invalid = dict(source)
    invalid["iteration"] = 2
    invalid["learning_closure_status"] = "closed_by_adapter"
    invalid["adapter_checkpoint_sha256"] = "0" * 64
    invalid["v_phi_model_sha256"] = "1" * 64
    invalid["rerank_policy"] = {
        "rerank_policy_status": "policy_unavailable",
        "unavailable_reason": "phase10.6 invalid-manifest guard probe",
    }
    invalid["rerank_policy_path"] = None
    invalid["rerank_policy_status"] = "policy_unavailable"
    invalid["rerank_policy_rule_count"] = 0
    invalid["rerank_policy_available"] = False
    invalid["blockers"] = ["synthetic invalid sha256 guard probe"]
    target = ctx.run_dir / INVALID_SOURCE_MANIFEST
    _write_json(target, invalid)
    return invalid


def _build_report(
    ctx: RunContext,
    boltz_result_status: str,
    v_phi_result_status: str,
    generation_result_status: str,
    guarded_generation_result_status: str,
    learning_update: dict[str, Any],
    invalid_learning_update: dict[str, Any],
    iter2_used: dict[str, Any],
    iter3_used: dict[str, Any],
    iter2_manifest: dict[str, Any],
    iter2_argv: list[str],
    iter3_argv: list[str],
    invocation_count: int,
) -> dict[str, Any]:
    """Build the Phase 10.6 smoke report and boolean checks.

    Args:
        ctx: Active smoke run context.
        boltz_result_status: Status from BoltzFineTuneStage.
        v_phi_result_status: Status from VPhiPotentialStage.
        generation_result_status: Status from first StructureGeneratorStage run.
        guarded_generation_result_status: Status from guard StructureGeneratorStage run.
        learning_update: Valid learning-update payload.
        invalid_learning_update: Invalid learning-update payload.
        iter2_used: Learning update consumed by iteration two generation.
        iter3_used: Learning update consumed by iteration three generation.
        iter2_manifest: Structure manifest emitted by iteration two generation.
        iter2_argv: Fake Boltz argv for iteration two generation.
        iter3_argv: Fake Boltz argv for iteration three generation.
        invocation_count: Number of fake Boltz invocations recorded.

    Returns:
        Serializable report with checks and evidence paths.
    """

    adapter_validation = validate_adapter_checkpoint(
        learning_update.get("adapter_checkpoint_path"),
        expected_sha256=learning_update.get("adapter_checkpoint_sha256"),
        run_dir=ctx.run_dir,
    )
    v_phi_validation = validate_local_v_phi_model(
        learning_update.get("v_phi_model_path"),
        expected_sha256=learning_update.get("v_phi_model_sha256"),
    )
    structure_records = iter2_manifest.get("records", [])
    first_parameters = structure_records[0].get("parameters", {}) if structure_records else {}
    checks = {
        "boltz_stage_succeeded": boltz_result_status == "succeeded",
        "v_phi_stage_succeeded": v_phi_result_status == "succeeded",
        "valid_learning_update_closed": learning_update.get("learning_closure_status") in {"closed_by_adapter", "closed_by_v_phi", "policy_available"},
        "adapter_checkpoint_schema_sha_valid": bool(adapter_validation.get("valid")),
        "v_phi_model_schema_sha_valid": bool(v_phi_validation.get("valid")),
        "iter2_generation_succeeded": generation_result_status == "succeeded",
        "iter2_consumed_iter1_learning_update": iter2_used.get("source_manifest") == SUCCESS_SOURCE_MANIFEST,
        "iter2_adapter_available": bool(iter2_used.get("adapter_checkpoint_available")),
        "iter2_v_phi_available": bool(iter2_used.get("v_phi_model_available")),
        "iter2_local_adapter_not_passed_as_boltz_checkpoint": not _argv_has_arg(iter2_argv, "--checkpoint"),
        "iter2_standard_boltz_potentials_arg": _argv_has_arg(iter2_argv, "--use_potentials"),
        "iter2_legacy_v_phi_arg_absent": not _argv_has_arg(iter2_argv, "--potential-model"),
        "iter2_structure_manifest_records": len(structure_records) >= 1,
        "iter2_record_reports_no_native_checkpoint": not bool(first_parameters.get("checkpoint_path")),
        "iter2_record_reports_local_adapter_policy": bool(first_parameters.get("local_adapter_policy_path")),
        "iter2_record_reports_v_phi_not_directly_loadable": first_parameters.get("v_phi_hook_status") == "hook_requested_but_backend_unsupported",
        "iter3_generation_succeeded": guarded_generation_result_status == "succeeded",
        "invalid_latest_manifest_not_selected": iter3_used.get("source_manifest") == SUCCESS_SOURCE_MANIFEST,
        "invalid_adapter_sha_not_propagated": iter3_used.get("adapter_checkpoint_sha256") != invalid_learning_update.get("adapter_checkpoint_sha256"),
        "invalid_v_phi_sha_not_propagated": iter3_used.get("v_phi_model_sha256") != invalid_learning_update.get("v_phi_model_sha256"),
        "iter3_local_adapter_not_passed_as_boltz_checkpoint": not _argv_has_arg(iter3_argv, "--checkpoint"),
        "iter3_standard_boltz_potentials_arg_from_valid_fallback": _argv_has_arg(iter3_argv, "--use_potentials"),
        "iter3_legacy_v_phi_arg_absent": not _argv_has_arg(iter3_argv, "--potential-model"),
        "fake_boltz_invocation_count": invocation_count >= 2,
    }
    return {
        "schema_version": "phase10-6-end-to-end-smoke-v1",
        "run_id": ctx.run_id,
        "passed": all(checks.values()),
        "checks": checks,
        "valid_learning_update": {
            "path": SUCCESS_SOURCE_MANIFEST,
            "learning_closure_status": learning_update.get("learning_closure_status"),
            "adapter_checkpoint_path": learning_update.get("adapter_checkpoint_path"),
            "adapter_checkpoint_sha256": learning_update.get("adapter_checkpoint_sha256"),
            "v_phi_model_path": learning_update.get("v_phi_model_path"),
            "v_phi_model_sha256": learning_update.get("v_phi_model_sha256"),
            "adapter_validation": adapter_validation,
            "v_phi_validation": v_phi_validation,
        },
        "invalid_learning_update": {
            "path": INVALID_SOURCE_MANIFEST,
            "adapter_checkpoint_sha256": invalid_learning_update.get("adapter_checkpoint_sha256"),
            "v_phi_model_sha256": invalid_learning_update.get("v_phi_model_sha256"),
            "expected_behavior": "StructureGeneratorStage must not select this manifest as a usable adapter/V_phi update.",
        },
        "iter2_learning_update_used": iter2_used,
        "iter3_learning_update_used": iter3_used,
        "iter2_fake_boltz_argv": iter2_argv,
        "iter3_fake_boltz_argv": iter3_argv,
        "structure_record_parameters": first_parameters,
        "anti_overclaim": {
            "repo_local_adapter_is_native_boltz_weight": False,
            "repo_local_v_phi_is_native_boltz_potential_network": False,
            "smoke_scope": "workflow wiring, artifact validation, and backend argument propagation only",
        },
    }


def _write_report(ctx: RunContext, report: dict[str, Any]) -> None:
    """Write JSON and Markdown smoke reports as review artifacts.

    Args:
        ctx: Active smoke run context.
        report: Smoke report payload.

    Returns:
        None.
    """

    write_artifact(
        ctx,
        "review.phase10_6_end_to_end_smoke",
        "artifacts/reviews/phase10_6_end_to_end_smoke.json",
        json.dumps(report, ensure_ascii=False, indent=2),
        SMOKE_AGENT_NAME,
    )
    write_artifact(
        ctx,
        "review.phase10_6_end_to_end_smoke",
        "artifacts/reviews/phase10_6_end_to_end_smoke.md",
        _render_report(report),
        SMOKE_AGENT_NAME,
    )


def _render_report(report: dict[str, Any]) -> str:
    """Render the smoke report as Markdown.

    Args:
        report: Smoke report payload.

    Returns:
        Markdown summary text.
    """

    lines = [
        "# Phase 10.6 End-to-End Smoke",
        "",
        f"- Run ID: `{report.get('run_id')}`",
        f"- Passed: `{report.get('passed')}`",
        "",
        "## Checks",
        "",
    ]
    for key, value in sorted((report.get("checks") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- This smoke validates workflow-local trainer outputs, learning-update propagation, and Boltz backend argument use.",
            "- It does not claim native Boltz weight fine-tuning or a native Boltz potential network.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON object with parent directory creation.

    Args:
        path: Destination JSON path.
        payload: Serializable JSON object.

    Returns:
        None.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    """Read a required JSON object.

    Args:
        path: JSON file path.

    Returns:
        Parsed JSON object.
    """

    return json.loads(path.read_text(encoding="utf-8"))


def _load_invocations(ctx: RunContext) -> list[dict[str, Any]]:
    """Read fake Boltz invocation records.

    Args:
        ctx: Active smoke run context.

    Returns:
        List of invocation payloads.
    """

    path = ctx.run_dir / "cache" / "boltz_invocations.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _argv_has_arg(argv: list[str], flag: str) -> bool:
    """Return whether a command argv contains a flag.

    Args:
        argv: Command argument list.
        flag: CLI flag to search for.

    Returns:
        True when the flag is present.
    """

    return flag in argv


def _default_run_id() -> str:
    """Create a timestamped synthetic run ID for Phase 10.6.

    Args:
        None.

    Returns:
        Run ID beginning with `smoke_`.
    """

    return f"smoke_{datetime.now().strftime('%Y%m%d_%H%M%S')}_phase10_6_end_to_end"


def main() -> int:
    """Parse CLI arguments and run the smoke validation.

    Args:
        None.

    Returns:
        Process exit code from run().
    """

    parser = argparse.ArgumentParser(description="Run the isolated Phase 10.6 training-to-generation smoke.")
    parser.add_argument("--run-id", default=None, help="Synthetic smoke run ID. Defaults to a timestamped smoke_* ID.")
    parser.add_argument("--force", action="store_true", help="Delete an existing synthetic smoke run with the same ID before running.")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: provides an isolated Phase 10.6 smoke CLI for repo-local training-to-generation validation.
