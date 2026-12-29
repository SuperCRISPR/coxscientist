from __future__ import annotations

import json
from pathlib import Path

from project_tool.md.trajectory_schema import TRUE_TRAJECTORY_ANALYSIS


BOLTZ_SCHEDULE_SCHEMA_VERSION = "boltz-sampling-schedule-v1"
PHASE_STATE_SCHEMA_VERSION = "boltz-phase-state-v1"
GENERATION_TARGETS_SCHEMA_VERSION = "boltz-generation-targets-v1"
LOSS_WEIGHT_SCHEDULE_SCHEMA_VERSION = "boltz-loss-weight-schedule-v1"
TARGET_MANIFOLD_REGIONS_SCHEMA_VERSION = "boltz-target-manifold-regions-v1"
PHASE_SEQUENCE = ("exploration", "transition", "refinement")


def build_boltz_sampling_schedule(run_dir: Path, iteration: int, settings: dict, evidence_iteration: int | None = None) -> dict:
    """Build an auditable Boltz sampling schedule for one generation iteration.

    Args:
        run_dir: Active run directory containing prior metrics and labels.
        iteration: Iteration that will use the returned generation settings.
        settings: Current run settings and user-provided bounds.
        evidence_iteration: Optional iteration to read evidence from. Defaults to the latest completed prior iteration.

    Returns:
        Serializable schedule with selected Boltz parameters and rationale.
    """

    if evidence_iteration is None:
        evidence_iteration = max(0, iteration - 1)
    metrics = _read_json(run_dir / f"artifacts/experiments/iter_{evidence_iteration:03d}/metrics.json", {}) if evidence_iteration else {}
    physical = _read_json(run_dir / f"artifacts/physical_labels/iter_{evidence_iteration:03d}/physical_label_summary.json", {}) if evidence_iteration else {}
    base = _base_parameters(settings)
    auto_enabled = bool(settings.get("boltz_auto_schedule", True))
    phase_state = build_phase_state(run_dir, iteration, settings, evidence_iteration=evidence_iteration)
    phase = str(phase_state.get("phase") or "transition")
    rationale = str(phase_state.get("phase_rationale") or "")
    selected = dict(base)
    if auto_enabled:
        selected.update(phase_state.get("generation_controls", {}))
    selected = _clamp_parameters(selected, settings)
    settings_update = {f"boltz_{key}": value for key, value in selected.items() if key in _BOLTZ_SETTING_KEYS}
    settings_update["boltz_step_scale"] = selected.get("step_scale")
    schedule = {
        "schema_version": BOLTZ_SCHEDULE_SCHEMA_VERSION,
        "iteration": iteration,
        "evidence_iteration": evidence_iteration,
        "phase": phase,
        "auto_schedule_enabled": auto_enabled,
        "selected_parameters": selected,
        "settings_update": settings_update,
        "phase_state": phase_state,
        "generation_targets": phase_state.get("generation_targets", {}),
        "loss_weight_schedule": phase_state.get("loss_weight_schedule", {}),
        "target_manifold_regions": phase_state.get("target_manifold_regions", {}),
        "trigger_evidence": {
            "proxy_score": metrics.get("proxy_score"),
            "diversity_score": metrics.get("diversity_score"),
            "invalid_file_count": metrics.get("invalid_file_count"),
            "stable_fraction": physical.get("stable_fraction"),
            "mean_confidence": physical.get("mean_confidence"),
            "label_count": physical.get("label_count"),
        },
        "rationale": rationale,
        "hardware_policy": {
            "max_parallel_samples_is_memory_bound": True,
            "keep_max_parallel_samples_at_or_below_user_limit": True,
            "diffusion_samples_may_increase_runtime_linearly": True,
        },
    }
    return schedule


def apply_boltz_schedule_to_settings(settings: dict, schedule: dict) -> dict:
    """Return settings with schedule-selected Boltz parameters applied.

    Args:
        settings: Original run settings.
        schedule: Schedule created by `build_boltz_sampling_schedule`.

    Returns:
        A copy of settings updated for generation.
    """

    updated = dict(settings)
    selected = schedule.get("selected_parameters", {})
    for key in _BOLTZ_SETTING_KEYS:
        if key in selected and selected[key] is not None:
            updated[f"boltz_{key}"] = selected[key]
    if selected.get("step_scale") is not None:
        updated["boltz_step_scale"] = selected["step_scale"]
    updated["boltz_sampling_schedule"] = schedule
    return updated


def render_boltz_schedule_report(schedule: dict) -> str:
    """Render a human-readable Boltz schedule report.

    Args:
        schedule: Boltz sampling schedule payload.

    Returns:
        Markdown report text.
    """

    selected = schedule.get("selected_parameters", {})
    evidence = schedule.get("trigger_evidence", {})
    lines = [
        f"# Boltz Sampling Schedule Iteration {schedule.get('iteration')}",
        "",
        f"- Phase: `{schedule.get('phase')}`",
        f"- Phase rationale: {schedule.get('rationale')}",
        f"- Evidence iteration: `{schedule.get('evidence_iteration')}`",
        f"- Auto schedule enabled: `{schedule.get('auto_schedule_enabled')}`",
        f"- Sampling steps: {selected.get('sampling_steps')}",
        f"- Diffusion samples: {selected.get('diffusion_samples')}",
        f"- Recycling steps: {selected.get('recycling_steps')}",
        f"- Max parallel samples: {selected.get('max_parallel_samples')}",
        f"- Step scale: {selected.get('step_scale')}",
        f"- Use MSA server: `{selected.get('use_msa_server')}`",
        "",
        "## Trigger Evidence",
        "",
    ]
    for key, value in evidence.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Rationale", "", str(schedule.get("rationale", "n/a")), "", "## Phase Targets", ""])
    targets = schedule.get("generation_targets", {}).get("targets", [])
    if targets:
        for target in targets:
            lines.append(
                f"- `{target.get('region_id')}` priority=`{target.get('priority')}` "
                f"mode=`{target.get('mode')}` reason={target.get('reason')}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Target Manifold Regions", ""])
    regions = schedule.get("target_manifold_regions", {}).get("regions", [])
    if regions:
        for region in regions:
            lines.append(
                f"- `{region.get('region_id')}` kind=`{region.get('region_kind')}` "
                f"mode=`{region.get('condition_mode')}` priority=`{region.get('priority')}`"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Loss Weights", ""])
    for key, value in schedule.get("loss_weight_schedule", {}).get("weights", {}).items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    return "\n".join(lines)


_BOLTZ_SETTING_KEYS = {
    "sampling_steps",
    "diffusion_samples",
    "recycling_steps",
    "max_parallel_samples",
    "num_workers",
    "preprocessing_threads",
    "devices",
    "accelerator",
    "timeout_seconds",
    "use_msa_server",
    "msa_server_url",
    "no_kernels",
}


def _base_parameters(settings: dict) -> dict:
    """Extract base Boltz parameters from settings.

    Args:
        settings: Current run settings.

    Returns:
        Parameter dictionary using Boltz CLI-oriented names.
    """

    return {
        "sampling_steps": int(settings.get("boltz_sampling_steps", 200)),
        "diffusion_samples": int(settings.get("boltz_diffusion_samples", 1)),
        "recycling_steps": int(settings.get("boltz_recycling_steps", 3)),
        "max_parallel_samples": int(settings.get("boltz_max_parallel_samples", 1)),
        "step_scale": _optional_float(settings.get("boltz_step_scale")),
        "num_workers": int(settings.get("boltz_num_workers", 2)),
        "preprocessing_threads": int(settings.get("boltz_preprocessing_threads", 1)),
        "devices": int(settings.get("boltz_devices", 1)),
        "accelerator": str(settings.get("boltz_accelerator", "gpu")),
        "timeout_seconds": int(settings.get("boltz_timeout_seconds", 3600)),
        "use_msa_server": bool(settings.get("boltz_use_msa_server", False)),
        "msa_server_url": settings.get("boltz_msa_server_url"),
        "no_kernels": bool(settings.get("boltz_no_kernels", False)),
    }


def _choose_phase(
    iteration: int,
    metrics: dict,
    physical: dict,
    convergence: dict | None = None,
    trajectory: dict | None = None,
    fes: dict | None = None,
    settings: dict | None = None,
) -> tuple[str, str]:
    """Choose exploration, transition, or refinement from available evidence.

    Args:
        iteration: Current generation iteration.
        metrics: Prior iteration proxy metrics.
        physical: Prior iteration physical label summary.
        convergence: Optional convergence proxy summary.
        trajectory: Optional trajectory-derived MSM summary.
        fes: Optional trajectory-derived FES summary.
        settings: Optional run settings for threshold overrides.

    Returns:
        Phase label and rationale.
    """

    convergence = convergence or {}
    trajectory = trajectory or {}
    fes = fes or {}
    settings = settings or {}
    label_count = int(physical.get("label_count", 0) or 0)
    stable_fraction = float(physical.get("stable_fraction", 0.0) or 0.0)
    mean_confidence = float(physical.get("mean_confidence", 0.0) or 0.0)
    invalid = int(metrics.get("invalid_file_count", 0) or 0)
    coverage = convergence.get("coverage", {})
    coverage_fraction = float(coverage.get("latest_md_coverage_fraction", 0.0) or 0.0)
    replicate_coverage_fraction = float(coverage.get("latest_md_replicate_coverage_fraction", coverage_fraction) or 0.0)
    state_count_proxy = int(coverage.get("state_count", 0) or 0)
    state_novelty_count = sum(1 for item in coverage.get("state_novelty_by_iteration", []) if item.get("is_new_state"))
    true_trajectory = trajectory.get("label_source") == TRUE_TRAJECTORY_ANALYSIS and trajectory.get("msm_status") == "msm_derived"
    effective_state_count = int(trajectory.get("state_count", 0) or state_count_proxy or 0)
    effective_transition_count = int(trajectory.get("interstate_transition_count", 0) or int(trajectory.get("transition_count", 0) or 0) or 0)
    basin_count = int(fes.get("basin_count", 0) or 0)
    information_gain_proxy = _phase_information_gain(
        coverage_fraction,
        replicate_coverage_fraction,
        stable_fraction,
        mean_confidence,
        effective_state_count,
        effective_transition_count,
        state_novelty_count,
    )
    if iteration <= 2 or label_count == 0 or coverage_fraction < 0.3 or effective_state_count <= 1 or information_gain_proxy < 0.35:
        return "exploration", "Early or low-information evidence still favors broad conformer discovery over basin narrowing."
    if stable_fraction >= float(settings.get("phase_refinement_stable_fraction", 0.65) or 0.65):
        if (
            (true_trajectory and basin_count >= 1 and effective_state_count >= 2 and effective_transition_count >= 1)
            or (coverage_fraction >= 0.5 and effective_state_count >= 2 and mean_confidence >= 0.45)
        ):
            return "refinement", "Trajectory-derived basins and stable physical labels support local refinement around the dominant basin."
    if invalid > 0 or stable_fraction < 0.35 or coverage_fraction < 0.45 or replicate_coverage_fraction < 0.35:
        return "transition", "Physical evidence is mixed or fragile, so the workflow should balance diversity with stability."
    return "transition", "Evidence is mixed, so the workflow should keep exploring boundaries while preserving fold integrity."


def _phase_parameters(phase: str, base: dict, settings: dict, physical: dict) -> dict:
    """Build phase-specific parameter updates.

    Args:
        phase: Schedule phase.
        base: Base parameter dictionary.
        settings: Run settings with optional bounds.
        physical: Physical label summary used for refinement decisions.

    Returns:
        Parameter updates.
    """

    if phase == "exploration":
        return {
            "sampling_steps": max(base["sampling_steps"], int(settings.get("boltz_exploration_sampling_steps", base["sampling_steps"]))),
            "diffusion_samples": max(base["diffusion_samples"], int(settings.get("boltz_exploration_diffusion_samples", base["diffusion_samples"]))),
            "step_scale": float(settings.get("boltz_exploration_step_scale", base.get("step_scale") or 1.35)),
        }
    if phase == "refinement":
        return {
            "sampling_steps": max(100, min(base["sampling_steps"], int(settings.get("boltz_refinement_sampling_steps", base["sampling_steps"])) )),
            "diffusion_samples": max(1, min(base["diffusion_samples"], int(settings.get("boltz_refinement_diffusion_samples", base["diffusion_samples"])) )),
            "step_scale": float(settings.get("boltz_refinement_step_scale", base.get("step_scale") or 1.75)),
        }
    return {
        "sampling_steps": base["sampling_steps"],
        "diffusion_samples": base["diffusion_samples"],
        "step_scale": float(settings.get("boltz_transition_step_scale", base.get("step_scale") or 1.5)),
    }


def build_phase_state(run_dir: Path, iteration: int, settings: dict, evidence_iteration: int | None = None) -> dict:
    """Build the phase state machine payload for one planned iteration.

    Args:
        run_dir: Active run directory containing prior evidence artifacts.
        iteration: Planned generation iteration that the phase applies to.
        settings: Current run settings with user-provided bounds.
        evidence_iteration: Optional iteration used as the evidence source.

    Returns:
        Serializable phase state payload with controls and artifact-ready subpayloads.
    """

    if evidence_iteration is None:
        evidence_iteration = max(0, iteration - 1)
    evidence = _collect_phase_evidence(run_dir, evidence_iteration)
    base = _base_parameters(settings)
    phase, rationale = _choose_phase(
        iteration,
        evidence["metrics"],
        evidence["physical"],
        evidence["convergence"],
        evidence["trajectory"],
        evidence["fes"],
        settings,
    )
    generation_controls = _phase_parameters(phase, base, settings, evidence["physical"])
    control_bundle = _phase_control_bundle(phase, settings, evidence, base)
    generation_targets = _phase_generation_targets(phase, evidence, control_bundle, settings)
    loss_weight_schedule = _phase_loss_weight_schedule(phase, evidence, control_bundle, settings)
    transition_policy = _phase_transition_policy(phase, evidence, control_bundle, settings)
    target_manifold_regions = _phase_target_manifold_regions(phase, iteration, evidence, control_bundle, generation_targets, settings)
    settings_update = _phase_settings_update(
        phase,
        iteration,
        rationale,
        evidence,
        generation_controls,
        control_bundle,
        generation_targets,
        loss_weight_schedule,
        transition_policy,
        target_manifold_regions,
        settings,
    )
    return {
        "schema_version": PHASE_STATE_SCHEMA_VERSION,
        "iteration": iteration,
        "evidence_iteration": evidence_iteration,
        "phase": phase,
        "phase_rank": PHASE_SEQUENCE.index(phase),
        "phase_rationale": rationale,
        "phase_information_gain_proxy": evidence["information_gain_proxy"],
        "phase_confidence": evidence["phase_confidence"],
        "evidence": evidence,
        "generation_controls": generation_controls,
        "control_bundle": control_bundle,
        "generation_targets": generation_targets,
        "loss_weight_schedule": loss_weight_schedule,
        "transition_policy": transition_policy,
        "target_manifold_regions": target_manifold_regions,
        "settings_update": settings_update,
        "source_artifacts": evidence["source_artifacts"],
    }


def render_phase_state_report(phase_state: dict) -> str:
    """Render a human-readable phase state report.

    Args:
        phase_state: Phase state payload created by `build_phase_state`.

    Returns:
        Markdown report text.
    """

    evidence = phase_state.get("evidence", {})
    control_bundle = phase_state.get("control_bundle", {})
    generation_targets = phase_state.get("generation_targets", {})
    loss_weight_schedule = phase_state.get("loss_weight_schedule", {})
    transition_policy = phase_state.get("transition_policy", {})
    target_manifold_regions = phase_state.get("target_manifold_regions", {})
    lines = [
        f"# Phase Decision Iteration {phase_state.get('iteration')}",
        "",
        f"- Phase: `{phase_state.get('phase')}`",
        f"- Evidence iteration: `{phase_state.get('evidence_iteration')}`",
        f"- Phase rank: `{phase_state.get('phase_rank')}`",
        f"- Information gain proxy: `{phase_state.get('phase_information_gain_proxy')}`",
        f"- Phase confidence: `{phase_state.get('phase_confidence')}`",
        f"- Rationale: {phase_state.get('phase_rationale')}",
        "",
        "## Evidence",
        "",
        f"- Label count: {evidence.get('label_count')}",
        f"- Stable fraction: {evidence.get('stable_fraction')}",
        f"- Mean confidence: {evidence.get('mean_confidence')}",
        f"- Coverage fraction: {evidence.get('coverage_fraction')}",
        f"- Replicate coverage fraction: {evidence.get('replicate_coverage_fraction')}",
        f"- Effective state count: {evidence.get('effective_state_count')}",
        f"- Effective transition count: {evidence.get('effective_transition_count')}",
        f"- Trajectory label source: `{evidence.get('trajectory_label_source')}`",
        f"- Trajectory MSM status: `{evidence.get('trajectory_msm_status')}`",
        f"- Trajectory FES status: `{evidence.get('trajectory_fes_status')}`",
        "",
        "## Controls",
        "",
        f"- Target conformers per problem: {control_bundle.get('target_conformers_per_problem')}",
        f"- Diversification strength: {control_bundle.get('diversification_strength')}",
        f"- MD replicates per candidate: {control_bundle.get('md_replicates_per_candidate')}",
        f"- MD major cluster cap: {control_bundle.get('md_max_clusters_per_problem')}",
        f"- MD cluster RMSD threshold: {control_bundle.get('md_cluster_rmsd_threshold_angstrom')}",
        f"- Boltz potentials enabled: `{control_bundle.get('boltz_use_potentials')}`",
        f"- V_phi mode: `{control_bundle.get('v_phi_phase_mode')}`",
        "",
        "## Generation Targets",
        "",
    ]
    targets = generation_targets.get("targets", [])
    if targets:
        for target in targets:
            lines.append(
                f"- `{target.get('region_id')}` priority=`{target.get('priority')}` "
                f"mode=`{target.get('mode')}` reason={target.get('reason')}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Target Manifold Regions", ""])
    regions = target_manifold_regions.get("regions", [])
    if regions:
        for region in regions:
            coverage = region.get("coverage_change", {})
            lines.append(
                f"- `{region.get('region_id')}` kind=`{region.get('region_kind')}` "
                f"mode=`{region.get('condition_mode')}` priority=`{region.get('priority')}` "
                f"coverage={coverage.get('current_count')}/{coverage.get('previous_count')} "
                f"delta={coverage.get('delta_count')} trend=`{coverage.get('trend')}`"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Loss Weights", ""])
    for key, value in loss_weight_schedule.get("weights", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Transition Policy", ""])
    for key, value in transition_policy.items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Source Artifacts", ""])
    for key, value in (phase_state.get("source_artifacts") or {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    return "\n".join(lines)


def render_target_manifold_regions_report(target_manifold_regions: dict) -> str:
    """Render the target manifold region artifact for audit.

    Args:
        target_manifold_regions: Payload created by `_phase_target_manifold_regions`.

    Returns:
        Markdown report text.
    """

    coverage = target_manifold_regions.get("coverage_summary", {})
    encoding = target_manifold_regions.get("encoding_summary", {})
    lines = [
        f"# Target Manifold Regions Iteration {target_manifold_regions.get('iteration')}",
        "",
        f"- Phase: `{target_manifold_regions.get('phase')}`",
        f"- Evidence iteration: `{target_manifold_regions.get('evidence_iteration')}`",
        f"- Region count: {target_manifold_regions.get('region_count')}",
        f"- Condition modes: `{json.dumps(encoding.get('condition_mode_counts', {}), sort_keys=True)}`",
        "",
        "## Coverage Change",
        "",
        f"- Current MD coverage fraction: {coverage.get('current_md_coverage_fraction')}",
        f"- Previous MD coverage fraction: {coverage.get('previous_md_coverage_fraction')}",
        f"- MD coverage fraction delta: {coverage.get('md_coverage_fraction_delta')}",
        f"- Current region counts: `{json.dumps(coverage.get('current_region_counts', {}), sort_keys=True)}`",
        f"- Previous region counts: `{json.dumps(coverage.get('previous_region_counts', {}), sort_keys=True)}`",
        "",
        "## Regions",
        "",
    ]
    for region in target_manifold_regions.get("regions", []):
        change = region.get("coverage_change", {})
        lines.append(
            f"- `{region.get('region_id')}` kind=`{region.get('region_kind')}` "
            f"mode=`{region.get('condition_mode')}` priority=`{region.get('priority')}` "
            f"count={change.get('current_count')} prev={change.get('previous_count')} "
            f"delta={change.get('delta_count')} trend=`{change.get('trend')}` "
            f"sources={region.get('source_generation_target_ids', [])}"
        )
    if not target_manifold_regions.get("regions"):
        lines.append("- None.")
    lines.extend(["", "## Source Artifacts", ""])
    for key, value in (target_manifold_regions.get("source_artifacts") or {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    return "\n".join(lines)


def _collect_phase_evidence(run_dir: Path, evidence_iteration: int) -> dict:
    """Collect the evidence snapshot used for phase selection.

    Args:
        run_dir: Active run directory.
        evidence_iteration: Iteration number used as the evidence source.

    Returns:
        Normalized evidence summary with proxy and trajectory inputs.
    """

    metrics = _read_json(run_dir / f"artifacts/experiments/iter_{evidence_iteration:03d}/metrics.json", {}) if evidence_iteration else {}
    physical = _read_json(run_dir / f"artifacts/physical_labels/iter_{evidence_iteration:03d}/physical_label_summary.json", {}) if evidence_iteration else {}
    convergence = _read_json(run_dir / f"artifacts/convergence/iter_{evidence_iteration:03d}/convergence_summary.json", {}) if evidence_iteration else {}
    trajectory_dir = run_dir / "artifacts" / "trajectory_analysis" / f"iter_{evidence_iteration:03d}"
    trajectory = _read_json(trajectory_dir / "msm_summary.json", {}) if evidence_iteration else {}
    fes = _read_json(trajectory_dir / "fes_summary.json", {}) if evidence_iteration else {}
    conformation = _read_json(run_dir / f"artifacts/conformation/iter_{evidence_iteration:03d}/conformation_evidence.json", {}) if evidence_iteration else {}
    previous_conformation = _read_json(run_dir / f"artifacts/conformation/iter_{evidence_iteration - 1:03d}/conformation_evidence.json", {}) if evidence_iteration and evidence_iteration > 1 else {}
    coverage = convergence.get("coverage", {})
    state_novelty = coverage.get("state_novelty_by_iteration", [])
    state_novelty_count = sum(1 for item in state_novelty if item.get("is_new_state"))
    effective_state_count = int(trajectory.get("state_count", 0) or coverage.get("state_count", 0) or 0)
    effective_transition_count = int(trajectory.get("interstate_transition_count", 0) or trajectory.get("transition_count", 0) or 0)
    coverage_fraction = float(coverage.get("latest_md_coverage_fraction", 0.0) or 0.0)
    replicate_coverage_fraction = float(coverage.get("latest_md_replicate_coverage_fraction", coverage_fraction) or 0.0)
    stable_fraction = float(physical.get("stable_fraction", 0.0) or 0.0)
    mean_confidence = float(physical.get("mean_confidence", 0.0) or 0.0)
    information_gain_proxy = _phase_information_gain(
        coverage_fraction,
        replicate_coverage_fraction,
        stable_fraction,
        mean_confidence,
        effective_state_count,
        effective_transition_count,
        state_novelty_count,
    )
    return {
        "metrics": metrics,
        "physical": physical,
        "convergence": convergence,
        "trajectory": trajectory,
        "fes": fes,
        "conformation": conformation,
        "previous_conformation": previous_conformation,
        "evidence_iteration": evidence_iteration,
        "label_count": int(physical.get("label_count", 0) or 0),
        "stable_fraction": stable_fraction,
        "mean_confidence": mean_confidence,
        "coverage_fraction": coverage_fraction,
        "replicate_coverage_fraction": replicate_coverage_fraction,
        "effective_state_count": effective_state_count,
        "effective_transition_count": effective_transition_count,
        "state_novelty_count": state_novelty_count,
        "information_gain_proxy": information_gain_proxy,
        "phase_confidence": _phase_confidence(coverage_fraction, stable_fraction, mean_confidence, effective_state_count, effective_transition_count),
        "trajectory_label_source": trajectory.get("label_source"),
        "trajectory_msm_status": trajectory.get("msm_status"),
        "trajectory_fes_status": fes.get("fes_status"),
        "conformation_manifold_region_counts": conformation.get("manifold_region_counts", {}),
        "conformation_state_count": len(conformation.get("states", [])) if isinstance(conformation.get("states"), list) else 0,
        "source_artifacts": {
            "metrics": f"artifacts/experiments/iter_{evidence_iteration:03d}/metrics.json" if evidence_iteration else "",
            "physical_labels": f"artifacts/physical_labels/iter_{evidence_iteration:03d}/physical_label_summary.json" if evidence_iteration else "",
            "convergence": f"artifacts/convergence/iter_{evidence_iteration:03d}/convergence_summary.json" if evidence_iteration else "",
            "trajectory_msm": f"artifacts/trajectory_analysis/iter_{evidence_iteration:03d}/msm_summary.json" if trajectory else "",
            "trajectory_fes": f"artifacts/trajectory_analysis/iter_{evidence_iteration:03d}/fes_summary.json" if fes else "",
            "conformation": f"artifacts/conformation/iter_{evidence_iteration:03d}/conformation_evidence.json" if conformation else "",
            "previous_conformation": f"artifacts/conformation/iter_{evidence_iteration - 1:03d}/conformation_evidence.json" if previous_conformation else "",
        },
    }


def _phase_control_bundle(phase: str, settings: dict, evidence: dict, base: dict) -> dict:
    """Build phase-specific generation, MD, and V_phi controls.

    Args:
        phase: Selected phase.
        settings: Run settings.
        evidence: Phase evidence snapshot.
        base: Base Boltz parameter dictionary.

    Returns:
        Flat control bundle used by workflow stages.
    """

    target_conformers = int(settings.get("target_conformers_per_problem", 6) or 6)
    diversification_strength = float(settings.get("diversification_strength", 1.0) or 1.0)
    replicates = int(settings.get("md_replicates_per_candidate", 2) or 2)
    cluster_cap = int(settings.get("md_max_clusters_per_problem", 10) or 10)
    cluster_threshold = float(settings.get("md_cluster_rmsd_threshold_angstrom", 2.5) or 2.5)
    adapter_anchor_weight = float(settings.get("adapter_anchor_weight", 0.1) or 0.1)
    adapter_min_loss_weight = float(settings.get("adapter_min_loss_weight", 0.05) or 0.05)
    adapter_max_loss_weight = float(settings.get("adapter_max_loss_weight", 2.0) or 2.0)
    adapter_max_sample_weight = float(settings.get("adapter_max_sample_weight", 2.0) or 2.0)
    rerank_min_sample_weight = float(settings.get("rerank_policy_min_sample_weight", 0.1) or 0.1)
    boltz_use_potentials = bool(settings.get("boltz_use_potentials", False))
    boltz_potential_args = settings.get("boltz_potential_args")
    if _is_legacy_boltz_potential_args(boltz_potential_args):
        boltz_potential_args = None
    v_phi_mode = "coverage_bias"
    md_budget_multiplier = 1.25
    if phase == "transition":
        target_conformers = min(10, max(5, target_conformers))
        diversification_strength = max(0.5, min(2.0, diversification_strength))
        replicates = max(2, replicates)
        cluster_cap = min(10, max(8, cluster_cap))
        cluster_threshold = min(3.0, max(2.0, cluster_threshold))
        adapter_anchor_weight = max(0.08, adapter_anchor_weight)
        adapter_min_loss_weight = max(0.05, adapter_min_loss_weight)
        adapter_max_loss_weight = min(2.0, max(1.6, adapter_max_loss_weight))
        adapter_max_sample_weight = min(2.0, max(1.5, adapter_max_sample_weight))
        rerank_min_sample_weight = max(0.15, rerank_min_sample_weight)
        md_budget_multiplier = 1.0
        v_phi_mode = "mixed_bias"
        boltz_use_potentials = bool(settings.get("v_phi_model_path"))
    elif phase == "refinement":
        target_conformers = min(8, max(4, target_conformers - 1))
        diversification_strength = max(0.5, min(1.2, diversification_strength * 0.85))
        replicates = max(1, replicates - 1)
        cluster_cap = min(8, max(6, cluster_cap - 2))
        cluster_threshold = max(1.5, min(2.2, cluster_threshold - 0.3))
        adapter_anchor_weight = max(0.12, adapter_anchor_weight)
        adapter_min_loss_weight = max(0.08, adapter_min_loss_weight)
        adapter_max_loss_weight = min(1.5, max(1.2, adapter_max_loss_weight))
        adapter_max_sample_weight = min(1.8, max(1.2, adapter_max_sample_weight))
        rerank_min_sample_weight = max(0.2, rerank_min_sample_weight)
        md_budget_multiplier = 0.75
        v_phi_mode = "basin_bias"
        boltz_use_potentials = bool(settings.get("v_phi_model_path"))
    else:
        target_conformers = min(10, max(6, target_conformers + 2))
        diversification_strength = min(2.0, max(1.1, diversification_strength * 1.25))
        replicates = max(2, replicates)
        cluster_cap = 10
        cluster_threshold = max(2.5, cluster_threshold)
        adapter_anchor_weight = max(0.05, adapter_anchor_weight)
        adapter_min_loss_weight = max(0.05, adapter_min_loss_weight)
        adapter_max_loss_weight = min(2.0, max(1.8, adapter_max_loss_weight))
        adapter_max_sample_weight = min(2.0, max(1.8, adapter_max_sample_weight))
        rerank_min_sample_weight = max(0.1, rerank_min_sample_weight)
        md_budget_multiplier = 1.25
        v_phi_mode = "coverage_bias"
        boltz_use_potentials = False
    trajectory_guided_generation = evidence.get("trajectory_label_source") == TRUE_TRAJECTORY_ANALYSIS
    if trajectory_guided_generation and bool(settings.get("trajectory_guided_enable_boltz_builtin_potentials", True)):
        boltz_use_potentials = True
    return {
        "target_conformers_per_problem": target_conformers,
        "diversification_strength": round(diversification_strength, 3),
        "md_replicates_per_candidate": replicates,
        "md_max_clusters_per_problem": cluster_cap,
        "md_cluster_rmsd_threshold_angstrom": round(cluster_threshold, 3),
        "md_budget_multiplier": round(md_budget_multiplier, 3),
        "boltz_use_potentials": boltz_use_potentials,
        "boltz_potential_args": boltz_potential_args,
        "v_phi_phase_mode": v_phi_mode,
        "trajectory_guided_generation": bool(trajectory_guided_generation),
        "trajectory_guidance_source": evidence.get("source_artifacts", {}).get("trajectory_msm") or evidence.get("source_artifacts", {}).get("trajectory_fes"),
        "trajectory_guided_boltz_builtin_potentials": bool(boltz_use_potentials and trajectory_guided_generation),
        "adapter_anchor_weight": round(adapter_anchor_weight, 4),
        "adapter_min_loss_weight": round(adapter_min_loss_weight, 4),
        "adapter_max_loss_weight": round(adapter_max_loss_weight, 4),
        "adapter_max_sample_weight": round(adapter_max_sample_weight, 4),
        "rerank_policy_min_sample_weight": round(rerank_min_sample_weight, 4),
        "trajectory_state_count": int(evidence.get("effective_state_count", 0) or 0),
        "trajectory_transition_count": int(evidence.get("effective_transition_count", 0) or 0),
        "trajectory_label_source": evidence.get("trajectory_label_source"),
    }


def _phase_generation_targets(phase: str, evidence: dict, controls: dict, settings: dict) -> dict:
    """Build the generation target payload for one phase.

    Args:
        phase: Selected phase.
        evidence: Phase evidence snapshot.
        controls: Phase control bundle.
        settings: Run settings.

    Returns:
        Generation-target payload.
    """

    if phase == "refinement":
        targets = [
            {
                "region_id": "stable_basin_core",
                "priority": 0.95,
                "mode": "basin_refinement",
                "reason": "Stable trajectory labels indicate the dominant basin should be sharpened.",
            },
            {
                "region_id": "near_fel_minimum",
                "priority": 0.8,
                "mode": "local_basin_search",
                "reason": "Near-FEL minima should be retained as high-confidence generation anchors.",
            },
        ]
    elif phase == "exploration":
        targets = [
            {
                "region_id": "coverage_gap_region",
                "priority": 0.95,
                "mode": "diverse_search",
                "reason": "Early evidence still leaves unvisited candidate regions.",
            },
            {
                "region_id": "transition_edge",
                "priority": 0.85,
                "mode": "boundary_probe",
                "reason": "Transition edges are the best source of information gain.",
            },
            {
                "region_id": "uncertain_hole",
                "priority": 0.75,
                "mode": "uncertainty_probe",
                "reason": "High-uncertainty regions need more sampling support.",
            },
        ]
    else:
        targets = [
            {
                "region_id": "transition_edge",
                "priority": 0.9,
                "mode": "mixed_search",
                "reason": "Mixed labels suggest a balance of diversity and stability is still needed.",
            },
            {
                "region_id": "stable_basin_core",
                "priority": 0.75,
                "mode": "fold_preserving_search",
                "reason": "Retain the stable basin while probing nearby alternatives.",
            },
        ]
    return {
        "schema_version": GENERATION_TARGETS_SCHEMA_VERSION,
        "phase": phase,
        "target_count": len(targets),
        "target_conformers_per_problem": controls.get("target_conformers_per_problem"),
        "md_budget_multiplier": controls.get("md_budget_multiplier"),
        "md_replicates_per_candidate": controls.get("md_replicates_per_candidate"),
        "md_max_clusters_per_problem": controls.get("md_max_clusters_per_problem"),
        "targets": targets,
        "selection_weights": {
            "coverage_gap": round(0.45 if phase == "exploration" else 0.25 if phase == "transition" else 0.15, 3),
            "transition_edge": round(0.30 if phase == "exploration" else 0.35 if phase == "transition" else 0.15, 3),
            "stable_basin": round(0.10 if phase == "exploration" else 0.20 if phase == "transition" else 0.45, 3),
            "near_fel_minimum": round(0.05 if phase == "exploration" else 0.20 if phase == "transition" else 0.25, 3),
        },
        "evidence_summary": {
            "label_count": evidence.get("label_count"),
            "stable_fraction": evidence.get("stable_fraction"),
            "coverage_fraction": evidence.get("coverage_fraction"),
            "replicate_coverage_fraction": evidence.get("replicate_coverage_fraction"),
            "effective_state_count": evidence.get("effective_state_count"),
            "effective_transition_count": evidence.get("effective_transition_count"),
            "trajectory_label_source": evidence.get("trajectory_label_source"),
        },
    }


def _phase_target_manifold_regions(
    phase: str,
    iteration: int,
    evidence: dict,
    controls: dict,
    generation_targets: dict,
    settings: dict,
) -> dict:
    """Build the target-manifold region payload for one phase.

    Args:
        phase: Selected phase.
        iteration: Planned iteration.
        evidence: Phase evidence snapshot.
        controls: Phase control bundle.
        generation_targets: Generation-target payload.
        settings: Run settings with optional bounds.

    Returns:
        Target-manifold region payload with coverage-change summaries and condition encodings.
    """

    conformation = evidence.get("conformation", {}) if isinstance(evidence.get("conformation"), dict) else {}
    previous_conformation = evidence.get("previous_conformation", {}) if isinstance(evidence.get("previous_conformation"), dict) else {}
    current_counts = _normalized_count_map(conformation.get("manifold_region_counts"))
    previous_counts = _normalized_count_map(previous_conformation.get("manifold_region_counts"))
    current_total = max(1, sum(current_counts.values()) or _optional_int(conformation.get("candidate_count")) or 1)
    previous_total = max(1, sum(previous_counts.values()) or _optional_int(previous_conformation.get("candidate_count")) or 1)
    target_index = {str(target.get("region_id")): target for target in (generation_targets.get("targets") or []) if isinstance(target, dict)}

    if phase == "exploration":
        priority_by_region = {
            "stable_basin_core": 0.55,
            "coverage_gap_region": 0.90,
            "uncertain_hole": 0.80,
            "transition_edge": 0.95,
        }
        mode_by_region = {
            "stable_basin_core": "mixed",
            "coverage_gap_region": "explicit",
            "uncertain_hole": "mixed",
            "transition_edge": "implicit",
        }
    elif phase == "refinement":
        priority_by_region = {
            "stable_basin_core": 0.95,
            "coverage_gap_region": 0.60,
            "uncertain_hole": 0.45,
            "transition_edge": 0.65,
        }
        mode_by_region = {
            "stable_basin_core": "explicit",
            "coverage_gap_region": "implicit",
            "uncertain_hole": "implicit",
            "transition_edge": "mixed",
        }
    else:
        priority_by_region = {
            "stable_basin_core": 0.82,
            "coverage_gap_region": 0.78,
            "uncertain_hole": 0.72,
            "transition_edge": 0.92,
        }
        mode_by_region = {
            "stable_basin_core": "explicit",
            "coverage_gap_region": "mixed",
            "uncertain_hole": "mixed",
            "transition_edge": "mixed",
        }

    region_aliases = {
        "stable_basin_core": ["stable_basin_core", "near_fel_minimum"],
        "coverage_gap_region": ["coverage_gap_region", "transition_edge"],
        "uncertain_hole": ["uncertain_hole", "coverage_gap_region"],
        "transition_edge": ["transition_edge", "coverage_gap_region"],
    }
    region_kinds = {
        "stable_basin_core": "basin",
        "coverage_gap_region": "edge",
        "uncertain_hole": "hole",
        "transition_edge": "transition",
    }

    regions = []
    condition_mode_counts = {"explicit": 0, "implicit": 0, "mixed": 0}
    region_count_deltas: dict[str, int | None] = {}
    region_fraction_deltas: dict[str, float | None] = {}

    for region_id in ("stable_basin_core", "coverage_gap_region", "uncertain_hole", "transition_edge"):
        source_target_ids = [target_id for target_id in region_aliases[region_id] if target_id in target_index]
        if not source_target_ids:
            source_target_ids = list(region_aliases[region_id])
        current_count = int(current_counts.get(region_id, 0) or 0)
        previous_count = int(previous_counts.get(region_id, 0) or 0) if previous_counts else 0
        current_fraction = round(current_count / current_total, 4)
        previous_fraction = round(previous_count / previous_total, 4) if previous_counts else None
        delta_count = current_count - previous_count if previous_counts else None
        delta_fraction = round(current_fraction - previous_fraction, 4) if previous_fraction is not None else None
        condition_mode = mode_by_region[region_id]
        priority = priority_by_region[region_id]
        stable_fraction = float(evidence.get("stable_fraction", 0.0) or 0.0)
        replicate_coverage = float(evidence.get("replicate_coverage_fraction", 0.0) or 0.0)
        coverage_fraction = float(evidence.get("coverage_fraction", 0.0) or 0.0)
        transition_proxy = float(max(0.0, min(1.0, 1.0 - stable_fraction)))

        explicit_condition = None
        implicit_latent_condition = None
        mixed_condition = None
        if condition_mode == "explicit":
            explicit_condition = {
                "anchor_region_id": region_id,
                "anchor_generation_target_ids": source_target_ids,
                "preferred_stable_fraction": round(max(0.5, stable_fraction), 4),
                "minimum_replicate_coverage_fraction": round(max(0.35, replicate_coverage), 4),
                "minimum_region_fraction": round(max(0.15, current_fraction), 4),
                "maximum_transition_proxy": round(max(0.2, 1.0 - stable_fraction * 0.6), 4),
            }
        elif condition_mode == "implicit":
            implicit_latent_condition = {
                "anchor_region_id": region_id,
                "latent_bias": region_id,
                "anchor_generation_target_ids": source_target_ids,
                "bias_strength": round(0.25 if phase == "refinement" else 0.35 if phase == "transition" else 0.45, 4),
                "target_transition_proxy": round(max(0.25, transition_proxy), 4),
                "min_coverage_fraction": round(max(0.2, coverage_fraction * 0.75), 4),
            }
        else:
            mixed_condition = {
                "explicit": {
                    "anchor_region_id": region_id,
                    "anchor_generation_target_ids": source_target_ids,
                    "preferred_stable_fraction": round(max(0.45, stable_fraction), 4),
                    "minimum_region_fraction": round(max(0.1, current_fraction), 4),
                },
                "latent": {
                    "latent_bias": region_id,
                    "bias_strength": round(0.30 if phase == "refinement" else 0.40, 4),
                    "target_transition_proxy": round(max(0.25, transition_proxy), 4),
                },
            }

        regions.append(
            {
                "region_id": region_id,
                "region_kind": region_kinds[region_id],
                "condition_mode": condition_mode,
                "priority": priority,
                "source_generation_target_ids": source_target_ids,
                "coverage_change": {
                    "current_count": current_count,
                    "previous_count": previous_count if previous_counts else None,
                    "delta_count": delta_count,
                    "current_fraction": current_fraction,
                    "previous_fraction": previous_fraction,
                    "delta_fraction": delta_fraction,
                    "trend": _coverage_trend(delta_count),
                },
                "explicit_condition": explicit_condition,
                "implicit_latent_condition": implicit_latent_condition,
                "mixed_condition": mixed_condition,
                "coverage_status": "covered" if current_count > 0 else "uncovered",
                "reason": _target_region_reason(
                    region_id,
                    region_kinds[region_id],
                    phase,
                    stable_fraction,
                    current_count,
                    current_fraction,
                    source_target_ids,
                ),
            }
        )
        condition_mode_counts[condition_mode] += 1
        region_count_deltas[region_id] = delta_count
        region_fraction_deltas[region_id] = delta_fraction

    previous_md_coverage_fraction = float(previous_conformation.get("sampling_sufficiency", {}).get("coverage_fraction", 0.0) or 0.0) if previous_conformation else None
    previous_md_replicate_coverage_fraction = float(previous_conformation.get("sampling_sufficiency", {}).get("replicate_coverage_fraction", previous_md_coverage_fraction or 0.0) or 0.0) if previous_conformation else None
    current_md_coverage_fraction = float(conformation.get("sampling_sufficiency", {}).get("coverage_fraction", evidence.get("coverage_fraction", 0.0)) or evidence.get("coverage_fraction", 0.0) or 0.0)
    current_md_replicate_coverage_fraction = float(conformation.get("sampling_sufficiency", {}).get("replicate_coverage_fraction", evidence.get("replicate_coverage_fraction", current_md_coverage_fraction)) or evidence.get("replicate_coverage_fraction", current_md_coverage_fraction) or 0.0)
    if previous_md_coverage_fraction is None:
        coverage_fraction_delta = None
        replicate_coverage_fraction_delta = None
    else:
        coverage_fraction_delta = round(current_md_coverage_fraction - previous_md_coverage_fraction, 4)
        replicate_coverage_fraction_delta = round(current_md_replicate_coverage_fraction - previous_md_replicate_coverage_fraction, 4)

    target_ids = [str(target.get("region_id")) for target in (generation_targets.get("targets") or []) if isinstance(target, dict)]
    return {
        "schema_version": TARGET_MANIFOLD_REGIONS_SCHEMA_VERSION,
        "phase": phase,
        "phase_rank": PHASE_SEQUENCE.index(phase),
        "iteration": iteration,
        "evidence_iteration": evidence.get("conformation", {}).get("iteration", evidence.get("evidence_iteration")),
        "region_count": len(regions),
        "generation_target_summary": {
            "target_count": generation_targets.get("target_count", 0),
            "target_ids": target_ids,
            "selection_weights": generation_targets.get("selection_weights", {}),
        },
        "encoding_summary": {
            "condition_mode_counts": condition_mode_counts,
            "dominant_mode": max(condition_mode_counts, key=condition_mode_counts.get) if regions else "none",
        },
        "coverage_summary": {
            "current_md_coverage_fraction": round(current_md_coverage_fraction, 4),
            "previous_md_coverage_fraction": round(previous_md_coverage_fraction, 4) if previous_md_coverage_fraction is not None else None,
            "md_coverage_fraction_delta": coverage_fraction_delta,
            "current_md_replicate_coverage_fraction": round(current_md_replicate_coverage_fraction, 4),
            "previous_md_replicate_coverage_fraction": round(previous_md_replicate_coverage_fraction, 4) if previous_md_replicate_coverage_fraction is not None else None,
            "md_replicate_coverage_fraction_delta": replicate_coverage_fraction_delta,
            "current_region_counts": current_counts,
            "previous_region_counts": previous_counts,
            "region_count_deltas": region_count_deltas,
            "region_fraction_deltas": region_fraction_deltas,
        },
        "regions": regions,
        "source_artifacts": {
            "conformation": f"artifacts/conformation/iter_{evidence.get('evidence_iteration', iteration - 1):03d}/conformation_evidence.json" if conformation else "",
            "previous_conformation": f"artifacts/conformation/iter_{max(1, int(evidence.get('evidence_iteration', iteration - 1)) - 1):03d}/conformation_evidence.json" if previous_conformation else "",
            "convergence": f"artifacts/convergence/iter_{evidence.get('evidence_iteration', iteration - 1):03d}/convergence_summary.json" if evidence.get("convergence") else "",
            "trajectory_msm": f"artifacts/trajectory_analysis/iter_{evidence.get('evidence_iteration', iteration - 1):03d}/msm_summary.json" if evidence.get("trajectory") else "",
            "trajectory_fes": f"artifacts/trajectory_analysis/iter_{evidence.get('evidence_iteration', iteration - 1):03d}/fes_summary.json" if evidence.get("fes") else "",
        },
    }


def _phase_loss_weight_schedule(phase: str, evidence: dict, controls: dict, settings: dict) -> dict:
    """Build the loss-weight schedule for adapter and rerank training.

    Args:
        phase: Selected phase.
        evidence: Phase evidence snapshot.
        controls: Phase control bundle.
        settings: Run settings.

    Returns:
        Loss-weight schedule payload.
    """

    if phase == "refinement":
        weights = {
            "coverage": 0.12,
            "diversity": 0.08,
            "transition": 0.08,
            "stability": 0.32,
            "physics": 0.30,
            "uncertainty": 0.10,
        }
    elif phase == "transition":
        weights = {
            "coverage": 0.22,
            "diversity": 0.18,
            "transition": 0.20,
            "stability": 0.18,
            "physics": 0.14,
            "uncertainty": 0.08,
        }
    else:
        weights = {
            "coverage": 0.30,
            "diversity": 0.28,
            "transition": 0.18,
            "stability": 0.10,
            "physics": 0.08,
            "uncertainty": 0.06,
        }
    total = max(1e-8, sum(weights.values()))
    normalized = {key: round(value / total, 4) for key, value in weights.items()}
    return {
        "schema_version": LOSS_WEIGHT_SCHEDULE_SCHEMA_VERSION,
        "phase": phase,
        "weights": normalized,
        "adapter_anchor_weight": controls.get("adapter_anchor_weight"),
        "adapter_min_loss_weight": controls.get("adapter_min_loss_weight"),
        "adapter_max_loss_weight": controls.get("adapter_max_loss_weight"),
        "adapter_max_sample_weight": controls.get("adapter_max_sample_weight"),
        "rerank_policy_min_sample_weight": controls.get("rerank_policy_min_sample_weight"),
        "evidence_summary": {
            "label_count": evidence.get("label_count"),
            "stable_fraction": evidence.get("stable_fraction"),
            "coverage_fraction": evidence.get("coverage_fraction"),
            "trajectory_label_source": evidence.get("trajectory_label_source"),
        },
        "settings_update": {
            "adapter_anchor_weight": controls.get("adapter_anchor_weight"),
            "adapter_min_loss_weight": controls.get("adapter_min_loss_weight"),
            "adapter_max_loss_weight": controls.get("adapter_max_loss_weight"),
            "adapter_max_sample_weight": controls.get("adapter_max_sample_weight"),
            "rerank_policy_min_sample_weight": controls.get("rerank_policy_min_sample_weight"),
        },
    }


def _phase_transition_policy(phase: str, evidence: dict, controls: dict, settings: dict) -> dict:
    """Build the transition policy for the current phase.

    Args:
        phase: Selected phase.
        evidence: Phase evidence snapshot.
        controls: Phase control bundle.
        settings: Run settings.

    Returns:
        Transition-policy payload.
    """

    return {
        "current_phase": phase,
        "stay_if": {
            "exploration": "coverage_fraction < 0.3 or label_count == 0",
            "transition": "stable_fraction < 0.65 and coverage_fraction < 0.5",
            "refinement": "stable_fraction >= 0.55 and coverage_fraction >= 0.45",
        }.get(phase, ""),
        "advance_to_transition_when": {
            "coverage_fraction": 0.35,
            "label_count": 1,
            "information_gain_proxy": 0.35,
        },
        "advance_to_refinement_when": {
            "stable_fraction": float(settings.get("phase_refinement_stable_fraction", 0.65) or 0.65),
            "coverage_fraction": 0.5,
            "effective_state_count": 2,
            "effective_transition_count": 1,
        },
        "evidence_summary": {
            "label_count": evidence.get("label_count"),
            "stable_fraction": evidence.get("stable_fraction"),
            "coverage_fraction": evidence.get("coverage_fraction"),
            "replicate_coverage_fraction": evidence.get("replicate_coverage_fraction"),
            "effective_state_count": evidence.get("effective_state_count"),
            "effective_transition_count": evidence.get("effective_transition_count"),
            "information_gain_proxy": evidence.get("information_gain_proxy"),
        },
    }


def _phase_settings_update(
    phase: str,
    iteration: int,
    rationale: str,
    evidence: dict,
    generation_controls: dict,
    control_bundle: dict,
    generation_targets: dict,
    loss_weight_schedule: dict,
    transition_policy: dict,
    target_manifold_regions: dict,
    settings: dict,
) -> dict:
    """Build a settings update that makes the phase state actionable.

    Args:
        phase: Selected phase.
        iteration: Planned iteration.
        rationale: Phase rationale string.
        evidence: Phase evidence snapshot.
        generation_controls: Boltz generation controls.
        control_bundle: Phase-wide control bundle.
        generation_targets: Phase target payload.
        loss_weight_schedule: Loss-weight schedule payload.
        transition_policy: Phase transition policy payload.
        target_manifold_regions: Target-manifold region payload.
        settings: Run settings for optional defaults.

    Returns:
        Settings update dictionary to persist into `run_settings.json`.
    """

    updates = {
        "current_phase": phase,
        "current_phase_rank": PHASE_SEQUENCE.index(phase),
        "planned_phase": phase,
        "planned_phase_iteration": iteration,
        "planned_phase_rationale": rationale,
        "planned_phase_information_gain_proxy": evidence.get("information_gain_proxy"),
        "planned_phase_confidence": evidence.get("phase_confidence"),
        "planned_phase_generation_targets": generation_targets,
        "planned_phase_loss_weight_schedule": loss_weight_schedule,
        "planned_phase_transition_policy": transition_policy,
        "planned_phase_target_manifold_regions": target_manifold_regions,
        "planned_target_manifold_regions": target_manifold_regions,
        "planned_phase_state_schema_version": PHASE_STATE_SCHEMA_VERSION,
        "planned_target_manifold_regions_schema_version": target_manifold_regions.get("schema_version"),
        "target_conformers_per_problem": control_bundle.get("target_conformers_per_problem"),
        "diversification_strength": control_bundle.get("diversification_strength"),
        "md_replicates_per_candidate": control_bundle.get("md_replicates_per_candidate"),
        "md_max_clusters_per_problem": control_bundle.get("md_max_clusters_per_problem"),
        "md_cluster_rmsd_threshold_angstrom": control_bundle.get("md_cluster_rmsd_threshold_angstrom"),
        "md_budget_multiplier": control_bundle.get("md_budget_multiplier"),
        "boltz_use_potentials": control_bundle.get("boltz_use_potentials"),
        "trajectory_guided_generation": control_bundle.get("trajectory_guided_generation"),
        "trajectory_guidance_source": control_bundle.get("trajectory_guidance_source"),
        "trajectory_guided_boltz_builtin_potentials": control_bundle.get("trajectory_guided_boltz_builtin_potentials"),
        "v_phi_phase_mode": control_bundle.get("v_phi_phase_mode"),
        "boltz_potential_args": control_bundle.get("boltz_potential_args"),
        "adapter_anchor_weight": loss_weight_schedule.get("adapter_anchor_weight"),
        "adapter_min_loss_weight": loss_weight_schedule.get("adapter_min_loss_weight"),
        "adapter_max_loss_weight": loss_weight_schedule.get("adapter_max_loss_weight"),
        "adapter_max_sample_weight": loss_weight_schedule.get("adapter_max_sample_weight"),
        "rerank_policy_min_sample_weight": loss_weight_schedule.get("rerank_policy_min_sample_weight"),
        "phase_control_bundle": control_bundle,
    }
    updates["phase_state_source"] = {
        "trajectory_label_source": evidence.get("trajectory_label_source"),
        "trajectory_msm_status": evidence.get("trajectory_msm_status"),
        "trajectory_fes_status": evidence.get("trajectory_fes_status"),
        "conformation_region_count": len(evidence.get("conformation_manifold_region_counts", {}) or {}),
    }
    return updates


def _is_legacy_boltz_potential_args(value: object) -> bool:
    """Return whether a Boltz potential args template uses removed V_phi flags.

    Args:
        value: Configured potential args template.

    Returns:
        True when the template is the legacy standard-incompatible V_phi hook.
    """

    text = str(value or "")
    return "--potential-model" in text or "--potential-sha" in text


def _phase_information_gain(
    coverage_fraction: float,
    replicate_coverage_fraction: float,
    stable_fraction: float,
    mean_confidence: float,
    effective_state_count: int,
    effective_transition_count: int,
    state_novelty_count: int,
) -> float:
    """Estimate a phase-selection information-gain proxy.

    Args:
        coverage_fraction: Latest MD coverage fraction.
        replicate_coverage_fraction: Latest MD replicate coverage fraction.
        stable_fraction: Fraction of labels indicating stable structures.
        mean_confidence: Mean label confidence.
        effective_state_count: Trajectory or proxy state count.
        effective_transition_count: Trajectory or proxy transition count.
        state_novelty_count: Number of newly observed coarse states.

    Returns:
        Normalized information-gain proxy in the range [0, 1].
    """

    state_term = min(1.0, effective_state_count / 4.0)
    transition_term = min(1.0, effective_transition_count / 4.0)
    novelty_term = min(1.0, state_novelty_count / 4.0)
    score = (
        0.28 * max(0.0, min(1.0, coverage_fraction))
        + 0.12 * max(0.0, min(1.0, replicate_coverage_fraction))
        + 0.20 * max(0.0, min(1.0, stable_fraction))
        + 0.12 * max(0.0, min(1.0, mean_confidence))
        + 0.14 * state_term
        + 0.10 * transition_term
        + 0.04 * novelty_term
    )
    return round(max(0.0, min(1.0, score)), 4)


def _phase_confidence(
    coverage_fraction: float,
    stable_fraction: float,
    mean_confidence: float,
    effective_state_count: int,
    effective_transition_count: int,
) -> float:
    """Estimate confidence in the selected phase decision.

    Args:
        coverage_fraction: Latest MD coverage fraction.
        stable_fraction: Fraction of labels indicating stable structures.
        mean_confidence: Mean label confidence.
        effective_state_count: Trajectory or proxy state count.
        effective_transition_count: Trajectory or proxy transition count.

    Returns:
        Normalized confidence score in the range [0, 1].
    """

    score = (
        0.30 * max(0.0, min(1.0, coverage_fraction))
        + 0.30 * max(0.0, min(1.0, stable_fraction))
        + 0.20 * max(0.0, min(1.0, mean_confidence))
        + 0.10 * min(1.0, effective_state_count / 3.0)
        + 0.10 * min(1.0, effective_transition_count / 3.0)
    )
    return round(max(0.0, min(1.0, score)), 4)


def _clamp_parameters(selected: dict, settings: dict) -> dict:
    """Clamp schedule parameters to user/hardware limits.

    Args:
        selected: Selected parameter dictionary.
        settings: Run settings containing optional max bounds.

    Returns:
        Clamped parameter dictionary.
    """

    max_steps = int(settings.get("boltz_max_sampling_steps", max(200, int(settings.get("boltz_sampling_steps", 200)))))
    max_diffusion = int(settings.get("boltz_max_diffusion_samples", max(1, int(settings.get("boltz_diffusion_samples", 1)))))
    max_parallel = int(settings.get("boltz_max_parallel_samples", 1))
    selected["sampling_steps"] = max(20, min(int(selected["sampling_steps"]), max_steps))
    selected["diffusion_samples"] = max(1, min(int(selected["diffusion_samples"]), max_diffusion))
    selected["max_parallel_samples"] = max(1, min(int(selected["max_parallel_samples"]), max_parallel, selected["diffusion_samples"]))
    if selected.get("step_scale") is not None:
        selected["step_scale"] = round(max(0.5, min(float(selected["step_scale"]), 3.0)), 4)
    return selected


def _optional_float(value) -> float | None:
    """Convert optional numeric setting to float.

    Args:
        value: Optional scalar value.

    Returns:
        Float value or None.
    """

    if value is None:
        return None
    return float(value)


def _optional_int(value) -> int | None:
    """Convert optional numeric setting to int.

    Args:
        value: Optional scalar value.

    Returns:
        Integer value or None.
    """

    if value is None:
        return None
    return int(value)


def _normalized_count_map(payload: object) -> dict[str, int]:
    """Normalize a count map to string keys and integer counts.

    Args:
        payload: Optional mapping of count labels.

    Returns:
        Normalized count dictionary.
    """

    if not isinstance(payload, dict):
        return {}
    normalized: dict[str, int] = {}
    for key, value in payload.items():
        try:
            normalized[str(key)] = int(value or 0)
        except Exception:
            normalized[str(key)] = 0
    return normalized


def _coverage_trend(delta_count: int | None) -> str:
    """Convert a count delta into a short trend label.

    Args:
        delta_count: Optional count delta between consecutive iterations.

    Returns:
        Trend label used by reports.
    """

    if delta_count is None:
        return "unknown"
    if delta_count > 0:
        return "up"
    if delta_count < 0:
        return "down"
    return "flat"


def _target_region_reason(
    region_id: str,
    region_kind: str,
    phase: str,
    stable_fraction: float,
    current_count: int,
    current_fraction: float,
    source_target_ids: list[str],
) -> str:
    """Summarize why a target-manifold region is being tracked.

    Args:
        region_id: Region identifier.
        region_kind: Basin/edge/hole/transition label.
        phase: Current phase label.
        stable_fraction: Stable-label fraction from the current evidence.
        current_count: Current manifold-region count.
        current_fraction: Current fraction of the manifold-region counts.
        source_target_ids: Source generation-target IDs linked to this region.

    Returns:
        Human-readable rationale string.
    """

    if region_kind == "basin":
        if stable_fraction >= 0.5:
            return "Stable basin evidence is strong enough to drive local refinement."
        return "Stable basin remains a useful anchor while broader evidence is still mixed."
    if region_kind == "transition":
        return "Transition-region sampling is the most direct source of information gain."
    if region_kind == "hole":
        if current_count == 0:
            return "Uncertain hole remains uncovered and should be probed explicitly."
        return "Uncertain hole still needs additional support before it can be trusted."
    if phase == "refinement":
        return "Coverage edges are still being monitored to avoid collapse into a single basin."
    if current_fraction < 0.2:
        return f"Coverage gap remains sparse; source targets={source_target_ids}."
    return f"Edge coverage is being tracked to balance exploration and stability."


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON from disk with a default fallback.

    Args:
        path: JSON file path.
        default: Value returned when the file is missing.

    Returns:
        Parsed JSON object or default.
    """

    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


# End of file: builds auditable Boltz sampling schedules and settings updates.
