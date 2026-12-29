from __future__ import annotations

import json
from dataclasses import asdict

from project_agents.evaluation.outputs import TrajectoryAnalysisDecisionDraft, coerce_trajectory_analysis_decision
from project_tool.md.trajectory_analysis import (
    build_trajectory_analysis_schedule,
    execute_trajectory_analysis_schedule,
    validate_trajectory_analysis_schedule,
    write_trajectory_analysis_schedule,
)
from project_tool.md.trajectory_schema import (
    build_trajectory_analysis_manifest,
    render_trajectory_contract_report,
    validate_trajectory_analysis_manifest,
    write_trajectory_analysis_manifest,
)
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact, write_artifact
from project_tool.runtime.core.progress import ProgressReporter
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_tool.workflow.base import StageResult, WorkflowStage


class TrajectoryAnalysisStage(WorkflowStage):
    """Coordinate trajectory-analysis decisions after MD summary analysis.

    Args:
        llm_runtime: Optional LLM runtime. When unavailable, deterministic
            fallback emits blockers and scheduling guidance without claiming true
            trajectory-derived labels.

    Returns:
        StageResult with trajectory contract and Agent decision artifacts.
    """

    name = "TrajectoryAnalysisAgent"
    stage_name = "TrajectoryAnalysisStage"
    next_agent = "PhysicalLabelAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Build trajectory-analysis contract and ask the Agent for decisions.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            StageResult with manifest/report/decision artifacts and blockers.
        """

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        run_summary_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_run_summary.json"
        protocol_path = ctx.run_dir / f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json"
        if not run_summary_path.exists():
            raise FileNotFoundError(f"missing MD run summary: {run_summary_path}")
        if not protocol_path.exists():
            raise FileNotFoundError(f"missing MD protocol bundle: {protocol_path}")
        md_run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        protocol_bundle = json.loads(protocol_path.read_text(encoding="utf-8"))

        manifest = build_trajectory_analysis_manifest(ctx.run_dir, iteration, md_run_summary, protocol_bundle, settings)
        validation = validate_trajectory_analysis_manifest(manifest)
        paths = write_trajectory_analysis_manifest(ctx.run_dir, manifest)
        manifest_artifact = register_artifact(ctx, "trajectory_analysis.manifest", paths["manifest"], self.name)
        report_artifact = register_artifact(ctx, "trajectory_analysis.report", paths["report"], self.name)

        decision = self._decide(ctx, iteration, manifest, validation, input_artifacts)
        decision_payload = {
            "schema_version": "trajectory-analysis-decision-v1",
            "iteration": iteration,
            "agent_name": self.name,
            "decision": asdict(decision),
            "contract_validation": validation,
            "manifest_path": paths["manifest"],
            "contract_report_path": paths["report"],
            "safety_boundaries": _safety_boundaries(),
        }
        decision_artifact = write_artifact(
            ctx,
            "trajectory_analysis.decision",
            f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_decision.json",
            json.dumps(decision_payload, ensure_ascii=False, indent=2),
            self.name,
        )
        decision_report_artifact = write_artifact(
            ctx,
            "trajectory_analysis.decision_report",
            f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_decision.md",
            _render_decision_report(decision_payload),
            self.name,
        )
        schedule = build_trajectory_analysis_schedule(ctx.run_dir, iteration, manifest, decision_payload, settings)
        schedule_validation = validate_trajectory_analysis_schedule(schedule)
        schedule_paths = write_trajectory_analysis_schedule(ctx.run_dir, schedule)
        schedule_artifact = register_artifact(ctx, "trajectory_analysis.schedule", schedule_paths["schedule"], self.name)
        schedule_report_artifact = register_artifact(ctx, "trajectory_analysis.schedule_report", schedule_paths["report"], self.name)
        execution_payload = execute_trajectory_analysis_schedule(
            ctx.run_dir,
            iteration,
            manifest,
            schedule,
            settings,
            ProgressReporter(ctx, self.name, iteration),
        )
        execution_artifacts = _register_execution_artifacts(ctx, self.name, execution_payload)
        state_labels_path = _state_labels_path_from_execution(execution_payload)
        ctx.update_run_settings(
            last_trajectory_analysis_status=manifest.get("analysis_status"),
            last_trajectory_analysis_decision_status=decision.decision_status,
            last_trajectory_analysis_schedule_status=schedule.get("schedule_status"),
            last_trajectory_analysis_execution_status=execution_payload.get("execution_status"),
            last_trajectory_analysis_state_labels=state_labels_path,
            trajectory_analysis_manifest=paths["manifest"],
            trajectory_analysis_decision=decision_artifact.path,
            trajectory_analysis_schedule=schedule_artifact.path,
            trajectory_analysis_execution=execution_payload.get("paths", {}).get("execution_summary_json"),
            trajectory_analysis_state_labels=state_labels_path,
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "trajectory_analysis_execution",
            (
                f"iteration={iteration} manifest_status={manifest.get('analysis_status')} "
                f"decision={decision.decision_status} schedule={schedule.get('schedule_status')} "
                f"execution={execution_payload.get('execution_status')} "
                f"usable_jobs={manifest.get('fallback_policy', {}).get('usable_trajectory_job_count')}"
            ),
        )
        stage_status = _stage_status(schedule, execution_payload)
        return StageResult(
            status=stage_status,
            summary=(
                f"Trajectory analysis schedule is {schedule.get('schedule_status')} and "
                f"execution is {execution_payload.get('execution_status')} for iteration {iteration}."
            ),
            created_artifacts=[
                manifest_artifact.path,
                report_artifact.path,
                decision_artifact.path,
                decision_report_artifact.path,
                schedule_artifact.path,
                schedule_report_artifact.path,
                *execution_artifacts,
            ],
            messages=["Trajectory-analysis contract, Agent decision, schedule, and execution summary are ready for physical label merging."],
            next_actions=_next_actions(schedule, execution_payload),
            metadata={
                "iteration": iteration,
                "analysis_status": manifest.get("analysis_status"),
                "decision_status": decision.decision_status,
                "schedule_status": schedule.get("schedule_status"),
                "execution_status": execution_payload.get("execution_status"),
                "validation": validation,
                "schedule_validation": schedule_validation,
            },
        )

    def _decide(self, ctx: RunContext, iteration: int, manifest: dict, validation: dict, input_artifacts: list[str]) -> TrajectoryAnalysisDecisionDraft:
        """Ask the LLM Agent for a trajectory-analysis decision or fallback.

        Args:
            ctx: Active run context.
            iteration: Current workflow iteration.
            manifest: Deterministic trajectory-analysis contract manifest.
            validation: Manifest validation report.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            Validated TrajectoryAnalysisDecisionDraft.
        """

        deterministic_decision = _deterministic_ready_decision(manifest, validation)
        if deterministic_decision is not None:
            append_agent_log(
                ctx.agent_log_path,
                self.name,
                "deterministic_decision",
                "ready_to_run_true_analysis selected from validated trajectory contract; LLM cannot overrule true-analysis readiness.",
            )
            return deterministic_decision

        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=_trajectory_decision_instruction(),
                context={
                    "iteration": iteration,
                    "run_settings": ctx.load_run_settings(),
                    "input_artifacts": input_artifacts,
                    "trajectory_contract_manifest": _compact_manifest(manifest),
                    "contract_validation": validation,
                    "safety_boundaries": _safety_boundaries(),
                },
                output_schema=TrajectoryAnalysisDecisionDraft,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "config/run_settings.json",
                    f"artifacts/md/iter_{iteration:03d}/md_run_summary.json",
                    f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json",
                    f"artifacts/trajectory_analysis/iter_{iteration:03d}/trajectory_analysis_manifest.json",
                ],
            ),
            fallback=lambda reason: _fallback_decision(reason, manifest, validation),
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_decision",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )
        return coerce_trajectory_analysis_decision(response.data)


def _deterministic_ready_decision(manifest: dict, validation: dict) -> TrajectoryAnalysisDecisionDraft | None:
    """Build a deterministic true-analysis decision when the contract is ready.

    Args:
        manifest: Deterministic trajectory-analysis contract manifest.
        validation: Manifest validation report.

    Returns:
        Ready decision when usable trajectories and dependencies are present,
        otherwise None so the normal LLM/fallback decision path can handle
        blockers and proxy fallback.
    """

    fallback_policy = manifest.get("fallback_policy", {})
    dependency_report = manifest.get("dependency_report", {})
    capabilities = dependency_report.get("capabilities", {})
    if not validation.get("valid"):
        return None
    if fallback_policy.get("effective_source") != "true_trajectory_analysis":
        return None
    if int(fallback_policy.get("usable_trajectory_job_count") or 0) <= 0:
        return None
    if not bool(capabilities.get("true_trajectory_analysis_ready")):
        return None
    artifact_contract = manifest.get("artifact_contract", {}).get("required", {})
    iteration = int(manifest.get("iteration", 0))
    command_plan = [
        f"python .tool/md/trajectory_analysis.py --run-dir RUN_DIR --iteration {iteration} --mode extract-features",
        f"python .tool/md/trajectory_analysis.py --run-dir RUN_DIR --iteration {iteration} --mode project-dynamics",
        f"python .tool/md/trajectory_analysis.py --run-dir RUN_DIR --iteration {iteration} --mode derive-fes",
        f"python .tool/md/trajectory_analysis.py --run-dir RUN_DIR --iteration {iteration} --mode derive-msm",
    ]
    return TrajectoryAnalysisDecisionDraft(
        decision_status="ready_to_run_true_analysis",
        decision_md=(
            "# Trajectory Analysis Decision\n\n"
            "The deterministic trajectory contract has usable MD trajectories, "
            "trajectory-reader dependencies, and projection dependencies. Execute "
            "the controlled true trajectory-analysis chain with heartbeat and use "
            "the resulting state labels downstream.\n"
        ),
        recommended_actions=[
            "Execute feature extraction, dynamics projection, FES derivation, and MSM derivation through the controlled workflow runner.",
            "Merge true trajectory-derived state labels into physical labels before dataset building.",
            "Propagate trajectory-derived evidence into information-gain and next-generation guidance artifacts.",
        ],
        controlled_code_targets=[
            ".tool/md/trajectory_analysis.py",
            ".tool/workflow/stages/trajectory_analysis_stage.py",
        ],
        command_plan=command_plan,
        blockers=[],
        expected_outputs=list(artifact_contract.values()),
    )


def _register_execution_artifacts(ctx: RunContext, producer: str, execution_payload: dict) -> list[str]:
    """Register trajectory-analysis execution artifacts written by MD helpers.

    Args:
        ctx: Active run context.
        producer: Agent name used for artifact provenance.
        execution_payload: Execution summary returned by the trajectory helper.

    Returns:
        Registered run-relative artifact paths.
    """

    registered: list[str] = []
    paths = execution_payload.get("paths", {})
    type_by_key = {
        "execution_summary_json": "trajectory_analysis.execution",
        "execution_report": "trajectory_analysis.execution_report",
    }
    for key, artifact_type in type_by_key.items():
        relative_path = paths.get(key)
        if isinstance(relative_path, str) and relative_path:
            registered.append(register_artifact(ctx, artifact_type, relative_path, producer).path)
    for relative_path in paths.get("outputs", []):
        if isinstance(relative_path, str) and relative_path and (ctx.run_dir / relative_path).exists():
            registered.append(register_artifact(ctx, "trajectory_analysis.output", relative_path, producer).path)
    return sorted(set(registered))


def _state_labels_path_from_execution(execution_payload: dict) -> str | None:
    """Return the state-label artifact path from a trajectory execution payload.

    Args:
        execution_payload: Execution summary returned by the trajectory helper.

    Returns:
        Run-relative trajectory state-label path, when produced.
    """

    for relative_path in execution_payload.get("paths", {}).get("outputs", []):
        if isinstance(relative_path, str) and relative_path.endswith("trajectory_state_labels.jsonl"):
            return relative_path
    return None


def _stage_status(schedule: dict, execution_payload: dict) -> str:
    """Map schedule and execution state to the workflow stage status.

    Args:
        schedule: Trajectory-analysis schedule artifact payload.
        execution_payload: Execution summary payload.

    Returns:
        `succeeded` when true analysis ran or was intentionally not eligible;
        `needs_attention` when execution was expected but did not produce true
        trajectory-derived outputs.
    """

    schedule_status = schedule.get("schedule_status")
    execution_status = execution_payload.get("execution_status")
    if execution_status == "executed_true_analysis":
        return "succeeded"
    if schedule_status != "ready_to_execute_commands_when_enabled":
        return "needs_attention"
    return "needs_attention"


def _next_actions(schedule: dict, execution_payload: dict) -> list[str]:
    """Return next actions based on trajectory execution status.

    Args:
        schedule: Trajectory-analysis schedule artifact payload.
        execution_payload: Execution summary payload.

    Returns:
        Human-readable next actions for the next workflow Agent.
    """

    execution_status = execution_payload.get("execution_status")
    if execution_status == "executed_true_analysis":
        return [
            "Use trajectory-derived feature, projection, FES, MSM, and state-label artifacts in downstream physical label merging.",
            "Preserve true trajectory provenance in dataset and learning-update artifacts.",
        ]
    if execution_status == "not_executed":
        return [
            "Auto execution was not allowed; downstream stages must not claim true trajectory-derived labels.",
            "Enable trajectory-analysis auto execution only when the schedule is ready and dependencies are present.",
        ]
    return [
        "Inspect trajectory-analysis execution artifacts and blockers before downstream label merge.",
        "Use deterministic proxy fallback only where true trajectory labels are missing.",
    ]


def _trajectory_decision_instruction() -> str:
    """Return the TrajectoryAnalysisAgent decision prompt.

    Args:
        None.

    Returns:
        Prompt text emphasizing Agent-owned decisions within workflow boundaries.
    """

    return (
        "Given the deterministic trajectory-analysis contract, decide the next "
        "trajectory dynamics analysis action. Maximize Agent judgment: determine "
        "whether true trajectory-derived tICA/FES/MSM can run now, whether controlled "
        "repo code must be generated or updated first, which commands should be "
        "scheduled under heartbeat, and which blockers force deterministic proxy "
        "fallback. The `decision_status` field must be exactly one of: "
        "`ready_to_run_true_analysis`, `needs_controlled_code_generation`, "
        "`dependency_blocked`, `missing_or_failed_trajectories`, or "
        "`fallback_to_proxy_only`. Do not copy manifest-level statuses such as "
        "`fallback_to_deterministic_proxy_required` into `decision_status`; map that "
        "case to `fallback_to_proxy_only`. Do not claim true analysis when "
        "dependencies, trajectories, or sampling support are missing. Return "
        "structured JSON only."
    )


def _fallback_decision(reason: str | None, manifest: dict, validation: dict) -> TrajectoryAnalysisDecisionDraft:
    """Build a safe decision when the LLM is unavailable.

    Args:
        reason: Fallback reason from LLMRuntime.
        manifest: Deterministic trajectory-analysis contract manifest.
        validation: Manifest validation report.

    Returns:
        Conservative TrajectoryAnalysisDecisionDraft.
    """

    fallback_policy = manifest.get("fallback_policy", {})
    artifact_contract = manifest.get("artifact_contract", {}).get("required", {})
    blockers = [
        f"{item.get('blocker_class')}: {item.get('message')}"
        for item in manifest.get("blockers", [])[:12]
    ]
    if fallback_policy.get("effective_source") == "true_trajectory_analysis" and validation.get("valid"):
        status = "ready_to_run_true_analysis"
        decision_md = (
            "# Trajectory Analysis Decision\n\n"
            "Usable trajectory inputs are present at contract level, but the LLM planner "
            f"was unavailable (`{reason}`). Controlled frame-level feature extraction "
            "is available through the trajectory-analysis CLI. Do not mark FES/MSM "
            "labels true until Phase 4B.5-4B.7 artifacts exist.\n"
        )
        actions = [
            "Implement or verify controlled trajectory-analysis code under `.tool/md/trajectory_analysis.py`.",
            "Schedule feature extraction and projection commands through heartbeat wrappers.",
            "Write feature, projection, FES, MSM, state-label, and report artifacts before downstream label merge.",
        ]
        command_plan = [
            (
            "python .tool/md/trajectory_analysis.py "
            f"--run-dir RUN_DIR --iteration {manifest.get('iteration')} --mode extract-features"
            ),
            (
            "python .tool/md/trajectory_analysis.py "
            f"--run-dir RUN_DIR --iteration {manifest.get('iteration')} --mode project-dynamics"
            ),
            (
            "python .tool/md/trajectory_analysis.py "
            f"--run-dir RUN_DIR --iteration {manifest.get('iteration')} --mode derive-fes"
            ),
            (
            "python .tool/md/trajectory_analysis.py "
            f"--run-dir RUN_DIR --iteration {manifest.get('iteration')} --mode derive-msm"
            ),
        ]
    else:
        status = "fallback_to_proxy_only"
        decision_md = (
            "# Trajectory Analysis Decision\n\n"
            "True trajectory analysis is blocked or unavailable at contract level. "
            "Downstream stages may use deterministic proxy fallback, but must not label "
            "proxy artifacts as true trajectory-derived tICA/FES/MSM evidence.\n"
        )
        actions = [
            "Use deterministic proxy fallback only for this iteration.",
            "Preserve blockers in downstream physical labels and training data.",
            "Install dependencies or provide completed trajectory files before retrying true analysis.",
        ]
        command_plan = []
    if reason:
        blockers.append(f"llm_decision_fallback: {reason}")
    return TrajectoryAnalysisDecisionDraft(
        decision_status=status,
        decision_md=decision_md,
        recommended_actions=actions,
        controlled_code_targets=[
            ".tool/md/trajectory_analysis.py",
            ".tool/evaluation/trajectory_dynamics.py",
        ],
        command_plan=command_plan,
        blockers=blockers,
        expected_outputs=list(artifact_contract.values()),
    )


def _compact_manifest(manifest: dict) -> dict:
    """Reduce manifest size before sending it to the LLM Agent.

    Args:
        manifest: Full deterministic trajectory-analysis manifest.

    Returns:
        Compact manifest summary.
    """

    job_records = manifest.get("job_usability", [])
    return {
        "schema_version": manifest.get("schema_version"),
        "iteration": manifest.get("iteration"),
        "analysis_status": manifest.get("analysis_status"),
        "job_status_counts": manifest.get("job_status_counts"),
        "fallback_policy": manifest.get("fallback_policy"),
        "dependency_report": manifest.get("dependency_report"),
        "artifact_contract": manifest.get("artifact_contract"),
        "label_contract": manifest.get("label_contract"),
        "sample_jobs": job_records[:8],
        "blockers": manifest.get("blockers", [])[:20],
        "contract_report": render_trajectory_contract_report(manifest)[:6000],
    }


def _safety_boundaries() -> dict:
    """Return workflow safety boundaries for the decision Agent.

    Args:
        None.

    Returns:
        Serializable boundary declaration.
    """

    return {
        "workflow_role": "orchestrate_tools_prompts_artifacts_status",
        "agent_role": "decide_strategy_code_generation_scheduling_blockers",
        "allowed_controlled_code_targets": [
            ".tool/md/trajectory_analysis.py",
            ".tool/evaluation/trajectory_dynamics.py",
            ".tool/workflow/stages/trajectory_analysis_stage.py",
        ],
        "forbidden_write_locations": [
            "runs/*/ad_hoc_scripts/",
            "runs/{real_run_id}/production_artifact_mutation_during_tests",
        ],
        "long_task_requirement": "schedule through workflow heartbeat/status artifacts; do not run hidden long commands",
        "truthfulness_rule": "proxy fallback must never be labeled true trajectory-derived tICA/FES/MSM",
    }


def _render_decision_report(payload: dict) -> str:
    """Render the trajectory Agent decision as Markdown.

    Args:
        payload: Decision payload dictionary.

    Returns:
        Markdown report text.
    """

    decision = payload.get("decision", {})
    lines = [
        f"# Trajectory Analysis Agent Decision Iteration {payload.get('iteration')}",
        "",
        f"- Decision status: `{decision.get('decision_status')}`",
        f"- Manifest: `{payload.get('manifest_path')}`",
        f"- Contract valid: `{payload.get('contract_validation', {}).get('valid')}`",
        "",
        decision.get("decision_md", "").strip(),
        "",
        "## Recommended Actions",
        "",
    ]
    actions = decision.get("recommended_actions", [])
    lines.extend(f"- {item}" for item in actions) if actions else lines.append("- None.")
    lines.extend(["", "## Controlled Code Targets", ""])
    targets = decision.get("controlled_code_targets", [])
    lines.extend(f"- `{item}`" for item in targets) if targets else lines.append("- None.")
    lines.extend(["", "## Command Plan", ""])
    commands = decision.get("command_plan", [])
    lines.extend(f"- `{item}`" for item in commands) if commands else lines.append("- None.")
    lines.extend(["", "## Blockers", ""])
    blockers = decision.get("blockers", [])
    lines.extend(f"- {item}" for item in blockers) if blockers else lines.append("- None.")
    lines.append("")
    return "\n".join(lines)


# End of file: workflow stage that creates trajectory-analysis contracts and delegates planning decisions to TrajectoryAnalysisAgent.
