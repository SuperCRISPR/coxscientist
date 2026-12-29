from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.active_learning.selection import build_md_query_batch


class ActiveLearningStrategyStage(WorkflowStage):
    name = "ActiveLearningStrategyAgent"
    stage_name = "ActiveLearningStage"
    next_agent = "MDProtocolAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Select candidate structures and decide real MD protocol parameters.

        Inputs:
            ctx: Current run context with generated structures and proxy metrics.
            input_artifacts: Optional upstream artifact hints.

        Outputs:
            StageResult with active-learning plan and MD query batch artifacts.
        """
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        query_batch = build_md_query_batch(ctx.run_dir, iteration, settings)
        plan_md = _render_plan(iteration, query_batch, settings)
        plan_artifact = write_artifact(
            ctx,
            "active_learning.plan",
            f"artifacts/active_learning/iter_{iteration:03d}/active_learning_plan.md",
            plan_md,
            self.name,
        )
        batch_artifact = write_artifact(
            ctx,
            "active_learning.md_query_batch",
            f"artifacts/active_learning/iter_{iteration:03d}/md_query_batch.json",
            json.dumps(query_batch, ensure_ascii=False, indent=2),
            self.name,
        )
        coverage_artifact = write_artifact(
            ctx,
            "md.coverage_report",
            f"artifacts/md/iter_{iteration:03d}/md_coverage_report.json",
            json.dumps(query_batch.get("coverage_report", {}), ensure_ascii=False, indent=2),
            self.name,
        )
        cluster_artifact = write_artifact(
            ctx,
            "md.cluster_report",
            f"artifacts/md/iter_{iteration:03d}/cluster_report.json",
            json.dumps(query_batch.get("cluster_report", {}), ensure_ascii=False, indent=2),
            self.name,
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "md_query_selection",
            f"iteration={iteration} selected={len(query_batch.get('queries', []))} rejected={query_batch.get('rejected_candidate_count', 0)} policy={query_batch.get('selection_policy')}",
        )
        coverage = query_batch.get("coverage_report", {})
        if not query_batch.get("queries"):
            status = "needs_attention"
            summary = f"No valid candidates were available for MD selection; rejected={query_batch.get('rejected_candidate_count', 0)}."
        elif coverage.get("coverage_incomplete"):
            status = "needs_attention"
            summary = (
                f"Selected {len(query_batch['queries'])} candidates for MD, but coverage is incomplete: "
                f"uncovered={coverage.get('uncovered_candidate_count', 0)}."
            )
        else:
            status = "succeeded"
            summary = (
                f"Selected {len(query_batch['queries'])} candidates for real MD simulation "
                f"with {coverage.get('selected_replicate_job_count', 0)} replicate jobs; "
                f"rejected={query_batch.get('rejected_candidate_count', 0)}."
            )
        return StageResult(
            status=status,
            summary=summary,
            created_artifacts=[plan_artifact.path, batch_artifact.path, coverage_artifact.path, cluster_artifact.path],
            messages=["Active-learning MD query batch is ready."],
            next_actions=["Run MDProtocolAgent to create GROMACS inputs."],
            metadata={
                "iteration": iteration,
                "selected_count": len(query_batch.get("queries", [])),
                "rejected_candidate_count": query_batch.get("rejected_candidate_count", 0),
                "coverage": coverage,
            },
        )


def _render_plan(iteration: int, query_batch: dict, settings: dict) -> str:
    lines = [
        f"# Active Learning Plan Iteration {iteration}",
        "",
        "The Agent selected structures for real GROMACS simulation using valid-candidate coverage first, then uncertainty/diversity ordering only when a hard MD cap is configured.",
        "",
        "## MD Budget",
        "",
        f"- Coverage policy: `{query_batch['budget'].get('coverage_policy')}`",
        f"- Max jobs hard cap: {query_batch['budget']['max_jobs']}",
        f"- Replicates per candidate: {query_batch['budget'].get('replicates_per_candidate')}",
        f"- Estimated selected replicate jobs: {query_batch['budget'].get('estimated_selected_md_jobs')}",
        f"- Estimated selected MD stage jobs: {query_batch['budget'].get('estimated_selected_md_stage_jobs')}",
        f"- Coverage fraction: {query_batch.get('coverage_report', {}).get('coverage_fraction')}",
        f"- Replicate coverage fraction: {query_batch.get('coverage_report', {}).get('replicate_coverage_fraction')}",
        f"- Coverage incomplete: `{query_batch.get('coverage_report', {}).get('coverage_incomplete')}`",
        f"- Coverage-first allocation: `{query_batch['budget'].get('coverage_first_replicate_allocation')}`",
        f"- Hard-cap coverage loss: `{query_batch.get('coverage_report', {}).get('hard_cap_coverage_loss', {}).get('hard_cap_applied')}`",
        f"- Hard-cap candidate shortfall: {query_batch.get('coverage_report', {}).get('hard_cap_coverage_loss', {}).get('candidate_shortfall_count', 0)}",
        f"- Hard-cap replicate shortfall: {query_batch.get('coverage_report', {}).get('hard_cap_coverage_loss', {}).get('replicate_shortfall_count', 0)}",
        f"- Production length per job: {query_batch['budget']['production_ps']} ps",
        f"- Temperature: {query_batch['budget']['temperature_k']} K",
        f"- Pressure: {query_batch['budget']['pressure_bar']} bar",
        f"- Force field: `{settings.get('md_force_field', 'amber99sb-ildn')}`",
        f"- Water model: `{settings.get('md_water_model', 'tip3p')}`",
        f"- Box type: `{settings.get('md_box_type', 'dodecahedron')}`",
        f"- Box distance: {settings.get('md_box_distance_nm', 1.0)} nm",
        f"- Ion concentration: {settings.get('md_ion_concentration_molar', 0.15)} M",
        f"- Rejected by validation/preflight: {query_batch.get('rejected_candidate_count', 0)}",
        "",
        "## Selected Queries",
        "",
    ]
    for query in query_batch.get("queries", []):
        protocol = query["protocol"]
        stage_plan = query.get("md_stage_plan", {})
        preflight_metrics = query.get("md_preflight", {}).get("metrics", {})
        lines.extend(
            [
                f"### {query['candidate_id']}",
                "",
                f"- Structure: `{query['structure_path']}`",
                f"- Selection score: {query['selection_score']}",
                f"- Selection priority rank: {query.get('selection_priority_rank', 'n/a')}",
                f"- Selection cluster: `{query.get('selection_cluster_id', 'n/a')}`",
                f"- Historical MD status: `{query.get('selection_priority_basis', {}).get('historical_md_status', 'n/a')}`",
                f"- Reason: {query['reason']}",
                f"- Protocol: `{protocol['protocol_id']}`",
                f"- EM steps: {protocol['em_steps']}",
                f"- NVT length: {protocol['nvt_ps']} ps",
                f"- NPT length: {protocol['npt_ps']} ps",
                f"- Production length: {protocol['production_ps']} ps",
                f"- Stage plan: `{stage_plan.get('schema_version', 'n/a')}` enabled={stage_plan.get('enabled')} stages={stage_plan.get('stage_count', 1)} long_followup={stage_plan.get('requires_long_followup')}",
                f"- Short screen: {stage_plan.get('short_screen_ps', protocol['production_ps'])} ps",
                f"- Long follow-up: {stage_plan.get('long_followup_ps', 'n/a')} ps; reasons={stage_plan.get('long_followup_reasons', [])}",
                f"- Replicate count: {query.get('replicate_count', 1)}",
                f"- Estimated box volume: {preflight_metrics.get('estimated_box_volume_nm3', 'n/a')} nm^3",
                f"- Estimated solvent atoms: {preflight_metrics.get('estimated_solvent_atoms', 'n/a')}",
                "",
            ]
        )
    if not query_batch.get("queries"):
        lines.append("No valid candidate was selected. Check structure validation and MD preflight outputs before running MD.")
    if query_batch.get("rejected_candidates"):
        lines.extend(["", "## Rejected Candidates", ""])
        for item in query_batch.get("rejected_candidates", []):
            lines.extend(
                [
                    f"- `{item.get('candidate_id')}` rejected at `{item.get('stage')}`",
                    f"  Reason: {item.get('reason')}",
                ]
            )
    if query_batch.get("coverage_report", {}).get("uncovered_candidates"):
        lines.extend(["", "## Uncovered Valid Candidates", ""])
        for item in query_batch.get("coverage_report", {}).get("uncovered_candidates", []):
            lines.append(f"- `{item.get('candidate_id')}`: {item.get('reason')}")
    if query_batch.get("coverage_report", {}).get("under_replicated_candidates"):
        lines.extend(["", "## Under-Replicated Candidates", ""])
        for item in query_batch.get("coverage_report", {}).get("under_replicated_candidates", []):
            lines.append(
                f"- `{item.get('candidate_id')}`: {item.get('selected_replicates')}/"
                f"{item.get('requested_replicates')} replicates; {item.get('reason')}"
            )
    return "\n".join(lines) + "\n"


# End of file: Strategy Agent for active-learning MD query selection.
