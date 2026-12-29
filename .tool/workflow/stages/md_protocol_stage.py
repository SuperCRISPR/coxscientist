from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact, write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.md.protocol import build_protocol_bundle


class MDProtocolStage(WorkflowStage):
    name = "MDProtocolAgent"
    stage_name = "MDProtocolStage"
    next_agent = "GromacsJobAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Create concrete GROMACS input protocols for selected MD jobs.

        Inputs:
            ctx: Run context containing `md_query_batch.json`.
            input_artifacts: Optional upstream artifact hints.

        Outputs:
            StageResult with protocol bundle and generated MDP files registered.
        """
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        batch_path = ctx.run_dir / f"artifacts/active_learning/iter_{iteration:03d}/md_query_batch.json"
        if not batch_path.exists():
            raise FileNotFoundError(f"missing MD query batch: {batch_path}")
        query_batch = json.loads(batch_path.read_text(encoding="utf-8"))
        bundle = build_protocol_bundle(ctx.run_dir, iteration, query_batch, settings)
        bundle_artifact = register_artifact(
            ctx,
            "md.protocol_bundle",
            f"artifacts/md/iter_{iteration:03d}/md_protocol_bundle.json",
            self.name,
        )
        report_artifact = write_artifact(
            ctx,
            "md.protocol_report",
            f"artifacts/md/iter_{iteration:03d}/md_protocol_report.md",
            _render_report(iteration, bundle),
            self.name,
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "md_protocol",
            f"iteration={iteration} job_count={bundle.get('job_count')} candidates={bundle.get('candidate_count')} rejected={bundle.get('rejected_job_count', 0)} protocol_bundle={bundle_artifact.path}",
        )
        return StageResult(
            status="succeeded" if bundle.get("job_count", 0) > 0 else "needs_attention",
            summary=f"Created GROMACS protocol bundle for {bundle.get('job_count', 0)} replicate jobs across {bundle.get('candidate_count', 0)} candidates; rejected={bundle.get('rejected_job_count', 0)}.",
            created_artifacts=[bundle_artifact.path, report_artifact.path],
            messages=["GROMACS protocol inputs are ready."],
            next_actions=["Run GromacsJobAgent to execute real MD."],
            metadata={"iteration": iteration, "job_count": bundle.get("job_count", 0), "candidate_count": bundle.get("candidate_count", 0), "rejected_job_count": bundle.get("rejected_job_count", 0)},
        )


def _render_report(iteration: int, bundle: dict) -> str:
    lines = [
        f"# MD Protocol Report Iteration {iteration}",
        "",
        f"- Job count: {bundle.get('job_count', 0)}",
        f"- Candidate count: {bundle.get('candidate_count', 0)}",
        f"- Short-screen jobs: {bundle.get('short_screen_job_count', 0)}",
        f"- Long-follow-up jobs: {bundle.get('long_followup_job_count', 0)}",
        "",
    ]
    for job in bundle.get("jobs", []):
        protocol = job["protocol"]
        preflight = job.get("md_preflight", {})
        preflight_metrics = preflight.get("metrics", {})
        lines.extend(
            [
                f"## {job.get('md_job_id', job['candidate_id'])}",
                "",
                f"- Structure: `{job['structure_path']}`",
                f"- Candidate: `{job['candidate_id']}`",
                f"- Replicate: {job.get('replicate_id')} seed={job.get('replicate_seed')}",
                f"- MD stage: `{job.get('md_stage_id', 'single_production')}` role=`{job.get('md_stage_role', 'production')}` policy=`{job.get('stage_run_policy', 'always')}`",
                f"- Upstream MD job: `{job.get('upstream_md_job_id') or 'n/a'}`",
                f"- Job directory: `{job['job_dir']}`",
                f"- Force field: `{protocol['force_field']}`",
                f"- Water model: `{protocol['water_model']}`",
                f"- Box: `{protocol['box_type']}` with {protocol['box_distance_nm']} nm padding",
                f"- Ion concentration: {protocol['ion_concentration_molar']} M",
                f"- Energy minimization steps: {protocol['em_steps']}",
                f"- NVT: {protocol['nvt_ps']} ps",
                f"- NPT: {protocol['npt_ps']} ps",
                f"- Run NPT: `{protocol.get('run_npt', True)}`",
                f"- Production ensemble: `{protocol.get('production_ensemble', 'NPT')}`",
                f"- Production: {protocol['production_ps']} ps",
                f"- Preflight estimated box volume: {preflight_metrics.get('estimated_box_volume_nm3', 'n/a')} nm^3",
                f"- Preflight estimated solvent atoms: {preflight_metrics.get('estimated_solvent_atoms', 'n/a')}",
                "",
            ]
        )
    if bundle.get("rejected_jobs"):
        lines.extend(["## Rejected Queries", ""])
        for item in bundle.get("rejected_jobs", []):
            lines.extend(
                [
                    f"- `{item.get('candidate_id')}` rejected at `{item.get('stage')}`",
                    f"  Reason: {item.get('reason')}",
                ]
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# End of file: Engineering Agent for writing GROMACS protocol bundles.
