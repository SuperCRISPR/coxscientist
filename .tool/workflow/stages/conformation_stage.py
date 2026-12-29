from __future__ import annotations

from project_tool.evaluation.conformation import build_conformation_evidence
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.workflow.base import StageResult, WorkflowStage


class ConformationEvidenceStage(WorkflowStage):
    """Build conformation-state and FEL-proxy evidence after MD labeling.

    Args:
        None. The stage reads the active run context.

    Returns:
        StageResult with conformation evidence artifacts.
    """

    name = "ConformationEvidenceAgent"
    stage_name = "ConformationEvidenceStage"
    next_agent = "VPhiPotentialAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Create conformation evidence for the current iteration.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            StageResult summarizing conformation-state coverage.
        """

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        payload = build_conformation_evidence(ctx.run_dir, iteration, settings)
        evidence_artifact = register_artifact(ctx, "conformation.evidence", payload["evidence_path"], self.name)
        report_artifact = register_artifact(ctx, "conformation.report", payload["report_path"], self.name)
        ctx.update_run_settings(
            last_conformation_state_count=sum(int(item.get("state_count", 0)) for item in payload.get("problem_summaries", [])),
            last_conformation_sampling_sufficient=payload.get("sampling_sufficiency", {}).get("sufficient_for_selection"),
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "conformation_evidence",
            (
                f"iteration={iteration} candidates={payload.get('candidate_count')} "
                f"states={len(payload.get('states', []))} "
                f"coverage={payload.get('sampling_sufficiency', {}).get('coverage_fraction')}"
            ),
        )
        status = "succeeded"
        if payload.get("candidate_count", 0) == 0 or payload.get("sampling_sufficiency", {}).get("coverage_incomplete"):
            status = "needs_attention"
        return StageResult(
            status=status,
            summary=f"Built conformation evidence for {payload.get('candidate_count', 0)} candidates and {len(payload.get('states', []))} states.",
            created_artifacts=[evidence_artifact.path, report_artifact.path],
            messages=["Conformation evidence is ready for V_phi, convergence, and submission selection."],
            next_actions=["Run VPhiPotentialAgent and ConvergenceAnalysisAgent."],
            metadata={"iteration": iteration, "sampling_sufficiency": payload.get("sampling_sufficiency", {})},
        )


# End of file: workflow stage for conformation-state and FEL-proxy evidence.
