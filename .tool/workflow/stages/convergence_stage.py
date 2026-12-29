from __future__ import annotations

from project_tool.evaluation.convergence import build_convergence_gate, build_convergence_report
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.workflow.base import StageResult, WorkflowStage


class ConvergenceAnalysisStage(WorkflowStage):
    """Build MSM/FES/convergence proxy artifacts from available evidence.

    Args:
        None. The stage reads the active run context.

    Returns:
        StageResult with convergence summary artifacts.
    """

    name = "ConvergenceAnalysisAgent"
    stage_name = "ConvergenceAnalysisStage"
    next_agent = "StrategyRevisionAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Create convergence proxy artifacts for the current iteration.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            StageResult summarizing convergence proxy state coverage.
        """

        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        payload = build_convergence_report(ctx.run_dir, iteration, settings)
        gate = build_convergence_gate(ctx.run_dir, iteration, settings, payload)
        summary_artifact = register_artifact(ctx, "convergence.summary", payload["summary_path"], self.name)
        matrix_artifact = register_artifact(ctx, "convergence.feature_matrix", payload["feature_matrix_path"], self.name)
        report_artifact = register_artifact(ctx, "convergence.report", payload["report_path"], self.name)
        gate_artifact = register_artifact(ctx, "convergence.gate", gate["gate_path"], self.name)
        gate_report_artifact = register_artifact(ctx, "convergence.gate_report", gate["gate_report_path"], self.name)
        ctx.update_run_settings(
            last_convergence_state_count=payload.get("coverage", {}).get("state_count"),
            last_convergence_gate_decision=gate.get("decision"),
            last_convergence_gate_should_stop=bool(gate.get("should_stop")),
            last_convergence_continue_reason=gate.get("continue_reason"),
            last_convergence_stop_reason=gate.get("stop_reason"),
            last_convergence_gate_path=gate.get("gate_path"),
        )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "convergence_gate",
            f"iteration={iteration} decision={gate.get('decision')} should_stop={gate.get('should_stop')} states={payload.get('coverage', {}).get('state_count')} rows={len(payload.get('rows', []))}",
        )
        return StageResult(
            status="succeeded" if payload.get("rows") else "needs_attention",
            summary=f"Convergence gate decision={gate.get('decision')} across {len(payload.get('rows', []))} iterations and {payload.get('coverage', {}).get('state_count')} states.",
            created_artifacts=[summary_artifact.path, matrix_artifact.path, report_artifact.path, gate_artifact.path, gate_report_artifact.path],
            messages=["MSM/FES/convergence proxy artifacts and convergence gate are ready."],
            next_actions=["Run StrategyRevisionAgent."],
            metadata={"iteration": iteration, "coverage": payload.get("coverage", {}), "convergence_gate": gate},
        )


# End of file: workflow stage for compact MSM/FES/convergence proxy artifacts.
