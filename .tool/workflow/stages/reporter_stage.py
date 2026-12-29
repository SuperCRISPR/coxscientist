from __future__ import annotations

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.fallbacks import build_report_draft
from project_agents.prompt_loader import load_prompt
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.continuation import continuation_relative_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_tool.workflow.training_evidence import collect_current_training_evidence, render_training_evidence_report
from project_agents.reporting.outputs import ReportDraft, coerce_report_draft


class ReportWriterStage(WorkflowStage):
    name = "ReportWriterAgent"
    stage_name = "ReportWriterStage"
    next_agent = "DirectorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        constraints = (ctx.run_dir / "config/constraints.md").read_text(encoding="utf-8")
        plan_path, plan = _read_continuation_aware_text(ctx, "artifacts/planning/agent_system_plan.md")
        review_path, review = _read_continuation_aware_text(ctx, "artifacts/reviews/review_v1.md")
        training_evidence = collect_current_training_evidence(ctx)
        training_evidence_md = render_training_evidence_report(training_evidence)
        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=load_prompt("reporter_agent.md"),
                context={
                    "run_id": ctx.run_id,
                    "constraints_md": constraints,
                    "agent_system_plan_md": plan,
                    "review_md": review,
                    "training_evidence": training_evidence,
                    "training_evidence_md": training_evidence_md,
                },
                output_schema=ReportDraft,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "config/constraints.md",
                    plan_path,
                    review_path,
                    training_evidence.get("adapter", {}).get("manifest_path", ""),
                    training_evidence.get("adapter", {}).get("summary_path", ""),
                    training_evidence.get("v_phi", {}).get("manifest_path", ""),
                    training_evidence.get("learning_update", {}).get("manifest_path", ""),
                ],
            ),
            fallback=lambda _: build_report_draft(ctx.run_id, constraints, plan, review),
        )
        draft = coerce_report_draft(response.data)
        system_report_md = _append_training_evidence_guard(draft.system_report_md, training_evidence_md)
        final_report_md = _append_training_evidence_guard(draft.final_report_draft_md, training_evidence_md)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )

        records = [
            write_artifact(
                ctx,
                "report.system",
                continuation_relative_path(ctx, "artifacts/reports/system_report.md"),
                system_report_md,
                self.name,
            ),
            write_artifact(
                ctx,
                "report.final_draft",
                continuation_relative_path(ctx, "artifacts/reports/final_report_draft.md"),
                final_report_md,
                self.name,
            ),
        ]
        paths = [record.path for record in records]
        return StageResult(
            status="succeeded",
            summary="Generated system report and final report draft.",
            created_artifacts=paths,
            messages=["Reports are ready."],
            next_actions=["Phase 1 is complete; proceed to Phase 2 when ready."],
            metadata={"llm": _metadata(response), "training_evidence": training_evidence},
        )


def _read_continuation_aware_text(ctx: RunContext, relative_path: str) -> tuple[str, str]:
    """Read a text artifact from continuation scope with root fallback.

    Args:
        ctx: Active run context.
        relative_path: Root run-relative artifact path.

    Returns:
        Tuple of the selected run-relative path and its text content.

    Raises:
        FileNotFoundError: If neither the continuation-scoped nor root path exists.
    """

    candidates = []
    scoped_path = continuation_relative_path(ctx, relative_path)
    candidates.append(scoped_path)
    if scoped_path != relative_path:
        candidates.append(relative_path)
    for candidate in candidates:
        path = ctx.run_dir / candidate
        if path.exists():
            return candidate, path.read_text(encoding="utf-8")
    raise FileNotFoundError(
        f"missing required report input; checked {', '.join(candidates)} under {ctx.run_dir}"
    )


def _metadata(response) -> dict:
    """Return compact LLM metadata for report artifacts.

    Args:
        response: LLM runtime response object.

    Returns:
        Serializable metadata dictionary.
    """

    return {
        "llm_mode": response.mode,
        "model": response.model,
        "used_fallback": response.used_fallback,
        "fallback_reason": response.fallback_reason,
        "trace_path": response.trace_path,
    }


def _append_training_evidence_guard(report_md: str, training_evidence_md: str) -> str:
    """Append deterministic training evidence to a report artifact.

    Args:
        report_md: LLM or fallback report markdown.
        training_evidence_md: Deterministic training evidence markdown.

    Returns:
        Report markdown with a non-LLM evidence section.
    """

    return report_md.rstrip() + "\n\n" + training_evidence_md


# End of file: defines the ReportWriter workflow stage, continuation-aware inputs, and deterministic training evidence.
