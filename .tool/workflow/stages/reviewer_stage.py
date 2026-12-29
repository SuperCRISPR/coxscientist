from __future__ import annotations

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.fallbacks import build_review_draft
from project_agents.prompt_loader import load_prompt
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.continuation import continuation_relative_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_tool.workflow.training_evidence import collect_current_training_evidence, render_training_evidence_report
from project_agents.evaluation.outputs import ReviewDraft, coerce_review_draft


class ReviewerStage(WorkflowStage):
    name = "ReviewerAgent"
    stage_name = "ReviewerStage"
    next_agent = "ReportWriterAgent"

    REQUIRED_PATHS = [
        "config/constraints.md",
        "config/submission_checklist.md",
        "config/forbidden_data_policy.md",
        "artifacts/planning/research_questions.md",
        "artifacts/planning/model_plan_v1.md",
        "artifacts/planning/agent_system_plan.md",
    ]

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        missing = [path for path in self.REQUIRED_PATHS if not (ctx.run_dir / path).exists()]
        log_exists = ctx.agent_log_path.exists()
        policy_text = (ctx.run_dir / "config/forbidden_data_policy.md").read_text(encoding="utf-8") if not missing else ""
        has_forbidden_policy = (
            "MD trajectories" in policy_text
            and "crystal structures" in policy_text
            and "NMR ensembles" in policy_text
        )
        training_evidence = collect_current_training_evidence(ctx)
        training_evidence_md = render_training_evidence_report(training_evidence)

        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=load_prompt("reviewer_agent.md"),
                context={
                    "required_paths": self.REQUIRED_PATHS,
                    "missing_paths": missing,
                    "agent_log_exists": log_exists,
                    "has_forbidden_policy": has_forbidden_policy,
                    "training_evidence": training_evidence,
                    "training_evidence_md": training_evidence_md,
                },
                output_schema=ReviewDraft,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "config/constraints.md",
                    "config/submission_checklist.md",
                    "config/forbidden_data_policy.md",
                    "artifacts/planning/research_questions.md",
                    "artifacts/planning/model_plan_v1.md",
                    "artifacts/planning/agent_system_plan.md",
                    "logs/agent.log",
                    training_evidence.get("adapter", {}).get("manifest_path", ""),
                    training_evidence.get("adapter", {}).get("summary_path", ""),
                    training_evidence.get("v_phi", {}).get("manifest_path", ""),
                    training_evidence.get("learning_update", {}).get("manifest_path", ""),
                ],
            ),
            fallback=lambda _: build_review_draft(missing, log_exists, has_forbidden_policy),
        )
        draft = coerce_review_draft(response.data)
        review_md = _append_training_evidence_guard(draft.review_md, training_evidence_md)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )
        record = write_artifact(
            ctx,
            "review",
            continuation_relative_path(ctx, "artifacts/reviews/review_v1.md"),
            review_md,
            self.name,
        )
        return StageResult(
            status=draft.verdict,
            summary=f"Reviewed MVP artifacts; missing={len(missing)} log_exists={log_exists} policy_ok={has_forbidden_policy}.",
            created_artifacts=[record.path],
            messages=["Review completed."],
            next_actions=["Run ReportWriterAgent."],
            metadata={"llm": _metadata(response), "training_evidence": training_evidence},
        )


def _metadata(response) -> dict:
    return {
        "llm_mode": response.mode,
        "model": response.model,
        "used_fallback": response.used_fallback,
        "fallback_reason": response.fallback_reason,
        "trace_path": response.trace_path,
    }


def _append_training_evidence_guard(review_md: str, training_evidence_md: str) -> str:
    """Append deterministic training evidence to a review artifact.

    Args:
        review_md: LLM or fallback review markdown.
        training_evidence_md: Deterministic training evidence markdown.

    Returns:
        Review markdown with a non-LLM evidence section.
    """

    return review_md.rstrip() + "\n\n" + training_evidence_md


# End of file: defines the Reviewer workflow stage with deterministic training evidence.
