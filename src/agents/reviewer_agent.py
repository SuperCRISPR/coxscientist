from __future__ import annotations

from src.agents.base import AgentResult, BaseAgent
from src.agents.fallbacks import build_review_draft
from src.agents.prompt_loader import load_prompt
from src.core.agent_log import append_agent_log
from src.core.artifact_io import write_artifact
from src.core.run_context import RunContext
from src.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from src.schemas.llm_outputs import ReviewDraft, coerce_review_draft


class ReviewerAgent(BaseAgent):
    name = "ReviewerAgent"
    next_agent = "ReportWriterAgent"

    REQUIRED_PATHS = [
        "config/constraints.md",
        "config/submission_checklist.md",
        "config/forbidden_data_policy.md",
        "artifacts/planning/research_questions.md",
        "artifacts/planning/model_plan_v1.md",
        "artifacts/planning/agent_system_plan.md",
    ]

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
        missing = [path for path in self.REQUIRED_PATHS if not (ctx.run_dir / path).exists()]
        log_exists = ctx.agent_log_path.exists()
        policy_text = (ctx.run_dir / "config/forbidden_data_policy.md").read_text(encoding="utf-8") if not missing else ""
        has_forbidden_policy = (
            "MD trajectories" in policy_text
            and "crystal structures" in policy_text
            and "NMR ensembles" in policy_text
        )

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
                ],
            ),
            fallback=lambda _: build_review_draft(missing, log_exists, has_forbidden_policy),
        )
        draft = coerce_review_draft(response.data)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )
        record = write_artifact(ctx, "review", "artifacts/reviews/review_v1.md", draft.review_md, self.name)
        return AgentResult(
            status=draft.verdict,
            summary=f"Reviewed MVP artifacts; missing={len(missing)} log_exists={log_exists} policy_ok={has_forbidden_policy}.",
            created_artifacts=[record.path],
            messages=["Review completed."],
            next_actions=["Run ReportWriterAgent."],
            metadata={"llm": _metadata(response)},
        )


def _metadata(response) -> dict:
    return {
        "llm_mode": response.mode,
        "model": response.model,
        "used_fallback": response.used_fallback,
        "fallback_reason": response.fallback_reason,
        "trace_path": response.trace_path,
    }
