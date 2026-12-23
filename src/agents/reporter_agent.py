from __future__ import annotations

from src.agents.base import AgentResult, BaseAgent
from src.agents.fallbacks import build_report_draft
from src.agents.prompt_loader import load_prompt
from src.core.agent_log import append_agent_log
from src.core.artifact_io import write_artifact
from src.core.run_context import RunContext
from src.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from src.schemas.llm_outputs import ReportDraft, coerce_report_draft


class ReportWriterAgent(BaseAgent):
    name = "ReportWriterAgent"
    next_agent = "DirectorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
        constraints = (ctx.run_dir / "config/constraints.md").read_text(encoding="utf-8")
        plan = (ctx.run_dir / "artifacts/planning/agent_system_plan.md").read_text(encoding="utf-8")
        review = (ctx.run_dir / "artifacts/reviews/review_v1.md").read_text(encoding="utf-8")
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
                },
                output_schema=ReportDraft,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "config/constraints.md",
                    "artifacts/planning/agent_system_plan.md",
                    "artifacts/reviews/review_v1.md",
                ],
            ),
            fallback=lambda _: build_report_draft(ctx.run_id, constraints, plan, review),
        )
        draft = coerce_report_draft(response.data)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )

        records = [
            write_artifact(ctx, "report.system", "artifacts/reports/system_report.md", draft.system_report_md, self.name),
            write_artifact(ctx, "report.final_draft", "artifacts/reports/final_report_draft.md", draft.final_report_draft_md, self.name),
        ]
        paths = [record.path for record in records]
        return AgentResult(
            status="succeeded",
            summary="Generated system report and final report draft.",
            created_artifacts=paths,
            messages=["Reports are ready."],
            next_actions=["Phase 1 is complete; proceed to Phase 2 when ready."],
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
