from __future__ import annotations

from src.agents.base import AgentResult, BaseAgent
from src.agents.fallbacks import build_plan_draft
from src.agents.prompt_loader import load_prompt
from src.core.agent_log import append_agent_log
from src.core.artifact_io import write_artifact
from src.core.run_context import RunContext
from src.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from src.schemas.llm_outputs import PlanDraft, coerce_plan_draft


class PlannerAgent(BaseAgent):
    name = "PlannerAgent"
    next_agent = "ReviewerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
        task = ctx.load_task_payload()
        constraints = _read_optional(ctx, "config/constraints.md")
        policy = _read_optional(ctx, "config/forbidden_data_policy.md")
        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=load_prompt("planner_agent.md"),
                context={"task_metadata": task, "constraints_md": constraints, "forbidden_data_policy_md": policy},
                output_schema=PlanDraft,
                run_dir=str(ctx.run_dir),
                context_sources=["config/task.json", "config/constraints.md", "config/forbidden_data_policy.md"],
            ),
            fallback=lambda _: build_plan_draft(task),
        )
        draft = coerce_plan_draft(response.data)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )

        records = [
            write_artifact(ctx, "planning.research_questions", "artifacts/planning/research_questions.md", draft.research_questions_md, self.name),
            write_artifact(ctx, "planning.model_plan", "artifacts/planning/model_plan_v1.md", draft.model_plan_md, self.name),
            write_artifact(ctx, "planning.agent_system", "artifacts/planning/agent_system_plan.md", draft.agent_system_plan_md, self.name),
        ]
        paths = [record.path for record in records]
        return AgentResult(
            status="succeeded",
            summary=f"Generated planning artifacts for {len(task['problems'])} problems.",
            created_artifacts=paths,
            messages=["Agent system plan is ready for review."],
            next_actions=["Run ReviewerAgent."],
            metadata={"llm": _metadata(response)},
        )


def _read_optional(ctx: RunContext, relative_path: str) -> str:
    path = ctx.run_dir / relative_path
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _metadata(response) -> dict:
    return {
        "llm_mode": response.mode,
        "model": response.model,
        "used_fallback": response.used_fallback,
        "fallback_reason": response.fallback_reason,
        "trace_path": response.trace_path,
    }
