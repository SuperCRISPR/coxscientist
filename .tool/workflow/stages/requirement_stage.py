from __future__ import annotations

from pathlib import Path

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.fallbacks import build_requirement_draft
from project_agents.prompt_loader import load_prompt
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_agents.requirements.outputs import RequirementDraft, coerce_requirement_draft


class RequirementStage(WorkflowStage):
    name = "RequirementAgent"
    stage_name = "RequirementStage"
    next_agent = "PlannerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        task = ctx.load_task_payload()
        competition_path = Path(task["competition_md"])
        competition_text = competition_path.read_text(encoding="utf-8")
        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=load_prompt("requirement_agent.md"),
                context={
                    "competition_md_path": str(competition_path),
                    "competition_excerpt": competition_text[:8000],
                    "task_metadata": task,
                    "required_forbidden_terms": ["MD trajectories", "crystal structures", "NMR ensembles"],
                },
                output_schema=RequirementDraft,
                run_dir=str(ctx.run_dir),
                context_sources=["Competition_topic/competition.md", "config/task.json"],
            ),
            fallback=lambda _: build_requirement_draft(task, competition_path, competition_text),
        )
        draft = coerce_requirement_draft(response.data)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )

        records = [
            write_artifact(ctx, "constraints", "config/constraints.md", draft.constraints_md, self.name),
            write_artifact(ctx, "checklist", "config/submission_checklist.md", draft.submission_checklist_md, self.name),
            write_artifact(ctx, "policy", "config/forbidden_data_policy.md", draft.forbidden_data_policy_md, self.name),
        ]
        paths = [record.path for record in records]
        return StageResult(
            status="succeeded",
            summary=f"Generated competition constraints, checklist, and forbidden data policy for {len(task['problems'])} demo problems.",
            created_artifacts=paths,
            messages=["Competition constraints are ready for planning."],
            next_actions=["Run PlannerAgent."],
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
