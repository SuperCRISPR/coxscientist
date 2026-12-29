from __future__ import annotations

from project_tool.shared_memory import load_shared_knowledge, render_shared_knowledge_context
from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.fallbacks import build_plan_draft
from project_agents.prompt_loader import load_prompt
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.continuation import build_continuation_context, continuation_relative_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_agents.strategy.outputs import PlanDraft, coerce_plan_draft


class PlannerStage(WorkflowStage):
    name = "PlannerAgent"
    stage_name = "PlannerStage"
    next_agent = "ReviewerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        task = ctx.load_task_payload()
        settings = ctx.load_run_settings()
        constraints = _read_optional(ctx, "config/constraints.md")
        policy = _read_optional(ctx, "config/forbidden_data_policy.md")
        shared_knowledge = load_shared_knowledge(ctx.repo_root, limit=10)
        shared_knowledge_context = render_shared_knowledge_context(shared_knowledge)
        continuation_context = {}
        if settings.get("continuation_mode"):
            continuation_context = build_continuation_context(
                ctx,
                feedback_file=settings.get("continuation_feedback_file") or "temp_prompt.md",
                findings_file=settings.get("continuation_findings_file") or ".review/workflow_findings.json",
            )
        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=load_prompt("planner_agent.md"),
                context={
                    "task_metadata": task,
                    "run_settings": settings,
                    "constraints_md": constraints,
                    "forbidden_data_policy_md": policy,
                    "shared_cross_run_knowledge": shared_knowledge,
                    "shared_cross_run_knowledge_md": shared_knowledge_context,
                    "continuation_context": continuation_context,
                },
                output_schema=PlanDraft,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "config/task.json",
                    "config/run_settings.json",
                    "config/constraints.md",
                    "config/forbidden_data_policy.md",
                    "temp_prompt.md",
                    ".review/workflow_findings.json",
                    ".review/shared_knowledge.json",
                    ".review/shared_knowledge.md",
                ],
            ),
            fallback=lambda _: _fallback_plan(task, continuation_context),
        )
        draft = coerce_plan_draft(response.data)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )

        records = [
            write_artifact(
                ctx,
                "planning.research_questions",
                continuation_relative_path(ctx, "artifacts/planning/research_questions.md"),
                draft.research_questions_md,
                self.name,
            ),
            write_artifact(
                ctx,
                "planning.model_plan",
                continuation_relative_path(ctx, "artifacts/planning/model_plan_v1.md"),
                draft.model_plan_md,
                self.name,
            ),
            write_artifact(
                ctx,
                "planning.agent_system",
                continuation_relative_path(ctx, "artifacts/planning/agent_system_plan.md"),
                draft.agent_system_plan_md,
                self.name,
            ),
        ]
        paths = [record.path for record in records]
        return StageResult(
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


def _fallback_plan(task: dict, continuation_context: dict) -> PlanDraft:
    """Build a fallback plan, adding resume guidance when present.

    Args:
        task: Parsed competition task payload.
        continuation_context: Optional prior-run context.

    Returns:
        PlanDraft with continuation-specific sections appended.
    """

    draft = build_plan_draft(task)
    if not continuation_context:
        return draft
    human_feedback = continuation_context.get("human_feedback", {}).get("text", "").strip()
    open_findings = continuation_context.get("workflow_findings", {}).get("open_entries", [])
    latest_iteration = continuation_context.get("latest_iteration")
    latest_metrics = continuation_context.get("latest_iteration_metrics") or continuation_context.get("final_metrics") or {}
    findings_md = "\n".join(
        f"- `{item.get('finding_id')}` / {item.get('component')}: {item.get('manual_or_code_action')}"
        for item in open_findings
    ) or "- none"
    continuation_research = f"""

## Continuation Research Questions

1. Why did the submitted package score below the leaderboard best despite valid
   packaging and proxy diversity?
2. Which candidate-selection rule best improves official coverage/precision
   balance without hidden GT structures?
3. Can MSA-informed Boltz sampling improve fold preservation within the current
   compute and network budget?
4. Which prior MD, proxy, and training artifacts should be trusted for the next
   iteration, and which should be demoted?
"""
    continuation_model = f"""

## Continuation Plan

- Previous latest iteration: `{latest_iteration}`
- Latest proxy score: `{latest_metrics.get("proxy_score", "n/a")}`
- Human feedback excerpt: {human_feedback[:700] if human_feedback else "not provided"}

### Score-Aligned Candidate Policy

Generate and select candidates for official-score behavior, not just proxy
diversity. Use up to 10 conformers per problem when feasible, but reject
global CA-RMSD outliers, severe clashes, broken compactness, or obviously
unfolded structures that would hurt precision. Prefer a moderate ensemble:
near-fold variants, loop/terminus motion, domain hinge changes, and MD-stable
representatives.

### Open Workflow Findings

{findings_md}

### Backend Priority

Use Boltz with MSA server enabled when network/backend readiness permits. If MSA
is unavailable, record the blocker and run empty-MSA Boltz with stronger
fold-preserving post-selection. Do not claim real LoRA/fine-tuning unless a
provided Boltz training command completes.
"""
    continuation_system = f"""

## Continuation Interface

This is a resumed run. The system must not call bootstrap, delete prior run
artifacts, or restart iteration numbering. General Manager reads
`temp_prompt.md`, `.review/workflow_findings.json`, prior reports, status, and
metrics. Planner writes a revised plan. Strategy updates the active-learning
policy after each new iteration from MD, proxy, and training artifacts.
"""
    return PlanDraft(
        research_questions_md=draft.research_questions_md + continuation_research,
        model_plan_md=draft.model_plan_md + continuation_model,
        agent_system_plan_md=draft.agent_system_plan_md + continuation_system,
    )
