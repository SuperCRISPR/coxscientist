from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_agents.prompt_loader import load_prompt
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_agents.strategy.outputs import LiteraturePlanDraft, coerce_literature_plan_draft


class LiteraturePlannerStage(WorkflowStage):
    name = "LiteraturePlannerAgent"
    stage_name = "LiteraturePlannerStage"
    next_agent = "CodingTaskAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        synthesis = _read(ctx, "artifacts/literature/literature_synthesis_v1.md")
        claims = _read(ctx, "artifacts/literature/claims.json")
        current_plan = _read(ctx, "artifacts/planning/model_plan_v1.md")
        metrics = _read(ctx, "artifacts/evaluation/metrics.json")
        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=load_prompt("literature_planner_agent.md"),
                context={
                    "literature_synthesis_v1": synthesis,
                    "claims": _json_or_text(claims),
                    "current_model_plan": current_plan,
                    "current_metrics": _json_or_text(metrics),
                },
                output_schema=LiteraturePlanDraft,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "artifacts/literature/literature_synthesis_v1.md",
                    "artifacts/literature/claims.json",
                    "artifacts/planning/model_plan_v1.md",
                    "artifacts/evaluation/metrics.json",
                ],
            ),
            fallback=lambda _: _fallback_literature_plan(),
        )
        draft = coerce_literature_plan_draft(response.data)
        records = [
            write_artifact(ctx, "planning.model_plan", "artifacts/planning/model_plan_v2.md", draft.model_plan_v2_md, self.name),
            write_artifact(ctx, "planning.iteration", "artifacts/planning/iteration_plan_v1.md", draft.iteration_plan_v1_md, self.name),
            write_artifact(ctx, "coding.issue", "artifacts/coding/issues/CT-0003-literature-inspired-backbone.md", draft.coding_task_md, self.name),
        ]
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "llm_generation",
            f"mode={response.mode} model={response.model} fallback={response.used_fallback} reason={response.fallback_reason}",
        )
        return StageResult(
            status="succeeded",
            summary="Generated literature-grounded model_plan_v2, iteration plan, and coding task.",
            created_artifacts=[record.path for record in records],
            messages=["Literature-grounded iteration plan is ready."],
            next_actions=["Run CodingTaskAgent or implement CT-0003."],
            metadata={"llm": _metadata(response)},
        )


def _read(ctx: RunContext, relative_path: str) -> str:
    path = ctx.run_dir / relative_path
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _json_or_text(value: str):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _fallback_literature_plan() -> LiteraturePlanDraft:
    return LiteraturePlanDraft(
        model_plan_v2_md="""# Model Plan v2

## Literature Grounding

- BioEmu motivates sequence-conditioned ensemble emulation.
- P2DFlow motivates SE(3)-aware flow matching as a medium-term model direction.
- STARLING motivates distribution-level diversity and flexible-region metrics.

## Next Engineering Target

Upgrade the dry-run CA-only baseline to N/CA/C/O backbone generation with seed-controlled perturbation strength.
""",
        iteration_plan_v1_md="""# Iteration Plan v1

1. Add backbone N/CA/C/O generation.
2. Add `seed` and `perturbation_strength` configuration.
3. Extend proxy evaluation with pairwise RMSD, coordinate bounds, and simple clash proxy.
4. Keep all outputs auditable through artifacts and LLM traces.
""",
        coding_task_md="""# CT-0003: Literature-Inspired Backbone Baseline

## Goal

Use BioEmu, P2DFlow, and STARLING as planning evidence to upgrade the current dry-run baseline from CA-only to backbone N/CA/C/O generation.

## Acceptance Criteria

- BioEmu, P2DFlow, and STARLING are cited in the task rationale.
- The implementation supports seed and perturbation strength.
- EvaluatorAgent reports diversity and validity metrics.
""",
    )


def _metadata(response) -> dict:
    return {
        "llm_mode": response.mode,
        "model": response.model,
        "used_fallback": response.used_fallback,
        "fallback_reason": response.fallback_reason,
        "trace_path": response.trace_path,
    }
