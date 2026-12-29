from __future__ import annotations

import json

from project_agents.general_manager.outputs import GeneralManagerPlan, coerce_general_manager_plan
from project_tool.shared_memory import load_shared_knowledge, render_shared_knowledge_context
from project_tool.review_book import (
    build_department_guidance,
    load_agent_lessons,
    render_department_guidance_md,
)
from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.continuation import build_continuation_context, continuation_relative_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from project_tool.workflow.base import StageResult, WorkflowStage


class GeneralManagerStage(WorkflowStage):
    """Create a top-level autonomous orchestration plan.

    Inputs:
        Run context with task metadata and run settings.
    Outputs:
        Durable orchestration plan, handoff graph, and General Manager handoff.
    """

    name = "GeneralManagerAgent"
    stage_name = "GeneralManagerStage"
    next_agent = "RequirementsManagerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Run the General Manager planning stage.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact paths.

        Returns:
            StageResult with orchestration artifacts.
        """

        task = ctx.load_task_payload()
        settings = ctx.load_run_settings()
        lessons = load_agent_lessons(ctx.repo_root)
        department_guidance = build_department_guidance(lessons)
        shared_knowledge = load_shared_knowledge(ctx.repo_root, limit=12)
        shared_knowledge_context = render_shared_knowledge_context(shared_knowledge)
        continuation_context = {}
        if settings.get("continuation_mode"):
            continuation_context = build_continuation_context(
                ctx,
                feedback_file=settings.get("continuation_feedback_file") or "temp_prompt.md",
                findings_file=settings.get("continuation_findings_file") or ".review/workflow_findings.json",
            )
        context = {
            "task_metadata": task,
            "run_settings": settings,
            "input_artifacts": input_artifacts,
            "agent_review_lessons": lessons,
            "department_guidance_from_review_book": department_guidance,
            "shared_cross_run_knowledge": shared_knowledge,
            "shared_cross_run_knowledge_md": shared_knowledge_context,
            "continuation_context": continuation_context,
            "required_loop": [
                "requirements",
                "research",
                "strategy",
                "engineering",
                "evaluation",
                "strategy_revision",
                "reporting",
            ],
        }
        runtime = self.llm_runtime or LLMRuntime(LLMSettings(mode="off"))
        response = runtime.generate_structured(
            LLMRequest(
                agent_name=self.name,
                instruction=(
                    "Write a concise autonomous research orchestration plan. "
                    "Return the department handoff graph and blockers only when "
                    "durable execution cannot proceed. Read the Agent lessons "
                    "review book and shared cross-run knowledge, then route only "
                    "relevant lessons and artifact-backed reusable records as targeted "
                    "department guidance. If continuation_context is present, "
                    "treat this as a resumed run: use prior artifacts, human "
                    "score feedback, and open workflow findings to decide the "
                    "next work cycle instead of restarting from scratch."
                ),
                context=context,
                output_schema=GeneralManagerPlan,
                run_dir=str(ctx.run_dir),
                context_sources=[
                    "config/task.json",
                    "config/run_settings.json",
                    ".review/agent_lessons.json",
                    ".review/shared_knowledge.json",
                    ".review/shared_knowledge.md",
                    "temp_prompt.md",
                    ".review/workflow_findings.json",
                ],
            ),
            fallback=lambda reason: _fallback_general_manager_plan(task, settings, reason, continuation_context),
        )
        plan = coerce_general_manager_plan(response.data)
        created = [
            write_artifact(
                ctx,
                "orchestration.plan",
                continuation_relative_path(ctx, "artifacts/orchestration/manager_orchestration_plan.md"),
                plan.orchestration_plan_md,
                self.name,
            ),
            write_artifact(
                ctx,
                "orchestration.handoff_graph",
                continuation_relative_path(ctx, "artifacts/orchestration/manager_handoff_graph.json"),
                json.dumps(plan.handoff_graph, ensure_ascii=False, indent=2),
                self.name,
            ),
            write_artifact(
                ctx,
                "orchestration.handoff",
                continuation_relative_path(ctx, "departments/general_manager/outbox/general_manager_handoff.md"),
                _render_handoff(plan),
                self.name,
            ),
        ]
        for department, guidance in department_guidance.items():
            created.append(
                write_artifact(
                    ctx,
                    "orchestration.department_guidance",
                    continuation_relative_path(ctx, f"departments/general_manager/outbox/review_guidance_to_{department}.md"),
                    render_department_guidance_md(department, guidance),
                    self.name,
                )
            )
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "general_manager_orchestration",
            (
                f"mode={response.mode} fallback={response.used_fallback} "
                f"next_stage={plan.next_stage} blockers={len(plan.blockers)} "
                f"review_lessons={len(lessons.get('entries', []))} "
                f"guided_departments={sorted(department_guidance)}"
            ),
        )
        status = _status_from_blockers(plan.blockers, bool(continuation_context))
        return StageResult(
            status=status,
            summary=f"General Manager orchestration plan ready; blockers={len(plan.blockers)} status={status}.",
            created_artifacts=[record.path for record in created],
            messages=["General Manager handoff graph is ready for department execution."],
            next_actions=[plan.next_stage],
            metadata={
                "llm": {
                    "mode": response.mode,
                    "used_fallback": response.used_fallback,
                    "fallback_reason": response.fallback_reason,
                    "trace_path": response.trace_path,
                },
                "blockers": plan.blockers,
                "next_stage": plan.next_stage,
                "review_lessons_count": len(lessons.get("entries", [])),
                "guided_departments": sorted(department_guidance),
                "continuation_mode": bool(continuation_context),
            },
        )


def _status_from_blockers(blockers: list[str], continuation_mode: bool) -> str:
    """Classify General Manager blockers without halting resumable continuations.

    Args:
        blockers: Blocker or warning strings returned by the manager plan.
        continuation_mode: Whether this run is a continuation of existing artifacts.

    Returns:
        `succeeded`, `needs_attention`, or `blocked` for pipeline control.
    """

    if not blockers:
        return "succeeded"
    if continuation_mode:
        return "needs_attention"
    return "blocked"


def _fallback_general_manager_plan(
    task: dict,
    settings: dict,
    reason: str | None,
    continuation_context: dict | None = None,
) -> GeneralManagerPlan:
    """Build a deterministic orchestration plan when LLM routing is unavailable.

    Args:
        task: Parsed task payload.
        settings: Current run settings.
        reason: Fallback reason from the LLM runtime.
        continuation_context: Optional compact summary for resumed runs.

    Returns:
        GeneralManagerPlan with a fixed autonomous loop.
    """

    iterations = int(settings.get("iterations", 1))
    backend = settings.get("generator_backend", "baseline")
    continuation_context = continuation_context or {}
    score_feedback = continuation_context.get("human_feedback", {}).get("text", "").strip()
    open_findings = continuation_context.get("workflow_findings", {}).get("open_entries", [])
    latest_metrics = continuation_context.get("latest_iteration_metrics") or continuation_context.get("final_metrics") or {}
    continuation_section = ""
    if continuation_context:
        finding_lines = "\n".join(
            f"- `{item.get('finding_id')}` / {item.get('component')}: {item.get('observed_issue')}"
            for item in open_findings
        ) or "- none"
        continuation_section = f"""
## Continuation Evidence

- Previous latest iteration: {continuation_context.get("latest_iteration")}
- Previous final/proxy score artifact: {latest_metrics.get("proxy_score", "n/a")}
- Submitted score feedback: {score_feedback[:800] if score_feedback else "not provided"}

## Open Workflow Findings

{finding_lines}

## Continuation Decision

Resume from existing artifacts. Do not rerun bootstrap or discard prior
literature, code, MD, training, structure, or report outputs. General Manager
must route a revised plan to Strategy and Engineering that prioritizes:

1. Official-score alignment: balance coverage and precision instead of raw
   diversity maximization.
2. Up to 10 conformers per problem when compute allows.
3. MSA-informed Boltz inference when network/backend readiness permits.
4. Fold-preserving moderate diversity with global CA-RMSD outlier penalties.
5. New iteration artifacts starting at
   `iter_{int(settings.get("continuation_start_iteration", 1)):03d}`.
"""
    plan_md = f"""# General Manager Orchestration Plan

## Mission

Run an autonomous protein conformational ensemble research loop for {len(task.get("problems", []))} competition problems.
{continuation_section}

## Department Loop

1. Requirements Manager extracts constraints and forbidden-data policy.
2. Research Manager gathers public literature and inspects approved reference repositories.
3. Strategy Manager chooses the initial conformational exploration policy.
4. Engineering Manager generates structures, prepares dataset artifacts, and controls Boltz adaptation boundaries.
5. Evaluation Manager computes proxy metrics and interprets MD-derived physical labels.
6. Strategy Manager revises the next iteration from dataset, adaptation, MD, and evaluation artifacts.
7. Reporting Manager writes final reports and audit outputs.

## Execution Settings

- Generator backend: `{backend}`
- Requested iterations: {iterations}
- Boltz adaptation enabled: `{bool(settings.get("enable_boltz_finetune", False))}`
- Reference clone skipped: `{bool(settings.get("skip_reference_clone", False))}`

## Review Book Routing

General Manager must read `.review/agent_lessons.json` and write targeted
department guidance before downstream work begins. Downstream departments should
receive only the lessons routed to them.

## Fallback Note

This plan was generated deterministically because `{reason}`. Deterministic stages remain responsible for cloning, training, structure generation, MD execution, and reporting.
"""
    graph = {
        "root": "GeneralManagerAgent",
        "handoffs": [
            {"from": "GeneralManagerAgent", "to": "RequirementsManagerAgent", "department": "requirements"},
            {"from": "RequirementsManagerAgent", "to": "ResearchManagerAgent", "department": "research"},
            {"from": "ResearchManagerAgent", "to": "StrategyManagerAgent", "department": "strategy"},
            {"from": "StrategyManagerAgent", "to": "EngineeringManagerAgent", "department": "engineering"},
            {"from": "EngineeringManagerAgent", "to": "EvaluationManagerAgent", "department": "evaluation"},
            {"from": "EvaluationManagerAgent", "to": "StrategyManagerAgent", "department": "strategy"},
            {"from": "EvaluationManagerAgent", "to": "ReportingManagerAgent", "department": "reporting"},
        ],
        "execution_model": "sdk_manager_handoffs_plus_deterministic_stage_tools",
    }
    return GeneralManagerPlan(
        orchestration_plan_md=plan_md,
        handoff_graph=graph,
        blockers=[],
        next_stage="RequirementAgent",
    )


def _render_handoff(plan: GeneralManagerPlan) -> str:
    """Render a durable handoff for downstream department managers."""

    return f"""# General Manager Handoff

Next stage: `{plan.next_stage}`

## Blockers

{json.dumps(plan.blockers, ensure_ascii=False, indent=2)}

## Plan

{plan.orchestration_plan_md}
"""


# End of file: General Manager workflow stage for autonomous orchestration.
