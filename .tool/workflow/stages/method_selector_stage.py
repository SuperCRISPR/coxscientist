from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.db import insert_decision
from project_tool.runtime.core.run_context import RunContext
from project_agents.schemas.literature import PaperCard
from project_agents.schemas.methods import MethodCandidate


class MethodSelectorStage(WorkflowStage):
    name = "MethodSelectorAgent"
    stage_name = "MethodSelectorStage"
    next_agent = "PlannerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        cards_path = ctx.run_dir / "artifacts/literature/paper_cards.json"
        if not cards_path.exists():
            raise FileNotFoundError(f"missing paper cards: {cards_path}")
        cards = [PaperCard(**item) for item in json.loads(cards_path.read_text(encoding="utf-8"))]
        candidates = [_score_card(card) for card in cards]
        candidates.sort(key=lambda item: item.total_score, reverse=True)
        chosen = candidates[0] if candidates else _fallback_candidate()

        matrix_artifact = write_artifact(
            ctx,
            "method.selection_matrix",
            "artifacts/methods/method_selection_matrix.md",
            _render_matrix(candidates),
            self.name,
        )
        chosen_artifact = write_artifact(
            ctx,
            "method.chosen",
            "artifacts/methods/chosen_method.md",
            _render_chosen(chosen),
            self.name,
        )
        risks_artifact = write_artifact(
            ctx,
            "method.risk_register",
            "artifacts/methods/risk_register.md",
            _render_risks(candidates),
            self.name,
        )
        json_artifact = write_artifact(
            ctx,
            "method.selection_json",
            "artifacts/methods/method_selection_matrix.json",
            json.dumps([candidate.to_dict() for candidate in candidates], ensure_ascii=False, indent=2),
            self.name,
        )
        decision_id = insert_decision(
            ctx.db_path,
            ctx.run_id,
            "Method selection for real_research_v1",
            chosen_artifact.path,
            [matrix_artifact.path, risks_artifact.path],
        )
        return StageResult(
            status="succeeded",
            summary=f"Selected {chosen.method_family} as the current method direction.",
            created_artifacts=[matrix_artifact.path, chosen_artifact.path, risks_artifact.path, json_artifact.path],
            messages=["Method selection is ready for planning and generation."],
            next_actions=["Run PlannerAgent and coding/generation stages."],
            metadata={"decision_id": decision_id, "chosen_method_family": chosen.method_family, "chosen_paper_id": chosen.paper_id},
        )


def _score_card(card: PaperCard) -> MethodCandidate:
    family = card.method_family.lower()
    relevance = _clip(round(card.relevance_score))
    sequence_only = 4 if "sequence" in " ".join(card.inputs).lower() else 2
    reproducibility = 2 if card.code_availability.startswith("unknown") else 4
    gpu = 2 if "high" in card.gpu_cost else 4
    compliance = 3 if card.data_risk.startswith("medium") else 5
    gain = 5 if "flow" in family or "emulator" in family else 3
    cost = 2 if "flow" in family or "diffusion" in family else 4
    total = relevance + sequence_only + reproducibility + gpu + compliance + gain + cost
    return MethodCandidate(
        paper_id=card.paper_id,
        title=card.title,
        method_family=card.method_family,
        competition_relevance=relevance,
        sequence_only_compatibility=sequence_only,
        reproducibility=reproducibility,
        single_gpu_feasibility=gpu,
        data_compliance=compliance,
        expected_gain=gain,
        implementation_cost=cost,
        total_score=total,
        rationale="Prioritize sequence-only ensemble relevance while penalizing high data-risk and high-cost training.",
    )


def _fallback_candidate() -> MethodCandidate:
    return MethodCandidate(
        paper_id="fallback_sequence_conditioned_baseline",
        title="Fallback sequence-conditioned baseline",
        method_family="sequence-conditioned ensemble emulator",
        competition_relevance=3,
        sequence_only_compatibility=5,
        reproducibility=5,
        single_gpu_feasibility=5,
        data_compliance=5,
        expected_gain=2,
        implementation_cost=5,
        total_score=30,
        rationale="No paper cards were available; use a compliant baseline direction.",
    )


def _render_matrix(candidates: list[MethodCandidate]) -> str:
    lines = [
        "# Method Selection Matrix",
        "",
        "| Paper | Family | Relevance | Seq-only | Repro | GPU | Compliance | Gain | Cost | Total |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in candidates:
        lines.append(
            f"| {item.paper_id} | {item.method_family} | {item.competition_relevance} | "
            f"{item.sequence_only_compatibility} | {item.reproducibility} | {item.single_gpu_feasibility} | "
            f"{item.data_compliance} | {item.expected_gain} | {item.implementation_cost} | {item.total_score} |"
        )
    return "\n".join(lines) + "\n"


def _render_chosen(candidate: MethodCandidate) -> str:
    return f"""# Chosen Method Direction

- Paper ID: `{candidate.paper_id}`
- Title: {candidate.title}
- Method family: {candidate.method_family}
- Total score: {candidate.total_score}

## Decision

Use `{candidate.method_family}` as the research direction, while the immediate implementation uses a compliant sequence-only generator backend and proxy evaluation.

## Rationale

{candidate.rationale}
"""


def _render_risks(candidates: list[MethodCandidate]) -> str:
    lines = [
        "# Risk Register",
        "",
        "- Forbidden data risk: do not use competition raw MD trajectories, crystal structures, or NMR ensembles.",
        "- API risk: search providers can fail or rate-limit; raw errors are preserved in search artifacts.",
        "- GPU risk: ESMFold-style inference may be unavailable; baseline backend remains the fallback.",
        "- Scientific risk: proxy metrics are not official competition scores.",
        "",
        "## Candidate Notes",
        "",
    ]
    for item in candidates:
        lines.append(f"- `{item.paper_id}`: compliance={item.data_compliance}, GPU={item.single_gpu_feasibility}, cost={item.implementation_cost}")
    return "\n".join(lines) + "\n"


def _clip(value: int) -> int:
    return max(1, min(5, value))
