from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_agents.schemas.literature import LiteratureSearchResult, PaperCard


class PaperReaderStage(WorkflowStage):
    name = "PaperReaderAgent"
    stage_name = "PaperReaderStage"
    next_agent = "MethodSelectorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        ranked_path = ctx.run_dir / "artifacts/literature/ranked_papers.json"
        if not ranked_path.exists():
            raise FileNotFoundError(f"missing ranked literature: {ranked_path}")
        ranked = [LiteratureSearchResult(**item) for item in json.loads(ranked_path.read_text(encoding="utf-8"))]
        cards = [_make_card(item) for item in ranked]
        created = []
        for card in cards:
            md = write_artifact(
                ctx,
                "literature.paper_card",
                f"artifacts/literature/paper_cards/{card.paper_id}.md",
                card.to_markdown(),
                self.name,
            )
            created.append(md.path)
        cards_artifact = write_artifact(
            ctx,
            "literature.paper_cards",
            "artifacts/literature/paper_cards.json",
            json.dumps([card.to_dict() for card in cards], ensure_ascii=False, indent=2),
            self.name,
        )
        created.append(cards_artifact.path)
        return StageResult(
            status="succeeded",
            summary=f"Created {len(cards)} paper cards from ranked literature.",
            created_artifacts=created,
            messages=["Paper cards are ready for method selection."],
            next_actions=["Run MethodSelectorAgent."],
            metadata={"paper_card_count": len(cards)},
        )


def _make_card(result: LiteratureSearchResult) -> PaperCard:
    text = f"{result.title} {result.abstract or ''}".lower()
    family = _method_family(text)
    return PaperCard(
        paper_id=result.paper_id,
        title=result.title,
        source=result.source,
        year=result.year,
        venue=result.venue,
        url=result.url,
        method_family=family,
        inputs=["protein sequence", "public pretraining data or published benchmark context"],
        outputs=["protein conformational ensemble", "3D coordinates or ensemble-level statistics"],
        reusable_points=_reusable_points(family),
        data_risk=_data_risk(text),
        code_availability="unknown until repository inspection; treat as manual verification required",
        gpu_cost=_gpu_cost(family),
        relevance_score=result.score,
    )


def _method_family(text: str) -> str:
    if "flow" in text or "p2dflow" in text:
        return "SE(3) flow matching"
    if "diffusion" in text:
        return "diffusion"
    if "bioemu" in text or "equilibrium" in text:
        return "sequence-conditioned ensemble emulator"
    if "starling" in text or "disordered" in text:
        return "disorder-aware ensemble model"
    return "protein ensemble generation"


def _reusable_points(family: str) -> list[str]:
    if "flow" in family:
        return ["Use equivariant geometry as the medium-term learned generator direction.", "Track diversity and physical validity jointly."]
    if "diffusion" in family:
        return ["Use iterative denoising/sampling as a conformer diversification strategy.", "Keep sampling seed and noise schedule auditable."]
    if "emulator" in family:
        return ["Use sequence-conditioned generation as the target capability.", "Evaluate ensembles rather than single folds."]
    if "disorder" in family:
        return ["Borrow distribution-level metrics for flexible or disordered regions.", "Avoid assuming IDR methods transfer directly to folded domains."]
    return ["Use as background support for ensemble quality metrics.", "Extract sequence-only assumptions and data risks."]


def _data_risk(text: str) -> str:
    if "trajectory" in text or "md" in text or "nmr" in text or "crystal" in text:
        return "medium: may use structural or trajectory data; must exclude competition raw MD, crystal structures, and NMR ensembles"
    return "low: no direct indication of forbidden competition data, still require source verification"


def _gpu_cost(family: str) -> str:
    if "flow" in family or "diffusion" in family:
        return "high for training, medium for inference experiments"
    if "emulator" in family:
        return "medium to high depending on pretrained weights"
    return "low to medium for metric transfer or planning"
