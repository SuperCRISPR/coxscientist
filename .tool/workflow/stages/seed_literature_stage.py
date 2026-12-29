from __future__ import annotations

import json

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.json_utils import to_jsonable
from project_tool.runtime.core.run_context import RunContext
from project_agents.schemas.literature import LiteratureClaim, SeedLiteratureBundle, SeedPaper


class SeedLiteratureStage(WorkflowStage):
    name = "SeedLiteratureAgent"
    stage_name = "SeedLiteratureStage"
    next_agent = "PlannerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        bundle = _seed_bundle()
        papers_artifact = write_artifact(
            ctx,
            "literature.papers",
            "artifacts/literature/papers.json",
            json.dumps([paper.to_dict() for paper in bundle.papers], ensure_ascii=False, indent=2),
            self.name,
        )
        claims_artifact = write_artifact(
            ctx,
            "literature.claims",
            "artifacts/literature/claims.json",
            json.dumps([claim.to_dict() for claim in bundle.claims], ensure_ascii=False, indent=2),
            self.name,
        )
        summary_paths = []
        for paper in bundle.papers:
            summary = _summary_for(paper.paper_id)
            artifact = write_artifact(
                ctx,
                "literature.summary",
                f"artifacts/literature/summaries/{paper.paper_id}.md",
                summary,
                self.name,
            )
            summary_paths.append(artifact.path)
        synthesis = _synthesis(bundle)
        synthesis_artifact = write_artifact(
            ctx,
            "literature.synthesis",
            "artifacts/literature/literature_synthesis_v1.md",
            synthesis,
            self.name,
        )
        return StageResult(
            status="succeeded",
            summary="Seeded 3 core literature artifacts for BioEmu, P2DFlow, and STARLING.",
            created_artifacts=[papers_artifact.path, claims_artifact.path, *summary_paths, synthesis_artifact.path],
            messages=["Seed literature is ready for grounded planning."],
            next_actions=["Run PlannerAgent and LiteraturePlannerAgent."],
            metadata={"seed_papers": [to_jsonable(paper) for paper in bundle.papers]},
        )


def _seed_bundle() -> SeedLiteratureBundle:
    papers = [
        SeedPaper(
            paper_id="bioemu_2025",
            title="Scalable emulation of protein equilibrium ensembles with generative deep learning",
            venue="Science",
            year=2025,
            url="https://www.microsoft.com/en-us/research/publication/scalable-emulation-of-protein-equilibrium-ensembles-with-generative-deep-learning/",
            relevance="Sequence-conditioned protein equilibrium ensemble generation; closest seed to folded protein ensemble prediction.",
        ),
        SeedPaper(
            paper_id="p2dflow_2025",
            title="P2DFlow: A Protein Ensemble Generative Model with SE(3) Flow Matching",
            venue="Journal of Chemical Theory and Computation",
            year=2025,
            url="https://pubmed.ncbi.nlm.nih.gov/40063780/",
            relevance="Directly motivates SE(3)-aware flow matching and ensemble diversity objectives.",
        ),
        SeedPaper(
            paper_id="starling_2026",
            title="Accurate predictions of disordered protein ensembles with STARLING",
            venue="Nature",
            year=2026,
            url="https://www.nature.com/articles/s41586-026-10141-2",
            relevance="Motivates ensemble-level metrics, diversity checks, and sequence-conditioned disorder-aware modeling.",
        ),
    ]
    claims = [
        LiteratureClaim("claim_bioemu_001", "bioemu_2025", "method", "Generative emulation can map protein sequence to equilibrium-like conformational ensembles.", "Long-term target for replacing the deterministic baseline."),
        LiteratureClaim("claim_bioemu_002", "bioemu_2025", "metric", "Generated ensembles must be assessed by diversity and physical plausibility, not a single static fold.", "Supports proxy evaluation beyond file validation."),
        LiteratureClaim("claim_p2dflow_001", "p2dflow_2025", "method", "SE(3)-aware flow matching is a natural formulation for protein ensemble generation.", "Candidate model family for future experiment agents."),
        LiteratureClaim("claim_p2dflow_002", "p2dflow_2025", "engineering", "Rigid-body equivariance and backbone geometry are central constraints for useful conformer generation.", "Motivates upgrading CA-only baseline to backbone N/CA/C/O."),
        LiteratureClaim("claim_starling_001", "starling_2026", "metric", "Disordered and flexible ensembles require distribution-level evaluation rather than one-structure accuracy.", "Motivates pairwise RMSD, diversity, and coverage proxies."),
        LiteratureClaim("claim_starling_002", "starling_2026", "limitation", "Methods tuned for IDRs may not directly transfer to folded domains without fold-preservation checks.", "Keeps STARLING as metric inspiration rather than the immediate generator."),
    ]
    return SeedLiteratureBundle("seed-literature-v1", papers, claims)


def _summary_for(paper_id: str) -> str:
    summaries = {
        "bioemu_2025": """# BioEmu 2025 Summary

## Method
Sequence-conditioned generative emulation of protein equilibrium ensembles.

## Inputs / Outputs
Input is protein sequence or sequence-derived representation; output is a conformational ensemble.

## Reusable Point
Use BioEmu as the long-term north star for replacing deterministic conformer generation with a learned sequence-conditioned ensemble emulator.

## Limitation
Not implemented locally yet; Phase 3A only uses it to ground planning.
""",
        "p2dflow_2025": """# P2DFlow 2025 Summary

## Method
Protein ensemble generation with SE(3) flow matching.

## Inputs / Outputs
Inputs are protein representations; outputs are 3D ensemble samples.

## Reusable Point
Use flow matching and equivariant geometry as the medium-term model direction.

## Limitation
Requires model implementation and training/inference infrastructure not present in Phase 3A.
""",
        "starling_2026": """# STARLING 2026 Summary

## Method
Prediction of disordered protein ensembles with sequence-conditioned modeling.

## Inputs / Outputs
Input is sequence; output is ensemble-level structural distribution for disordered/flexible regions.

## Reusable Point
Use STARLING to motivate diversity, distributional, and flexible-region proxy metrics.

## Limitation
More directly targets IDR/disordered proteins than folded-domain conformer generation.
""",
    }
    return summaries[paper_id]


def _synthesis(bundle: SeedLiteratureBundle) -> str:
    return """# Literature Synthesis v1

## Seed Papers

- BioEmu 2025: sequence-conditioned equilibrium ensemble emulation.
- P2DFlow 2025: SE(3)-aware flow matching for protein ensemble generation.
- STARLING 2026: ensemble distribution prediction and diversity evaluation for disordered proteins.

## Immediate Implication

The current CA-only dry-run baseline should be upgraded first to backbone N/CA/C/O generation with seed-controlled perturbations and stronger proxy metrics.

## Medium-Term Implication

Implement ExperimentAgent and InferenceAgent interfaces that can later host a flow-matching or diffusion-style generator inspired by BioEmu and P2DFlow.

## Evaluation Implication

EvaluatorAgent should grow from validity checks into distribution-level proxy evaluation: pairwise CA-RMSD, diversity score, clash proxy, fold preservation, and conformer redundancy.
"""

