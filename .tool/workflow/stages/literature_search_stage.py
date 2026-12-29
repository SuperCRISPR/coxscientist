from __future__ import annotations

import json
import re

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.workflow.stages.seed_literature_stage import _seed_bundle
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.literature.search import DEFAULT_QUERIES, LiteratureSearchClient, parse_search_response, rank_and_dedupe
from project_agents.schemas.literature import LiteratureSearchResult


class LiteratureSearchStage(WorkflowStage):
    name = "LiteratureSearchAgent"
    stage_name = "LiteratureSearchStage"
    next_agent = "PaperReaderAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        settings = ctx.load_run_settings()
        queries = settings.get("literature_queries") or DEFAULT_QUERIES
        client = LiteratureSearchClient(timeout_seconds=int(settings.get("literature_timeout_seconds", 20)))
        all_results: list[LiteratureSearchResult] = []
        raw_paths: list[str] = []
        errors: list[dict] = []

        plan_artifact = write_artifact(
            ctx,
            "literature.search_plan",
            "artifacts/literature/search_plan.json",
            json.dumps({"queries": queries, "sources": ["arxiv", "pubmed"], "excluded_sources": ["semantic_scholar"]}, ensure_ascii=False, indent=2),
            self.name,
        )

        for query in queries:
            for response in client.search_all(query, limit=int(settings.get("literature_limit_per_source", 5))):
                raw_artifact = write_artifact(
                    ctx,
                    "literature.search_raw",
                    f"artifacts/literature/search_results/{_safe_name(response.source)}-{_safe_name(query)}.json",
                    json.dumps(
                        {
                            "source": response.source,
                            "query": response.query,
                            "ok": response.ok,
                            "error": response.error,
                            "raw_text": response.raw_text,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    self.name,
                )
                raw_paths.append(raw_artifact.path)
                if response.ok:
                    try:
                        all_results.extend(parse_search_response(response))
                    except Exception as exc:
                        errors.append({"source": response.source, "query": query, "error": f"parse {type(exc).__name__}: {exc}"})
                else:
                    errors.append({"source": response.source, "query": query, "error": response.error})

        fallback_used = False
        if not all_results:
            fallback_used = True
            all_results = _seed_search_results()

        ranked = rank_and_dedupe(all_results, limit=int(settings.get("literature_rank_limit", 12)))
        ranked_artifact = write_artifact(
            ctx,
            "literature.ranked_papers",
            "artifacts/literature/ranked_papers.json",
            json.dumps([item.to_dict() for item in ranked], ensure_ascii=False, indent=2),
            self.name,
        )
        error_artifact = write_artifact(
            ctx,
            "literature.search_errors",
            "artifacts/literature/search_errors.json",
            json.dumps({"fallback_used": fallback_used, "errors": errors}, ensure_ascii=False, indent=2),
            self.name,
        )
        local_kb_artifact = write_artifact(
            ctx,
            "literature.local_knowledge_base",
            "artifacts/literature/local_knowledge_base.md",
            _format_local_knowledge_base(ranked, fallback_used),
            self.name,
        )
        return StageResult(
            status="succeeded",
            summary=f"Collected {len(ranked)} ranked literature candidates; fallback_used={fallback_used}.",
            created_artifacts=[plan_artifact.path, *raw_paths, ranked_artifact.path, error_artifact.path, local_kb_artifact.path],
            messages=["Ranked literature candidates are ready for paper reading."],
            next_actions=["Run PaperReaderAgent."],
            metadata={"fallback_used": fallback_used, "ranked_count": len(ranked), "error_count": len(errors)},
        )


def _seed_search_results() -> list[LiteratureSearchResult]:
    results = []
    for paper in _seed_bundle().papers:
        results.append(
            LiteratureSearchResult(
                paper_id=paper.paper_id,
                title=paper.title,
                source="seed_fallback",
                year=paper.year,
                venue=paper.venue,
                url=paper.url,
                abstract=paper.relevance,
                query="seed_fallback",
                score=10.0,
            )
        )
    return results


def _safe_name(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return slug[:80] or "item"


def _format_local_knowledge_base(ranked: list[LiteratureSearchResult], fallback_used: bool) -> str:
    """Format ranked literature as a local text knowledge base.

    Inputs:
        ranked: Ranked public literature candidates.
        fallback_used: Whether seeded local fallback evidence was used.
    Outputs:
        Markdown knowledge-base text stored as a durable run artifact.
    """

    lines = [
        "# Local Literature Knowledge Base",
        "",
        f"Fallback used: {fallback_used}",
        "Sources: arXiv and PubMed/NCBI online search, with local seeded fallback when needed.",
        "Excluded source: Semantic Scholar.",
        "",
    ]
    for idx, item in enumerate(ranked, start=1):
        lines.extend(
            [
                f"## {idx}. {item.title}",
                "",
                f"- Source: {item.source}",
                f"- Year: {item.year or 'unknown'}",
                f"- Venue: {item.venue or 'unknown'}",
                f"- URL: {item.url or 'not available'}",
                f"- Query: {item.query}",
                f"- Relevance score: {item.score}",
                "",
                item.abstract or "No abstract available.",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


# End of file: searches public literature sources and builds a local KB artifact.
