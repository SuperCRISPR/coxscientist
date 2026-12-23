from __future__ import annotations

import json
import re

from src.agents.base import AgentResult, BaseAgent
from src.agents.seed_literature_agent import _seed_bundle
from src.core.artifact_io import write_artifact
from src.core.run_context import RunContext
from src.literature.search import DEFAULT_QUERIES, LiteratureSearchClient, parse_search_response, rank_and_dedupe
from src.schemas.literature import LiteratureSearchResult


class LiteratureSearchAgent(BaseAgent):
    name = "LiteratureSearchAgent"
    next_agent = "PaperReaderAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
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
            json.dumps({"queries": queries, "sources": ["semantic_scholar", "arxiv", "pubmed"]}, ensure_ascii=False, indent=2),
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
        return AgentResult(
            status="succeeded",
            summary=f"Collected {len(ranked)} ranked literature candidates; fallback_used={fallback_used}.",
            created_artifacts=[plan_artifact.path, *raw_paths, ranked_artifact.path, error_artifact.path],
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
