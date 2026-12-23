from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from src.schemas.literature import LiteratureSearchResult


DEFAULT_QUERIES = [
    "protein conformational ensemble generative model",
    "protein dynamics diffusion model",
    "protein ensemble flow matching",
    "BioEmu protein equilibrium ensembles",
    "P2DFlow protein ensemble",
    "STARLING disordered protein ensembles",
]


@dataclass(frozen=True)
class SearchResponse:
    source: str
    query: str
    ok: bool
    raw_text: str
    error: str | None = None


class LiteratureSearchClient:
    def __init__(self, timeout_seconds: int = 20) -> None:
        self.timeout_seconds = timeout_seconds

    def search_all(self, query: str, limit: int = 5) -> list[SearchResponse]:
        return [
            self.search_semantic_scholar(query, limit),
            self.search_arxiv(query, limit),
            self.search_pubmed(query, limit),
        ]

    def search_semantic_scholar(self, query: str, limit: int = 5) -> SearchResponse:
        params = urllib.parse.urlencode(
            {
                "query": query,
                "limit": limit,
                "fields": "title,year,venue,url,abstract,authors,citationCount,externalIds",
            }
        )
        headers = {}
        api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        if api_key:
            headers["x-api-key"] = api_key
        return self._get(f"https://api.semanticscholar.org/graph/v1/paper/search?{params}", "semantic_scholar", query, headers)

    def search_arxiv(self, query: str, limit: int = 5) -> SearchResponse:
        params = urllib.parse.urlencode({"search_query": f"all:{query}", "start": 0, "max_results": limit})
        return self._get(f"https://export.arxiv.org/api/query?{params}", "arxiv", query)

    def search_pubmed(self, query: str, limit: int = 5) -> SearchResponse:
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": limit,
            "retmode": "json",
        }
        api_key = os.environ.get("NCBI_API_KEY")
        if api_key:
            params["api_key"] = api_key
        search_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{urllib.parse.urlencode(params)}"
        search = self._get(search_url, "pubmed", query)
        if not search.ok:
            return search
        try:
            payload = json.loads(search.raw_text)
            ids = payload.get("esearchresult", {}).get("idlist", [])
            if not ids:
                return search
            summary_params = {
                "db": "pubmed",
                "id": ",".join(ids),
                "retmode": "json",
            }
            if api_key:
                summary_params["api_key"] = api_key
            summary_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{urllib.parse.urlencode(summary_params)}"
            return self._get(summary_url, "pubmed", query)
        except Exception as exc:
            return SearchResponse("pubmed", query, False, search.raw_text, f"{type(exc).__name__}: {exc}")

    def _get(self, url: str, source: str, query: str, headers: dict[str, str] | None = None) -> SearchResponse:
        try:
            request = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8", errors="replace")
            return SearchResponse(source=source, query=query, ok=True, raw_text=raw)
        except Exception as exc:
            return SearchResponse(source=source, query=query, ok=False, raw_text="", error=f"{type(exc).__name__}: {exc}")


def parse_search_response(response: SearchResponse) -> list[LiteratureSearchResult]:
    if not response.ok:
        return []
    if response.source == "semantic_scholar":
        return _parse_semantic_scholar(response)
    if response.source == "arxiv":
        return _parse_arxiv(response)
    if response.source == "pubmed":
        return _parse_pubmed(response)
    return []


def rank_and_dedupe(results: list[LiteratureSearchResult], limit: int = 12) -> list[LiteratureSearchResult]:
    seen: set[str] = set()
    ranked: list[LiteratureSearchResult] = []
    for result in sorted(results, key=lambda item: item.score, reverse=True):
        key = _paper_key(result.title)
        if not key or key in seen:
            continue
        seen.add(key)
        ranked.append(result)
        if len(ranked) >= limit:
            break
    return ranked


def _parse_semantic_scholar(response: SearchResponse) -> list[LiteratureSearchResult]:
    payload = json.loads(response.raw_text)
    records = []
    for item in payload.get("data", []):
        title = item.get("title") or "Untitled"
        records.append(
            LiteratureSearchResult(
                paper_id=_make_paper_id(title, "ss"),
                title=title,
                source="semantic_scholar",
                year=item.get("year"),
                venue=item.get("venue"),
                url=item.get("url"),
                abstract=item.get("abstract"),
                authors=[author.get("name", "") for author in item.get("authors", []) if author.get("name")],
                citation_count=item.get("citationCount"),
                query=response.query,
                raw_id=item.get("paperId"),
                score=_score_paper(title, item.get("abstract"), item.get("year"), item.get("citationCount")),
            )
        )
    return records


def _parse_arxiv(response: SearchResponse) -> list[LiteratureSearchResult]:
    root = ET.fromstring(response.raw_text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    records = []
    for entry in root.findall("atom:entry", ns):
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns)) or "Untitled"
        summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
        published = entry.findtext("atom:published", default="", namespaces=ns)
        year = int(published[:4]) if published[:4].isdigit() else None
        authors = [
            _clean_text(author.findtext("atom:name", default="", namespaces=ns))
            for author in entry.findall("atom:author", ns)
        ]
        records.append(
            LiteratureSearchResult(
                paper_id=_make_paper_id(title, "arxiv"),
                title=title,
                source="arxiv",
                year=year,
                venue="arXiv",
                url=entry.findtext("atom:id", default="", namespaces=ns) or None,
                abstract=summary,
                authors=[author for author in authors if author],
                query=response.query,
                raw_id=entry.findtext("atom:id", default="", namespaces=ns),
                score=_score_paper(title, summary, year, None),
            )
        )
    return records


def _parse_pubmed(response: SearchResponse) -> list[LiteratureSearchResult]:
    payload = json.loads(response.raw_text)
    records = []
    result = payload.get("result", {})
    for uid in result.get("uids", []):
        item = result.get(uid, {})
        title = item.get("title") or "Untitled"
        pubdate = item.get("pubdate") or ""
        year = int(pubdate[:4]) if pubdate[:4].isdigit() else None
        records.append(
            LiteratureSearchResult(
                paper_id=_make_paper_id(title, "pmid"),
                title=title,
                source="pubmed",
                year=year,
                venue=item.get("source"),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
                authors=[author.get("name", "") for author in item.get("authors", []) if author.get("name")],
                query=response.query,
                raw_id=uid,
                score=_score_paper(title, item.get("source"), year, None),
            )
        )
    return records


def _score_paper(title: str, abstract: str | None, year: int | None, citation_count: int | None) -> float:
    text = f"{title} {abstract or ''}".lower()
    score = 0.0
    for keyword, weight in {
        "protein": 1.0,
        "conform": 2.0,
        "ensemble": 2.0,
        "dynamics": 1.5,
        "diffusion": 1.2,
        "flow": 1.2,
        "generative": 1.5,
        "bioemu": 3.0,
        "p2dflow": 3.0,
        "starling": 2.5,
    }.items():
        if keyword in text:
            score += weight
    if year:
        score += max(0, min(2.0, (year - 2020) * 0.4))
    if citation_count:
        score += min(2.0, citation_count / 100.0)
    return round(score, 3)


def _make_paper_id(title: str, prefix: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48]
    return f"{prefix}_{slug or 'paper'}"


def _paper_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _clean_text(text: str) -> str:
    return " ".join(text.split())
