from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class SeedPaper:
    paper_id: str
    title: str
    venue: str
    year: int
    url: str
    relevance: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LiteratureClaim:
    claim_id: str
    paper_id: str
    claim_type: str
    claim_text: str
    relevance_to_pipeline: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SeedLiteratureBundle:
    schema_version: str
    papers: list[SeedPaper] = field(default_factory=list)
    claims: list[LiteratureClaim] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "papers": [paper.to_dict() for paper in self.papers],
            "claims": [claim.to_dict() for claim in self.claims],
        }


@dataclass(frozen=True)
class LiteratureSearchResult:
    paper_id: str
    title: str
    source: str
    year: int | None = None
    venue: str | None = None
    url: str | None = None
    abstract: str | None = None
    authors: list[str] = field(default_factory=list)
    citation_count: int | None = None
    query: str | None = None
    raw_id: str | None = None
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PaperCard:
    paper_id: str
    title: str
    source: str
    year: int | None
    venue: str | None
    url: str | None
    method_family: str
    inputs: list[str]
    outputs: list[str]
    reusable_points: list[str]
    data_risk: str
    code_availability: str
    gpu_cost: str
    relevance_score: float

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title}",
            "",
            f"- Paper ID: `{self.paper_id}`",
            f"- Source: `{self.source}`",
            f"- Year: {self.year or 'unknown'}",
            f"- Venue: {self.venue or 'unknown'}",
            f"- URL: {self.url or 'unknown'}",
            f"- Method family: {self.method_family}",
            f"- Data risk: {self.data_risk}",
            f"- Code availability: {self.code_availability}",
            f"- GPU cost: {self.gpu_cost}",
            f"- Relevance score: {self.relevance_score:.2f}",
            "",
            "## Inputs",
            "",
            *[f"- {item}" for item in self.inputs],
            "",
            "## Outputs",
            "",
            *[f"- {item}" for item in self.outputs],
            "",
            "## Reusable Points",
            "",
            *[f"- {item}" for item in self.reusable_points],
            "",
        ]
        return "\n".join(lines)
