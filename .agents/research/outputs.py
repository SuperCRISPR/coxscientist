from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LiteratureEvidenceSummary:
    """Compact public-evidence summary for strategy handoff.

    Inputs:
        ranked_sources: Ranked public evidence identifiers or artifact paths.
        synthesis_md: Markdown synthesis of relevant evidence.
        limitations_md: Markdown limitations and evidence gaps.
    Outputs:
        Serializable literature evidence summary.
    """

    ranked_sources: list[str] = field(default_factory=list)
    synthesis_md: str = ""
    limitations_md: str = ""


@dataclass(frozen=True)
class ResearchSynthesisDraft:
    """Structured output produced by ResearchAgent or ResearchManagerAgent.

    Inputs:
        evidence_summary_md: Markdown summary of public evidence.
        recommended_methods: Candidate method names recommended for strategy.
        open_questions: Remaining research questions.
    Outputs:
        Serializable research synthesis for downstream planning.
    """

    evidence_summary_md: str
    recommended_methods: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)


# End of file: output models for research department Agents.
