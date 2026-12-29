from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StructureEngineeringDecision:
    """Structured structure-readiness decision.

    Inputs:
        ready_for_evaluation: Whether generated candidates are ready.
        candidate_manifest_paths: Candidate manifest artifact paths.
        decision_md: Markdown rationale.
    Outputs:
        Serializable structure-engineering decision.
    """

    ready_for_evaluation: bool
    candidate_manifest_paths: list[str] = field(default_factory=list)
    decision_md: str = ""


@dataclass(frozen=True)
class MDProtocolDecisionDraft:
    """Structured MD protocol decision.

    Inputs:
        protocol_summary_md: Markdown protocol rationale.
        protocol_parameters: Serializable protocol parameter overrides.
        blockers: Blocking issues that prevent execution.
    Outputs:
        Serializable MD protocol decision content.
    """

    protocol_summary_md: str
    protocol_parameters: dict[str, float | int | str | bool] = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GromacsExecutionDecision:
    """Structured GROMACS execution decision.

    Inputs:
        should_execute: Whether audited GROMACS execution should start.
        execution_plan_md: Markdown execution plan.
        blockers: Blocking issues that prevent execution.
    Outputs:
        Serializable execution decision content.
    """

    should_execute: bool
    execution_plan_md: str = ""
    blockers: list[str] = field(default_factory=list)


# End of file: output models for engineering department Agents.
