from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


VALID_REVIEW_VERDICTS = {"succeeded", "needs_attention", "failed"}
VALID_TRAJECTORY_DECISION_STATUSES = {
    "ready_to_run_true_analysis",
    "needs_controlled_code_generation",
    "dependency_blocked",
    "missing_or_failed_trajectories",
    "fallback_to_proxy_only",
}

TRAJECTORY_DECISION_STATUS_ALIASES = {
    "fallback_to_deterministic_proxy_required": "fallback_to_proxy_only",
    "ready_for_true_trajectory_analysis": "ready_to_run_true_analysis",
    "blocked_empty_md_job_set": "missing_or_failed_trajectories",
}


@dataclass(frozen=True)
class PhysicalEvidenceDraft:
    """Structured physical-evidence interpretation output.

    Inputs:
        evidence_summary_md: Markdown MD-derived physical evidence summary.
        stable_fraction: Fraction of selected MD jobs labeled stable.
        uncertainty_notes: Notes about failures, insufficiency, or uncertainty.
    Outputs:
        Serializable physical-evidence interpretation.
    """

    evidence_summary_md: str
    stable_fraction: float | None = None
    uncertainty_notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TrajectoryAnalysisDecisionDraft:
    """Structured trajectory-analysis Agent decision output.

    Inputs:
        decision_status: Agent-selected execution status from a bounded enum.
        decision_md: Markdown rationale and next-step plan.
        recommended_actions: Concrete actions for workflow scheduling or code generation.
        controlled_code_targets: Repo-controlled files the Agent may create or update.
        command_plan: Lightweight command plan; long tasks must use workflow heartbeat.
        blockers: Explicit blockers that prevent true trajectory-derived labels.
        expected_outputs: Expected trajectory-analysis artifacts.
    Outputs:
        Serializable decision payload consumed by TrajectoryAnalysisStage.
    """

    decision_status: str
    decision_md: str
    recommended_actions: list[str] = field(default_factory=list)
    controlled_code_targets: list[str] = field(default_factory=list)
    command_plan: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    expected_outputs: list[str] = field(default_factory=list)

    def validate(self) -> None:
        """Validate trajectory decision status and required narrative.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when invalid.
        """

        if self.decision_status not in VALID_TRAJECTORY_DECISION_STATUSES:
            raise ValueError(f"trajectory decision_status must be one of {sorted(VALID_TRAJECTORY_DECISION_STATUSES)}")
        _require_markdown(self.decision_md, "decision_md")


@dataclass(frozen=True)
class ReviewDraft:
    """Structured scientific review output.

    Inputs:
        verdict: One of succeeded, needs_attention, or failed.
        review_md: Markdown review report.
    Outputs:
        Validated review content.
    """

    verdict: str
    review_md: str

    def validate(self) -> None:
        """Validate review verdict and markdown.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when invalid.
        """

        if self.verdict not in VALID_REVIEW_VERDICTS:
            raise ValueError(f"review verdict must be one of {sorted(VALID_REVIEW_VERDICTS)}")
        _require_markdown(self.review_md, "review_md")


@dataclass(frozen=True)
class IterationDecisionDraft:
    """Structured loop-continuation decision output.

    Inputs:
        continue_loop: Whether another active-learning iteration is recommended.
        next_department: Department that should receive ownership next.
        decision_md: Markdown rationale.
    Outputs:
        Serializable iteration decision content.
    """

    continue_loop: bool
    next_department: str
    decision_md: str = ""


def coerce_review_draft(data: object) -> ReviewDraft:
    """Coerce SDK or fallback output into ReviewDraft.

    Inputs:
        data: SDK final output, dictionary, or dataclass-like object.
    Outputs:
        Validated ReviewDraft.
    """

    draft = _coerce_dataclass(data, ReviewDraft)
    draft.validate()
    return draft


def coerce_trajectory_analysis_decision(data: object) -> TrajectoryAnalysisDecisionDraft:
    """Coerce SDK or fallback output into TrajectoryAnalysisDecisionDraft.

    Inputs:
        data: SDK final output, dictionary, or dataclass-like object.
    Outputs:
        Validated TrajectoryAnalysisDecisionDraft.
    """

    draft = _coerce_dataclass(
        data,
        TrajectoryAnalysisDecisionDraft,
        normalizers={"decision_status": _normalize_trajectory_decision_status},
    )
    draft.validate()
    return draft


def _coerce_dataclass(data: object, cls: type, normalizers: dict[str, Callable[[object], object]] | None = None):
    """Build a dataclass from common SDK output representations.

    Inputs:
        data: Object to coerce.
        cls: Dataclass type to instantiate.
    Outputs:
        Instance of cls.
    """

    if isinstance(data, cls):
        return data
    if hasattr(data, "model_dump"):
        payload = data.model_dump()
    elif hasattr(data, "dict"):
        payload = data.dict()
    elif isinstance(data, dict):
        payload = data
    else:
        payload = getattr(data, "__dict__", None)
    if not isinstance(payload, dict):
        raise ValueError(f"cannot coerce {type(data).__name__} into {cls.__name__}")
    if normalizers:
        payload = dict(payload)
        for field_name, normalize in normalizers.items():
            if field_name in payload:
                payload[field_name] = normalize(payload[field_name])
    return cls(**payload)


def _normalize_trajectory_decision_status(value: object) -> object:
    """Normalize common manifest statuses into trajectory decision statuses.

    Inputs:
        value: Candidate trajectory decision status.
    Outputs:
        Valid decision status when a known alias is provided; original value otherwise.
    """

    if isinstance(value, str):
        return TRAJECTORY_DECISION_STATUS_ALIASES.get(value, value)
    return value


def _require_markdown(value: str, field_name: str) -> None:
    """Require a non-empty markdown string.

    Inputs:
        value: Candidate markdown.
        field_name: Field name for error reporting.
    Outputs:
        None. Raises ValueError when invalid.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty markdown")


# End of file: output models for evaluation department Agents.
