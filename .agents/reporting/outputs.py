from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReportDraft:
    """Structured final report output.

    Inputs:
        system_report_md: Markdown system report.
        final_report_draft_md: Markdown final competition report draft.
    Outputs:
        Validated report content.
    """

    system_report_md: str
    final_report_draft_md: str

    def validate(self) -> None:
        """Validate report markdown and unsupported completion claims.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when invalid.
        """

        _require_markdown(self.system_report_md, "system_report_md")
        _require_markdown(self.final_report_draft_md, "final_report_draft_md")
        forbidden_claims = ["GROMACS completed", "Temporal workflow completed", "training completed"]
        for claim in forbidden_claims:
            if claim.lower() in self.final_report_draft_md.lower():
                raise ValueError(f"final report makes unsupported claim: {claim}")


@dataclass(frozen=True)
class SubmissionAuditDraft:
    """Structured submission audit output.

    Inputs:
        audit_md: Markdown submission audit.
        ready: Whether the run appears ready to package.
        blockers: Blocking issues that prevent submission.
    Outputs:
        Serializable submission audit content.
    """

    audit_md: str
    ready: bool
    blockers: list[str] = field(default_factory=list)


def coerce_report_draft(data: object) -> ReportDraft:
    """Coerce SDK or fallback output into ReportDraft.

    Inputs:
        data: SDK final output, dictionary, or dataclass-like object.
    Outputs:
        Validated ReportDraft.
    """

    draft = _coerce_dataclass(data, ReportDraft)
    draft.validate()
    return draft


def _coerce_dataclass(data: object, cls: type):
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
    return cls(**payload)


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


# End of file: output models for reporting department Agents.
