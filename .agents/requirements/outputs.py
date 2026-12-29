from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequirementDraft:
    """Structured requirements output produced by RequirementAgent.

    Inputs:
        constraints_md: Markdown summary of competition constraints.
        submission_checklist_md: Markdown submission checklist.
        forbidden_data_policy_md: Markdown forbidden-data policy.
    Outputs:
        Validated requirement artifact content.
    """

    constraints_md: str
    submission_checklist_md: str
    forbidden_data_policy_md: str

    def validate(self) -> None:
        """Validate required markdown fields and forbidden-data terminology.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when required content is absent.
        """

        _require_markdown(self.constraints_md, "constraints_md")
        _require_markdown(self.submission_checklist_md, "submission_checklist_md")
        _require_markdown(self.forbidden_data_policy_md, "forbidden_data_policy_md")
        _require_terms(
            self.forbidden_data_policy_md,
            ["MD trajectories", "crystal structures", "NMR ensembles"],
            "forbidden_data_policy_md",
        )


@dataclass(frozen=True)
class RequirementArtifactSummary:
    """Paths written by the requirements department tools.

    Inputs:
        constraints: Relative constraints artifact path.
        checklist: Relative checklist artifact path.
        policy: Relative forbidden-data policy artifact path.
    Outputs:
        Serializable path summary for Agent tool calls.
    """

    constraints: str
    checklist: str
    policy: str


def coerce_requirement_draft(data: object) -> RequirementDraft:
    """Coerce SDK or fallback output into RequirementDraft.

    Inputs:
        data: SDK final output, dictionary, or dataclass-like object.
    Outputs:
        Validated RequirementDraft.
    """

    draft = _coerce_dataclass(data, RequirementDraft)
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


def _require_terms(value: str, terms: list[str], field_name: str) -> None:
    """Require that a string contains every expected term.

    Inputs:
        value: Text to inspect.
        terms: Required terms.
        field_name: Field name for error reporting.
    Outputs:
        None. Raises ValueError when terms are missing.
    """

    missing = [term for term in terms if term not in value]
    if missing:
        raise ValueError(f"{field_name} missing required terms: {missing}")


# End of file: output models for requirements department Agents.
