from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PlanDraft:
    """Structured planning output produced by PlanningAgent.

    Inputs:
        research_questions_md: Markdown research questions.
        model_plan_md: Markdown model plan.
        agent_system_plan_md: Markdown Agent system plan.
    Outputs:
        Validated planning content.
    """

    research_questions_md: str
    model_plan_md: str
    agent_system_plan_md: str

    def validate(self) -> None:
        """Validate required markdown fields.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when required content is absent.
        """

        _require_markdown(self.research_questions_md, "research_questions_md")
        _require_markdown(self.model_plan_md, "model_plan_md")
        _require_markdown(self.agent_system_plan_md, "agent_system_plan_md")


@dataclass(frozen=True)
class LiteraturePlanDraft:
    """Structured literature-aware plan update.

    Inputs:
        model_plan_v2_md: Updated model plan.
        iteration_plan_v1_md: Iteration plan.
        coding_task_md: Engineering task packet.
    Outputs:
        Validated literature-aware planning content.
    """

    model_plan_v2_md: str
    iteration_plan_v1_md: str
    coding_task_md: str

    def validate(self) -> None:
        """Validate required markdown fields and core literature references.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when required content is absent.
        """

        _require_markdown(self.model_plan_v2_md, "model_plan_v2_md")
        _require_markdown(self.iteration_plan_v1_md, "iteration_plan_v1_md")
        _require_markdown(self.coding_task_md, "coding_task_md")
        required_terms = ["BioEmu", "P2DFlow", "STARLING"]
        combined = "\n".join([self.model_plan_v2_md, self.iteration_plan_v1_md, self.coding_task_md])
        _require_terms(combined, required_terms, "literature plan")


@dataclass(frozen=True)
class MethodStrategyDraft:
    """Structured method-selection output.

    Inputs:
        selected_methods: Names of selected method families.
        rationale_md: Markdown rationale and tradeoffs.
        risk_register_md: Markdown risk register.
    Outputs:
        Serializable method strategy content.
    """

    selected_methods: list[str] = field(default_factory=list)
    rationale_md: str = ""
    risk_register_md: str = ""


@dataclass(frozen=True)
class ActiveLearningDecisionDraft:
    """Structured active-learning decision output.

    Inputs:
        selected_query_ids: Candidate identifiers selected for MD.
        selection_rationale_md: Markdown query-selection rationale.
        budget_update: Optional MD budget or parameter changes.
    Outputs:
        Serializable active-learning decision content.
    """

    selected_query_ids: list[str] = field(default_factory=list)
    selection_rationale_md: str = ""
    budget_update: dict[str, float | int | str | bool] = field(default_factory=dict)


def coerce_plan_draft(data: object) -> PlanDraft:
    """Coerce SDK or fallback output into PlanDraft.

    Inputs:
        data: SDK final output, dictionary, or dataclass-like object.
    Outputs:
        Validated PlanDraft.
    """

    draft = _coerce_dataclass(data, PlanDraft)
    draft.validate()
    return draft


def coerce_literature_plan_draft(data: object) -> LiteraturePlanDraft:
    """Coerce SDK or fallback output into LiteraturePlanDraft.

    Inputs:
        data: SDK final output, dictionary, or dataclass-like object.
    Outputs:
        Validated LiteraturePlanDraft.
    """

    draft = _coerce_dataclass(data, LiteraturePlanDraft)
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


# End of file: output models for strategy department Agents.
