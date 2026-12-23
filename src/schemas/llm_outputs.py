from __future__ import annotations

from dataclasses import dataclass


VALID_REVIEW_VERDICTS = {"succeeded", "needs_attention", "failed"}


@dataclass(frozen=True)
class RequirementDraft:
    constraints_md: str
    submission_checklist_md: str
    forbidden_data_policy_md: str

    def validate(self) -> None:
        _require_markdown(self.constraints_md, "constraints_md")
        _require_markdown(self.submission_checklist_md, "submission_checklist_md")
        _require_markdown(self.forbidden_data_policy_md, "forbidden_data_policy_md")
        _require_terms(
            self.forbidden_data_policy_md,
            ["MD trajectories", "crystal structures", "NMR ensembles"],
            "forbidden_data_policy_md",
        )


@dataclass(frozen=True)
class PlanDraft:
    research_questions_md: str
    model_plan_md: str
    agent_system_plan_md: str

    def validate(self) -> None:
        _require_markdown(self.research_questions_md, "research_questions_md")
        _require_markdown(self.model_plan_md, "model_plan_md")
        _require_markdown(self.agent_system_plan_md, "agent_system_plan_md")


@dataclass(frozen=True)
class ReviewDraft:
    verdict: str
    review_md: str

    def validate(self) -> None:
        if self.verdict not in VALID_REVIEW_VERDICTS:
            raise ValueError(f"review verdict must be one of {sorted(VALID_REVIEW_VERDICTS)}")
        _require_markdown(self.review_md, "review_md")


@dataclass(frozen=True)
class ReportDraft:
    system_report_md: str
    final_report_draft_md: str

    def validate(self) -> None:
        _require_markdown(self.system_report_md, "system_report_md")
        _require_markdown(self.final_report_draft_md, "final_report_draft_md")
        forbidden_claims = ["GROMACS completed", "Temporal workflow completed", "training completed"]
        for claim in forbidden_claims:
            if claim.lower() in self.final_report_draft_md.lower():
                raise ValueError(f"final report makes unsupported claim: {claim}")


@dataclass(frozen=True)
class LiteraturePlanDraft:
    model_plan_v2_md: str
    iteration_plan_v1_md: str
    coding_task_md: str

    def validate(self) -> None:
        _require_markdown(self.model_plan_v2_md, "model_plan_v2_md")
        _require_markdown(self.iteration_plan_v1_md, "iteration_plan_v1_md")
        _require_markdown(self.coding_task_md, "coding_task_md")
        required_terms = ["BioEmu", "P2DFlow", "STARLING"]
        combined = "\n".join([self.model_plan_v2_md, self.iteration_plan_v1_md, self.coding_task_md])
        _require_terms(combined, required_terms, "literature plan")


def coerce_requirement_draft(data: object) -> RequirementDraft:
    draft = _coerce_dataclass(data, RequirementDraft)
    draft.validate()
    return draft


def coerce_plan_draft(data: object) -> PlanDraft:
    draft = _coerce_dataclass(data, PlanDraft)
    draft.validate()
    return draft


def coerce_review_draft(data: object) -> ReviewDraft:
    draft = _coerce_dataclass(data, ReviewDraft)
    draft.validate()
    return draft


def coerce_report_draft(data: object) -> ReportDraft:
    draft = _coerce_dataclass(data, ReportDraft)
    draft.validate()
    return draft


def coerce_literature_plan_draft(data: object) -> LiteraturePlanDraft:
    draft = _coerce_dataclass(data, LiteraturePlanDraft)
    draft.validate()
    return draft


def _coerce_dataclass(data: object, cls: type):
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
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty markdown")


def _require_terms(value: str, terms: list[str], field_name: str) -> None:
    missing = [term for term in terms if term not in value]
    if missing:
        raise ValueError(f"{field_name} missing required terms: {missing}")
