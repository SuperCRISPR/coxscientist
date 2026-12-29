from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GeneralManagerPlan:
    """Structured orchestration plan produced by GeneralManagerAgent.

    Inputs:
        orchestration_plan_md: Markdown plan for department-owned phases.
        handoff_graph: Serializable manager handoff graph.
        blockers: Blocking issues that prevent autonomous execution.
        next_stage: Suggested next deterministic stage or department owner.
    Outputs:
        Validated orchestration content.
    """

    orchestration_plan_md: str
    handoff_graph: dict[str, Any] = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)
    next_stage: str = "RequirementAgent"

    def validate(self) -> None:
        """Validate required orchestration fields.

        Inputs:
            None.
        Outputs:
            None. Raises ValueError when required content is missing.
        """

        if not isinstance(self.orchestration_plan_md, str) or not self.orchestration_plan_md.strip():
            raise ValueError("orchestration_plan_md must be non-empty markdown")
        if not isinstance(self.handoff_graph, dict):
            raise ValueError("handoff_graph must be a dictionary")


def coerce_general_manager_plan(data: object) -> GeneralManagerPlan:
    """Coerce SDK or fallback output into `GeneralManagerPlan`.

    Inputs:
        data: SDK output, dictionary, or dataclass-like object.
    Outputs:
        Validated GeneralManagerPlan.
    """

    if isinstance(data, GeneralManagerPlan):
        plan = data
    elif hasattr(data, "model_dump"):
        plan = GeneralManagerPlan(**data.model_dump())
    elif hasattr(data, "dict"):
        plan = GeneralManagerPlan(**data.dict())
    elif isinstance(data, dict):
        plan = GeneralManagerPlan(**data)
    else:
        payload = getattr(data, "__dict__", None)
        if not isinstance(payload, dict):
            raise ValueError(f"cannot coerce {type(data).__name__} into GeneralManagerPlan")
        plan = GeneralManagerPlan(**payload)
    plan.validate()
    return plan


# End of file: structured outputs for General Manager SDK Agents.
