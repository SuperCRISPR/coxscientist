from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    title: str
    goal: str
    inputs: list[str]
    outputs: list[str]
    acceptance_criteria: list[str]
    forbidden: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        return "\n".join(
            [
                f"# {self.task_id}: {self.title}",
                "",
                "## Goal",
                "",
                self.goal,
                "",
                "## Inputs",
                "",
                *[f"- `{item}`" for item in self.inputs],
                "",
                "## Outputs",
                "",
                *[f"- `{item}`" for item in self.outputs],
                "",
                "## Acceptance Criteria",
                "",
                *[f"- {item}" for item in self.acceptance_criteria],
                "",
                "## Forbidden",
                "",
                *[f"- {item}" for item in self.forbidden],
                "",
            ]
        )

    def to_dict(self) -> dict:
        return asdict(self)

