from __future__ import annotations

from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from src.core.agent_log import append_agent_log
from src.core.messages import append_agent_message
from src.core.run_context import RunContext

if TYPE_CHECKING:
    from src.llm.runtime import LLMRuntime


@dataclass
class AgentResult:
    status: str
    summary: str
    created_artifacts: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class BaseAgent(ABC):
    name = "BaseAgent"
    next_agent = "DirectorAgent"

    def __init__(self, llm_runtime: "LLMRuntime | None" = None) -> None:
        self.llm_runtime = llm_runtime

    def execute(self, ctx: RunContext, input_artifacts: list[str] | None = None) -> AgentResult:
        inputs = input_artifacts or []
        ctx.mark_agent_executed(self.name, status="running")
        append_agent_log(ctx.agent_log_path, self.name, "started", f"inputs={inputs}")
        try:
            result = self.run(ctx, inputs)
        except Exception as exc:
            ctx.mark_failed(self.name, str(exc))
            append_agent_log(ctx.agent_log_path, self.name, "failed", str(exc))
            raise
        append_agent_message(
            ctx=ctx,
            from_agent=self.name,
            to_agent=self.next_agent,
            artifact_type="agent_result",
            paths=result.created_artifacts,
            status=result.status,
            summary=result.summary,
            metadata=result.metadata,
        )
        append_agent_log(ctx.agent_log_path, self.name, "finished", result.summary)
        return result

    @abstractmethod
    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
        raise NotImplementedError
