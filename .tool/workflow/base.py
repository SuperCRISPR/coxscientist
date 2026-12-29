from __future__ import annotations

from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import time
from typing import TYPE_CHECKING

from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.messages import append_agent_message
from project_tool.runtime.core.progress import ProgressReporter
from project_tool.runtime.core.run_context import RunContext

if TYPE_CHECKING:
    from project_tool.runtime.llm.runtime import LLMRuntime


@dataclass
class StageResult:
    """Result returned by one deterministic workflow stage.

    Inputs:
        None. Instances are constructed by stage implementations after their
        work is complete.
    Outputs:
        A structured execution result with status, summary, artifacts, messages,
        recommended next actions, and optional metadata.
    """

    status: str
    summary: str
    created_artifacts: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class WorkflowStage(ABC):
    """Base class for deterministic workflow stages.

    Inputs:
        Optional LLM runtime used only by stages that need model reasoning.
    Outputs:
        Concrete subclasses produce StageResult records through execute().
    """

    name = "WorkflowStage"
    stage_name = "WorkflowStage"
    next_agent = "DirectorAgent"

    def __init__(self, llm_runtime: "LLMRuntime | None" = None) -> None:
        self.llm_runtime = llm_runtime

    def execute(self, ctx: RunContext, input_artifacts: list[str] | None = None) -> StageResult:
        """Execute the stage with durable logging and handoff messages.

        Inputs:
            ctx: Current run context with paths, DB, and settings.
            input_artifacts: Optional artifact paths from previous stages.
        Outputs:
            StageResult returned by the subclass run() implementation.
        """

        inputs = input_artifacts or []
        started_at = time.monotonic()
        reporter = ProgressReporter(ctx, self.name)
        ctx.mark_agent_executed(self.name, status="running")
        reporter.emit("stage_start", f"{self.name} started", elapsed_seconds=0.0, eta_status="unknown", details={"inputs": inputs})
        append_agent_log(ctx.agent_log_path, self.stage_name, "started", f"public_name={self.name} inputs={inputs}")
        try:
            result = self.run(ctx, inputs)
        except Exception as exc:
            elapsed = time.monotonic() - started_at
            ctx.mark_failed(self.name, str(exc))
            reporter.emit("stage_failed", f"{self.name} failed: {exc}", elapsed_seconds=elapsed, eta_status="not_applicable")
            append_agent_log(ctx.agent_log_path, self.stage_name, "failed", str(exc))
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
        elapsed = time.monotonic() - started_at
        reporter.emit(
            "stage_finish",
            result.summary,
            elapsed_seconds=elapsed,
            eta_status="not_applicable",
            details={"status": result.status, "artifact_count": len(result.created_artifacts)},
        )
        append_agent_log(ctx.agent_log_path, self.stage_name, "finished", result.summary)
        return result

    @abstractmethod
    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Run the stage-specific deterministic work.

        Inputs:
            ctx: Current run context.
            input_artifacts: Optional artifact paths from previous stages.
        Outputs:
            StageResult describing the stage outcome.
        """

        raise NotImplementedError


AgentResult = StageResult
BaseAgent = WorkflowStage


# End of file: defines deterministic workflow stage primitives and legacy aliases.
