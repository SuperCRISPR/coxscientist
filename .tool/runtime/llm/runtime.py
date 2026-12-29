from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Callable

from project_tool.review_book import load_agent_lessons
from project_tool.runtime.core.llm_trace import LLMTraceLogger
from project_tool.runtime.llm.codex_config import apply_codex_openai_environment


LLMMode = str


@dataclass(frozen=True)
class LLMSettings:
    mode: LLMMode = "optional"
    model: str | None = None
    disable_tracing: bool = False

    def validate(self) -> None:
        if self.mode not in {"off", "optional", "required"}:
            raise ValueError("--llm-mode must be one of: off, optional, required")


@dataclass(frozen=True)
class LLMRequest:
    agent_name: str
    instruction: str
    context: dict[str, Any]
    output_schema: type | None = None
    run_dir: str | None = None
    context_sources: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LLMResponse:
    data: Any
    text: str
    model: str | None = None
    mode: LLMMode = "off"
    used_fallback: bool = False
    fallback_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    trace_path: str | None = None


class LLMRuntime:
    """LLM generation boundary used by Phase 2+ Agents."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or LLMSettings()
        self.settings.validate()

    def generate_structured(
        self,
        request: LLMRequest,
        fallback: Callable[[str | None], Any],
    ) -> LLMResponse:
        prompt = _build_prompt(request)
        trace = _make_trace(self.settings, request, prompt)

        if self.settings.mode == "off":
            data = fallback("llm_mode_off")
            text = _to_text(data)
            metadata = {"used_fallback": True, "fallback_reason": "llm_mode_off"}
            if trace:
                trace.write_success(text, data, metadata)
            return LLMResponse(
                data=data,
                text=text,
                model=self.settings.model,
                mode="off",
                used_fallback=True,
                fallback_reason="llm_mode_off",
                metadata=metadata,
                trace_path=trace.relative_path if trace else None,
            )

        try:
            data, text, metadata = self._run_openai_agents(request, prompt)
            if trace:
                trace.write_success(text, data, {"used_fallback": False, **metadata})
            return LLMResponse(
                data=data,
                text=text,
                model=self.settings.model or metadata.get("model"),
                mode=self.settings.mode,
                used_fallback=False,
                metadata=metadata,
                trace_path=trace.relative_path if trace else None,
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            if self.settings.mode == "required":
                if trace:
                    trace.write_failure(reason, {"used_fallback": False, "fallback_reason": reason})
                raise
            data = fallback(reason)
            text = _to_text(data)
            metadata = {"used_fallback": True, "fallback_reason": reason}
            if trace:
                trace.write_success(text, data, metadata)
            return LLMResponse(
                data=data,
                text=text,
                model=self.settings.model,
                mode=self.settings.mode,
                used_fallback=True,
                fallback_reason=reason,
                metadata=metadata,
                trace_path=trace.relative_path if trace else None,
            )

    def _run_openai_agents(self, request: LLMRequest, prompt: str) -> tuple[Any, str, dict[str, Any]]:
        bridge_metadata = apply_codex_openai_environment()
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        try:
            from agents import Runner
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError("openai-agents package is not installed") from exc

        if self.settings.disable_tracing:
            os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

        agent, declaration_source, run_context = self._build_declared_agent(request)
        result = Runner.run_sync(agent, prompt, context=run_context)
        final_output = result.final_output
        if request.output_schema is not None and not isinstance(final_output, request.output_schema):
            final_output = _parse_schema_output(final_output, request.output_schema)
        text = _to_text(final_output)
        return final_output, text, {
            "model": self.settings.model or os.environ.get("OPENAI_MODEL"),
            "agent_declaration": declaration_source,
            "codex_config_bridge": {
                "provider": bridge_metadata.get("provider"),
                "base_url": os.environ.get("OPENAI_BASE_URL") or bridge_metadata.get("base_url"),
                "api_key_available": bool(os.environ.get("OPENAI_API_KEY")),
                "applied": bridge_metadata.get("applied", []),
            },
        }

    def _build_declared_agent(self, request: LLMRequest) -> tuple[Any, str, Any | None]:
        """Build an SDK Agent from department-local `.agents/` declarations.

        Inputs:
            request: Structured generation request.
        Outputs:
            Tuple of SDK Agent instance, declaration source label, and local context.
        """

        from agents import Agent

        try:
            from project_agents.registry import SDK_AGENT_REGISTRY, build_sdk_agent_graph
        except Exception:
            SDK_AGENT_REGISTRY = {}

        spec = SDK_AGENT_REGISTRY.get(request.agent_name)
        if spec is not None:
            agent = build_sdk_agent_graph(
                SDK_AGENT_REGISTRY,
                request.agent_name,
                model_override=self.settings.model,
                output_type_override=spec.output_type or request.output_schema,
            )
            return agent, "sdk_agent_registry", _build_agent_context(spec, request)

        kwargs = {
            "name": request.agent_name,
            "instructions": request.instruction,
        }
        if self.settings.model:
            kwargs["model"] = self.settings.model
        if request.output_schema is not None:
            kwargs["output_type"] = request.output_schema
        return Agent(**kwargs), "ephemeral_request_agent", None


def _make_trace(settings: LLMSettings, request: LLMRequest, prompt: str) -> LLMTraceLogger | None:
    if not request.run_dir:
        return None
    trace = LLMTraceLogger(
        run_dir=Path(request.run_dir),
        agent_name=request.agent_name,
        model=settings.model,
        mode=settings.mode,
        output_schema=request.output_schema,
        context_sources=request.context_sources,
    )
    trace.write_request(request.instruction, prompt, request.context)
    return trace


def _build_prompt(request: LLMRequest) -> str:
    schema_hint = ""
    if request.output_schema is not None:
        fields = getattr(request.output_schema, "__annotations__", {})
        if fields:
            schema_hint = (
                "\nReturn JSON only with these keys: "
                + ", ".join(fields.keys())
                + ". Markdown values must be strings."
            )
    guidance = _load_manager_guidance(request)
    guidance_section = ""
    if guidance:
        guidance_section = f"\n\nGeneral Manager routed guidance for this department:\n{guidance}"
    return (
        "Use the provided context to produce the requested structured output. "
        "Do not claim that structure generation, training, GROMACS, MCP, or Temporal "
        "has been completed unless the context explicitly says so."
        f"{schema_hint}{guidance_section}\n\n"
        f"Context JSON:\n{json.dumps(request.context, ensure_ascii=False, indent=2)}"
    )


def _parse_schema_output(final_output: Any, output_schema: type) -> Any:
    if isinstance(final_output, str):
        payload = json.loads(final_output)
    elif hasattr(final_output, "model_dump"):
        payload = final_output.model_dump()
    elif hasattr(final_output, "dict"):
        payload = final_output.dict()
    else:
        payload = final_output
    if hasattr(output_schema, "__dataclass_fields__") and isinstance(payload, dict):
        return output_schema(**payload)
    return payload


def _to_text(data: Any) -> str:
    if isinstance(data, str):
        return data
    if hasattr(data, "model_dump_json"):
        return data.model_dump_json(indent=2)
    if hasattr(data, "dict"):
        return json.dumps(data.dict(), ensure_ascii=False, indent=2)
    if hasattr(data, "__dict__"):
        return json.dumps(data.__dict__, ensure_ascii=False, indent=2)
    return json.dumps(data, ensure_ascii=False, indent=2)


def _build_agent_context(spec: Any, request: LLMRequest) -> Any | None:
    """Build department-local SDK context for a declared Agent.

    Inputs:
        spec: Department-local AgentSpec with optional context_type.
        request: Runtime LLM request.
    Outputs:
        Context object passed to the SDK Runner, or None when unavailable.
    """

    if spec.context_type is None or request.run_dir is None:
        return None
    context_payload = request.context if isinstance(request.context, dict) else {}
    settings = {}
    task_metadata = context_payload.get("task_metadata", {})
    run_dir = Path(request.run_dir)
    settings_path = run_dir / "config" / "run_settings.json"
    task_path = run_dir / "config" / "task.json"
    if settings_path.exists():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if not task_metadata and task_path.exists():
        task_metadata = json.loads(task_path.read_text(encoding="utf-8"))
    run_id = run_dir.name
    current_iteration = settings.get("current_iteration")
    if spec.metadata.get("department") == "general_manager":
        try:
            return spec.context_type(
                run_dir=str(run_dir),
                run_id=run_id,
                department=spec.metadata.get("department", "unknown"),
                current_iteration=current_iteration,
                task_metadata=task_metadata,
                settings=settings,
                review_lessons=load_agent_lessons(run_dir.parent.parent),
            )
        except TypeError:
            pass
    try:
        return spec.context_type(
            run_dir=str(run_dir),
            run_id=run_id,
            department=spec.metadata.get("department", "unknown"),
            current_iteration=current_iteration,
            task_metadata=task_metadata,
            settings=settings,
        )
    except TypeError:
        return spec.context_type(
            run_dir=str(run_dir),
            run_id=run_id,
            task_metadata=task_metadata,
            settings=settings,
        )


def _load_manager_guidance(request: LLMRequest) -> str:
    """Read department guidance that GeneralManagerAgent routed for this Agent.

    Args:
        request: Structured LLM request.

    Returns:
        Markdown guidance for the Agent's department, or an empty string.
    """

    if not request.run_dir:
        return ""
    department = _department_for_agent(request.agent_name)
    if not department or department == "general_manager":
        return ""
    guidance_path = (
        Path(request.run_dir)
        / "departments"
        / "general_manager"
        / "outbox"
        / f"review_guidance_to_{department}.md"
    )
    if not guidance_path.exists():
        return ""
    return guidance_path.read_text(encoding="utf-8")[:12000]


def _department_for_agent(agent_name: str) -> str:
    """Return the deterministic department owner for common workflow Agents."""

    mapping = {
        "RequirementAgent": "requirements",
        "RequirementsManagerAgent": "requirements",
        "LiteratureSearchAgent": "research",
        "PaperReaderAgent": "research",
        "ResearchManagerAgent": "research",
        "MethodSelectorAgent": "strategy",
        "PlannerAgent": "strategy",
        "LiteraturePlannerAgent": "strategy",
        "ActiveLearningStrategyAgent": "strategy",
        "StrategyManagerAgent": "strategy",
        "CodingTaskAgent": "engineering",
        "StructureGeneratorAgent": "engineering",
        "DatasetBuilderAgent": "engineering",
        "BoltzFineTuneAgent": "engineering",
        "MDProtocolAgent": "engineering",
        "GromacsJobAgent": "engineering",
        "EngineeringManagerAgent": "engineering",
        "EvaluatorAgent": "evaluation",
        "MDAnalysisAgent": "evaluation",
        "TrajectoryAnalysisAgent": "evaluation",
        "PhysicalLabelAgent": "evaluation",
        "StrategyRevisionAgent": "strategy",
        "IterationAgent": "evaluation",
        "ReviewerAgent": "evaluation",
        "EvaluationManagerAgent": "evaluation",
        "ReportWriterAgent": "reporting",
        "WorkflowAuditAgent": "reporting",
        "SubmissionPackagerAgent": "reporting",
        "ReportingManagerAgent": "reporting",
    }
    return mapping.get(agent_name, "")


# End of file: LLM runtime bridge for SDK Agents, manager-routed guidance, and fallback generation.
