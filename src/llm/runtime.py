from __future__ import annotations

from dataclasses import dataclass, field
from dataclasses import is_dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable

from src.core.llm_trace import LLMTraceLogger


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
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        try:
            from agents import Agent, Runner
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError("openai-agents package is not installed") from exc

        if self.settings.disable_tracing:
            os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

        kwargs: dict[str, Any] = {
            "name": request.agent_name,
            "instructions": request.instruction,
        }
        if self.settings.model:
            kwargs["model"] = self.settings.model
        use_sdk_output_type = request.output_schema is not None and not is_dataclass(request.output_schema)
        if use_sdk_output_type:
            kwargs["output_type"] = request.output_schema

        agent = Agent(**kwargs)
        result = Runner.run_sync(agent, prompt)
        final_output = result.final_output
        if request.output_schema is not None and not isinstance(final_output, request.output_schema):
            final_output = _parse_schema_output(final_output, request.output_schema)
        text = _to_text(final_output)
        return final_output, text, {"model": self.settings.model}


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
    return (
        "Use the provided context to produce the requested structured output. "
        "Do not claim that structure generation, training, GROMACS, MCP, or Temporal "
        "has been completed unless the context explicitly says so."
        f"{schema_hint}\n\n"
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
    if is_dataclass(output_schema) and isinstance(payload, dict):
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
