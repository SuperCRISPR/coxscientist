from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import re
from typing import Any, Callable, Generic, TypeVar


T = TypeVar("T")

try:  # pragma: no cover - depends on optional OpenAI Agents SDK package
    from agents import RunContextWrapper as RunContextWrapper
except Exception:  # pragma: no cover - local fallback used when SDK is absent

    @dataclass(frozen=True)
    class RunContextWrapper(Generic[T]):
        """Fallback context wrapper used when the OpenAI Agents SDK is absent.

        Inputs:
            context: Application-local runtime context object.
        Outputs:
            A small object with the same `.context` access pattern used by SDK tools.
        """

        context: T


def sdk_function_tool(func: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
    """Decorate a function as an SDK function tool with an import-safe fallback.

    Inputs:
        func: Function to expose as an Agent tool, or None when used with options.
        kwargs: Keyword options forwarded to `agents.function_tool` when available.
    Outputs:
        An SDK FunctionTool when `openai-agents` is installed, otherwise the original
        function with lightweight metadata for local inspection and tests.
    """

    try:  # pragma: no cover - depends on optional OpenAI Agents SDK package
        from agents import function_tool
    except Exception:
        return _fallback_function_tool(func, **kwargs)
    kwargs.setdefault("strict_mode", False)
    if func is None:
        return function_tool(**kwargs)
    return function_tool(func, **kwargs)


def _fallback_function_tool(func: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
    """Return a local metadata decorator when SDK tool creation is unavailable.

    Inputs:
        func: Function to annotate, or None when used as a decorator factory.
        kwargs: Tool metadata options requested by the caller.
    Outputs:
        The original function annotated with `__sdk_function_tool__` metadata.
    """

    def decorate(inner: Callable[..., Any]) -> Callable[..., Any]:
        """Attach local SDK tool metadata to a function.

        Inputs:
            inner: Function being decorated.
        Outputs:
            The same function with local metadata attributes.
        """

        setattr(inner, "__sdk_function_tool__", True)
        setattr(inner, "__sdk_function_tool_options__", dict(kwargs))
        return inner

    if func is None:
        return decorate
    return decorate(func)


@dataclass(frozen=True)
class AgentSpec:
    """Readable SDK Agent declaration with lazy SDK construction.

    Inputs:
        name: Public OpenAI Agents SDK Agent name.
        instructions: Agent instructions passed to `agents.Agent`.
        tools: Direct tool functions/classes the Agent can call.
        output_type: Optional structured output schema.
        handoff_names: Names of downstream SDK Agents this Agent may hand off to.
        handoff_description: Optional description used when this Agent is offered
            as a handoff target.
        tool_agent_names: Names of worker Agents exposed through `Agent.as_tool()`.
        tool_agent_overrides: Optional tool names/descriptions for worker Agent tools.
        context_type: Optional department-local context model.
        model: Optional model override for this Agent.
        model_settings: Optional SDK model settings object.
        mcp_servers: Optional SDK MCP server declarations.
        input_guardrails: Optional SDK input guardrails.
        output_guardrails: Optional SDK output guardrails.
        hooks: Optional SDK lifecycle hooks.
        tool_use_behavior: Optional SDK tool-use behavior override.
        reset_tool_choice: Optional SDK reset-tool-choice override.
        metadata: Additional declaration metadata for readers and registries.
    Outputs:
        AgentSpec can be inspected without installing `openai-agents`, and can
        build a real SDK Agent through to_sdk_agent().
    """

    name: str
    instructions: str
    tools: list[Any] = field(default_factory=list)
    output_type: type | None = None
    handoff_names: list[str] = field(default_factory=list)
    handoff_description: str | None = None
    tool_agent_names: list[str] = field(default_factory=list)
    tool_agent_overrides: dict[str, dict[str, str]] = field(default_factory=dict)
    context_type: type | None = None
    model: str | None = None
    model_settings: Any | None = None
    mcp_servers: list[Any] = field(default_factory=list)
    input_guardrails: list[Any] = field(default_factory=list)
    output_guardrails: list[Any] = field(default_factory=list)
    hooks: Any | None = None
    tool_use_behavior: Any | None = None
    reset_tool_choice: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_sdk_agent(
        self,
        handoffs: list[Any] | None = None,
        tool_agents: list[tuple[str, Any]] | None = None,
        model_override: str | None = None,
        output_type_override: type | None = None,
    ) -> Any:
        """Build a real OpenAI Agents SDK Agent from this declaration.

        Inputs:
            handoffs: Optional SDK Agent objects to expose as handoff targets.
            tool_agents: Optional named SDK Agent objects exposed via `as_tool()`.
            model_override: Optional runtime model override.
            output_type_override: Optional runtime structured output override.
        Outputs:
            An `agents.Agent` instance.
        """

        try:
            from agents import Agent
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError("openai-agents package is not installed") from exc
        tools = list(self.tools)
        for tool_agent_name, tool_agent in tool_agents or []:
            tools.append(_agent_as_tool(tool_agent_name, tool_agent, self.tool_agent_overrides))

        output_type = _sdk_output_type(output_type_override or self.output_type)
        kwargs: dict[str, Any] = {
            "name": self.name,
            "instructions": self.instructions,
        }
        if self.handoff_description:
            kwargs["handoff_description"] = self.handoff_description
        if tools:
            kwargs["tools"] = tools
        if output_type is not None:
            kwargs["output_type"] = output_type
        if handoffs:
            kwargs["handoffs"] = handoffs
        if model_override or self.model:
            kwargs["model"] = model_override or self.model
        if self.model_settings is not None:
            kwargs["model_settings"] = self.model_settings
        if self.mcp_servers:
            kwargs["mcp_servers"] = self.mcp_servers
        if self.input_guardrails:
            kwargs["input_guardrails"] = self.input_guardrails
        if self.output_guardrails:
            kwargs["output_guardrails"] = self.output_guardrails
        if self.hooks is not None:
            kwargs["hooks"] = self.hooks
        if self.tool_use_behavior is not None:
            kwargs["tool_use_behavior"] = self.tool_use_behavior
        if self.reset_tool_choice is not None:
            kwargs["reset_tool_choice"] = self.reset_tool_choice
        return Agent(**_supported_agent_kwargs(Agent, kwargs))


def build_sdk_agent_graph(
    registry: dict[str, AgentSpec],
    root_name: str,
    model_override: str | None = None,
    output_type_override: type | None = None,
) -> Any:
    """Build one SDK Agent and its declared handoff targets.

    Inputs:
        registry: Mapping from Agent name to AgentSpec.
        root_name: Name of the Agent to construct.
        model_override: Optional model override to apply to constructed Agents.
        output_type_override: Optional root Agent output schema override.
    Outputs:
        A real OpenAI Agents SDK Agent with declared handoffs and worker tools.
    """

    return _build_sdk_agent_graph(
        registry,
        root_name,
        stack=set(),
        include_handoffs=True,
        include_tool_agents=True,
        model_override=model_override,
        output_type_override=output_type_override,
    )


def _build_sdk_agent_graph(
    registry: dict[str, AgentSpec],
    root_name: str,
    stack: set[str],
    include_handoffs: bool,
    include_tool_agents: bool,
    model_override: str | None,
    output_type_override: type | None,
) -> Any:
    """Build an SDK Agent graph with shallow cycle protection.

    Inputs:
        registry: Mapping from Agent name to AgentSpec.
        root_name: Name of the Agent to construct.
        stack: Names already being constructed.
        include_handoffs: Whether to attach handoff Agents.
        include_tool_agents: Whether to attach worker Agents through `as_tool()`.
        model_override: Optional model override for constructed Agents.
        output_type_override: Optional root Agent output schema override.
    Outputs:
        A constructed SDK Agent object.
    """

    spec = registry[root_name]
    if root_name in stack:
        return spec.to_sdk_agent(model_override=model_override)

    next_stack = {*stack, root_name}
    handoffs = []
    if include_handoffs:
        handoffs = [
            _build_sdk_agent_graph(
                registry,
                name,
                stack=next_stack,
                include_handoffs=False,
                include_tool_agents=False,
                model_override=model_override,
                output_type_override=None,
            )
            for name in spec.handoff_names
            if name in registry
        ]

    tool_agents = []
    if include_tool_agents:
        tool_agents = [
            (
                name,
                _build_sdk_agent_graph(
                    registry,
                    name,
                    stack=next_stack,
                    include_handoffs=False,
                    include_tool_agents=False,
                    model_override=model_override,
                    output_type_override=None,
                ),
            )
            for name in spec.tool_agent_names
            if name in registry
        ]
    return spec.to_sdk_agent(
        handoffs=handoffs,
        tool_agents=tool_agents,
        model_override=model_override,
        output_type_override=output_type_override,
    )


def _agent_as_tool(agent_name: str, agent: Any, overrides: dict[str, dict[str, str]]) -> Any:
    """Convert an SDK Agent into a manager-callable tool.

    Inputs:
        agent_name: Registry name of the worker Agent.
        agent: Constructed SDK Agent object.
        overrides: Optional per-Agent tool name and description overrides.
    Outputs:
        SDK tool object returned by `Agent.as_tool()`.
    """

    if not hasattr(agent, "as_tool"):
        return agent
    override = overrides.get(agent_name, {})
    tool_name = override.get("tool_name", _default_tool_name(agent_name))
    tool_description = override.get(
        "tool_description",
        f"Run {agent_name} and return its structured result to the manager Agent.",
    )
    return agent.as_tool(tool_name=tool_name, tool_description=tool_description)


def _sdk_output_type(output_type: type | None) -> Any | None:
    """Build an SDK-compatible output schema for local output models.

    Inputs:
        output_type: Dataclass, pydantic model, dict, str, or None.
    Outputs:
        SDK output type. Dataclasses use non-strict AgentOutputSchema because
        strict SDK schemas reject default-factory fields.
    """

    if output_type is None:
        return None
    if hasattr(output_type, "__dataclass_fields__"):
        try:
            from agents import AgentOutputSchema
        except Exception:
            return output_type
        return AgentOutputSchema(output_type, strict_json_schema=False)
    return output_type


def _default_tool_name(agent_name: str) -> str:
    """Create a stable SDK tool name from an Agent name.

    Inputs:
        agent_name: CamelCase Agent name.
    Outputs:
        Lower snake_case tool name.
    """

    name = re.sub(r"Agent$", "", agent_name)
    name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return f"run_{name.lower()}"


def _supported_agent_kwargs(agent_cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter Agent constructor kwargs for the installed SDK version.

    Inputs:
        agent_cls: Imported `agents.Agent` class.
        kwargs: Candidate keyword arguments.
    Outputs:
        Keyword arguments accepted by the available Agent constructor.
    """

    try:
        signature = inspect.signature(agent_cls)
    except (TypeError, ValueError):
        return kwargs
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


# End of file: lazy OpenAI Agents SDK declaration, tool, and graph helpers.
