from __future__ import annotations

import os

from src.agents import AGENT_REGISTRY
from src.agents.base import BaseAgent
from src.llm.runtime import LLMRuntime, LLMSettings


DEFAULT_AGENT_SEQUENCE = [
    "RequirementAgent",
    "PlannerAgent",
    "ReviewerAgent",
    "ReportWriterAgent",
]

PIPELINES = {
    "planning": DEFAULT_AGENT_SEQUENCE,
    "structure": [
        "RequirementAgent",
        "PlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
    ],
    "trace_literature": [
        "RequirementAgent",
        "SeedLiteratureAgent",
        "PlannerAgent",
        "LiteraturePlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
    ],
    "real_research_v1": [
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
        "StructureGeneratorAgent",
        "EvaluatorAgent",
        "IterationAgent",
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
    ],
}


def build_agent(name: str, llm_runtime: LLMRuntime | None = None) -> BaseAgent:
    try:
        cls = AGENT_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(AGENT_REGISTRY))
        raise ValueError(f"unknown agent {name}; known agents: {known}") from exc
    return cls(llm_runtime=llm_runtime)


def build_llm_runtime(args) -> LLMRuntime:
    mode = getattr(args, "llm_mode", "optional")
    model = getattr(args, "model", None) or os.environ.get("OPENAI_MODEL")
    disable_tracing = bool(getattr(args, "disable_tracing", False))
    return LLMRuntime(LLMSettings(mode=mode, model=model, disable_tracing=disable_tracing))
