from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

from project_tool.agent_loader import ensure_project_agents_loaded

ensure_project_agents_loaded()

from project_tool.runtime.llm.runtime import LLMRuntime, LLMSettings  # noqa: E402
from project_tool.runtime.llm.codex_config import apply_codex_openai_environment  # noqa: E402
from project_tool.workflow.base import WorkflowStage  # noqa: E402
from project_tool.workflow.registry import PIPELINES, build_stage as build_project_stage  # noqa: E402


def build_stage(name: str, llm_runtime: LLMRuntime | None = None) -> WorkflowStage:
    """Build a deterministic workflow stage from the `.tool/` registry."""
    return build_project_stage(name, llm_runtime=llm_runtime)


def build_agent(name: str, llm_runtime: LLMRuntime | None = None) -> WorkflowStage:
    """Compatibility alias for older CLI code that still says Agent."""
    return build_stage(name, llm_runtime=llm_runtime)


def build_llm_runtime(args) -> LLMRuntime:
    """Build the configured LLM runtime for CLI execution."""
    apply_codex_openai_environment()
    mode = getattr(args, "llm_mode", "optional")
    model = getattr(args, "model", None) or os.environ.get("OPENAI_MODEL")
    disable_tracing = bool(getattr(args, "disable_tracing", False))
    return LLMRuntime(LLMSettings(mode=mode, model=model, disable_tracing=disable_tracing))


def default_training_wrapper_command(script_name: str) -> str:
    """Build the repository-standard training wrapper command.

    Args:
        script_name: Wrapper filename under `.tool/cli`.

    Returns:
        Shell command string that launches the wrapper with the active Python interpreter.
    """

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / ".tool" / "cli" / script_name
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script_path))}"


# End of file: CLI helpers that bridge to workflow stages and LLM runtime.
