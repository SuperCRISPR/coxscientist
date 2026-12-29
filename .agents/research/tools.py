from __future__ import annotations

from project_agents.research.context import ResearchContext
from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_tool.agent_tools import list_artifacts as _list_artifacts
from project_tool.agent_tools import read_artifact_excerpt as _read_artifact_excerpt
from project_tool.agent_tools import read_task_context as _read_task_context


@sdk_function_tool
def read_research_task_context(ctx: RunContextWrapper[ResearchContext]) -> dict:
    """Read compact task metadata for literature and public-evidence research."""

    return _read_task_context(ctx.context.run_dir)


@sdk_function_tool
def list_research_artifacts(ctx: RunContextWrapper[ResearchContext], limit: int = 100) -> list[str]:
    """List bounded run artifacts relevant to public-evidence research."""

    paths = _list_artifacts(ctx.context.run_dir, limit=max(1, limit))
    return [path for path in paths if path.startswith("artifacts/literature/") or path.startswith("config/")]


@sdk_function_tool
def read_research_artifact_excerpt(
    ctx: RunContextWrapper[ResearchContext],
    artifact_path: str,
    max_chars: int = 8000,
) -> str:
    """Read a bounded excerpt from a literature or configuration artifact."""

    _require_allowed_prefix(artifact_path, ["artifacts/literature/", "config/"])
    return _read_artifact_excerpt(ctx.context.run_dir, artifact_path, max_chars=max(1, max_chars))


def _require_allowed_prefix(path: str, prefixes: list[str]) -> None:
    """Reject artifact reads outside department-relevant prefixes.

    Inputs:
        path: Relative artifact path requested by the Agent.
        prefixes: Allowed relative prefixes.
    Outputs:
        None. Raises ValueError when path is outside the allowed prefixes.
    """

    if not any(path.startswith(prefix) for prefix in prefixes):
        raise ValueError(f"research tool cannot read artifact outside allowed prefixes: {path}")


__all__ = [
    "list_research_artifacts",
    "read_research_artifact_excerpt",
    "read_research_task_context",
]


# End of file: SDK function tools for research department Agents.
