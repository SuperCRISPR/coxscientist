from __future__ import annotations

import json
from pathlib import Path

from project_agents.general_manager.context import GeneralManagerContext
from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_tool.agent_tools import list_artifacts as _list_artifacts
from project_tool.agent_tools import read_artifact_excerpt as _read_artifact_excerpt
from project_tool.agent_tools import read_run_settings as _read_run_settings
from project_tool.agent_tools import read_task_context as _read_task_context


@sdk_function_tool
def read_general_manager_task_context(ctx: RunContextWrapper[GeneralManagerContext]) -> dict:
    """Read compact task metadata for top-level orchestration."""

    return _read_task_context(ctx.context.run_dir)


@sdk_function_tool
def read_general_manager_run_settings(ctx: RunContextWrapper[GeneralManagerContext]) -> dict:
    """Read current run settings for orchestration decisions."""

    return _read_run_settings(ctx.context.run_dir)


@sdk_function_tool
def list_general_manager_artifacts(ctx: RunContextWrapper[GeneralManagerContext], limit: int = 160) -> list[str]:
    """List bounded artifacts visible to the General Manager."""

    return _list_artifacts(ctx.context.run_dir, limit=max(1, limit))


@sdk_function_tool
def read_general_manager_agent_lessons(ctx: RunContextWrapper[GeneralManagerContext]) -> dict:
    """Read reusable Agent execution lessons from the project review book.

    Returns:
        Structured lessons that the General Manager can translate into
        department-specific handoff guidance for this run.
    """

    if ctx.context.review_lessons:
        return ctx.context.review_lessons
    run_dir = Path(ctx.context.run_dir)
    review_path = run_dir.parent.parent / ".review" / "agent_lessons.json"
    if not review_path.exists():
        return {"schema_version": "agent-lessons-v1", "entries": []}
    return json.loads(review_path.read_text(encoding="utf-8"))


@sdk_function_tool
def read_general_manager_artifact_excerpt(
    ctx: RunContextWrapper[GeneralManagerContext],
    artifact_path: str,
    max_chars: int = 10000,
) -> str:
    """Read a bounded excerpt from a run artifact."""

    _require_relative_artifact_path(artifact_path)
    return _read_artifact_excerpt(ctx.context.run_dir, artifact_path, max_chars=max(1, max_chars))


@sdk_function_tool
def write_general_manager_handoff(
    ctx: RunContextWrapper[GeneralManagerContext],
    target_department: str,
    summary_md: str,
) -> dict:
    """Write a durable General Manager handoff summary.

    Args:
        target_department: Department that should receive the handoff.
        summary_md: Markdown handoff content.

    Returns:
        Relative handoff artifact path and target department.
    """

    if target_department not in {"requirements", "research", "strategy", "engineering", "evaluation", "reporting"}:
        raise ValueError(f"unsupported target department: {target_department}")
    root = Path(ctx.context.run_dir)
    target = root / "departments" / "general_manager" / "outbox" / f"handoff_to_{target_department}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(summary_md, encoding="utf-8")
    return {"target_department": target_department, "path": str(target.relative_to(root))}


def _require_relative_artifact_path(path: str) -> None:
    """Reject absolute paths or parent traversal for artifact reads."""

    candidate = Path(path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"unsafe artifact path: {path}")


__all__ = [
    "list_general_manager_artifacts",
    "read_general_manager_agent_lessons",
    "read_general_manager_artifact_excerpt",
    "read_general_manager_run_settings",
    "read_general_manager_task_context",
    "write_general_manager_handoff",
]


# End of file: SDK function tools for General Manager Agents and review lessons.
