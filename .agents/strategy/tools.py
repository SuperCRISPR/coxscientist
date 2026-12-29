from __future__ import annotations

from typing import Optional

from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_agents.strategy.context import StrategyContext
from project_tool.agent_tools import build_active_learning_batch as _build_active_learning_batch
from project_tool.agent_tools import list_artifacts as _list_artifacts
from project_tool.agent_tools import read_artifact_excerpt as _read_artifact_excerpt
from project_tool.agent_tools import read_run_settings as _read_run_settings
from project_tool.agent_tools import read_task_context as _read_task_context


@sdk_function_tool
def read_strategy_task_context(ctx: RunContextWrapper[StrategyContext]) -> dict:
    """Read compact task metadata for method and lifecycle planning."""

    return _read_task_context(ctx.context.run_dir)


@sdk_function_tool
def read_strategy_run_settings(ctx: RunContextWrapper[StrategyContext]) -> dict:
    """Read compact run settings for strategy decisions."""

    return _read_run_settings(ctx.context.run_dir)


@sdk_function_tool
def list_strategy_artifacts(ctx: RunContextWrapper[StrategyContext], limit: int = 100) -> list[str]:
    """List bounded artifacts relevant to strategy and active learning."""

    paths = _list_artifacts(ctx.context.run_dir, limit=max(1, limit))
    prefixes = [
        "config/",
        "artifacts/literature/",
        "artifacts/methods/",
        "artifacts/planning/",
        "artifacts/evaluation/",
        "artifacts/physical_labels/",
        "artifacts/active_learning/",
    ]
    return [path for path in paths if any(path.startswith(prefix) for prefix in prefixes)]


@sdk_function_tool
def read_strategy_artifact_excerpt(
    ctx: RunContextWrapper[StrategyContext],
    artifact_path: str,
    max_chars: int = 8000,
) -> str:
    """Read a bounded excerpt from a strategy-relevant artifact."""

    prefixes = [
        "config/",
        "artifacts/literature/",
        "artifacts/methods/",
        "artifacts/planning/",
        "artifacts/evaluation/",
        "artifacts/physical_labels/",
        "artifacts/active_learning/",
    ]
    _require_allowed_prefix(artifact_path, prefixes)
    return _read_artifact_excerpt(ctx.context.run_dir, artifact_path, max_chars=max(1, max_chars))


@sdk_function_tool
def build_strategy_active_learning_batch(
    ctx: RunContextWrapper[StrategyContext],
    iteration: Optional[int] = None,
) -> dict:
    """Build a compact MD query batch for active-learning selection."""

    settings = _read_run_settings(ctx.context.run_dir)
    selected_iteration = int(iteration or ctx.context.current_iteration or settings.get("current_iteration", 1))
    return _build_active_learning_batch(ctx.context.run_dir, selected_iteration, settings)


def _require_allowed_prefix(path: str, prefixes: list[str]) -> None:
    """Reject artifact reads outside department-relevant prefixes.

    Inputs:
        path: Relative artifact path requested by the Agent.
        prefixes: Allowed relative prefixes.
    Outputs:
        None. Raises ValueError when path is outside the allowed prefixes.
    """

    if not any(path.startswith(prefix) for prefix in prefixes):
        raise ValueError(f"strategy tool cannot read artifact outside allowed prefixes: {path}")


__all__ = [
    "build_strategy_active_learning_batch",
    "list_strategy_artifacts",
    "read_strategy_artifact_excerpt",
    "read_strategy_run_settings",
    "read_strategy_task_context",
]


# End of file: SDK function tools for strategy department Agents.
