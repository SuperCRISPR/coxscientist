from __future__ import annotations

from project_agents.engineering.context import EngineeringContext
from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_tool.agent_tools import build_md_protocol_bundle as _build_md_protocol_bundle
from project_tool.agent_tools import list_artifacts as _list_artifacts
from project_tool.agent_tools import read_artifact_excerpt as _read_artifact_excerpt
from project_tool.agent_tools import read_run_settings as _read_run_settings
from project_tool.agent_tools import run_gromacs_query_batch as _run_gromacs_query_batch


@sdk_function_tool
def read_engineering_run_settings(ctx: RunContextWrapper[EngineeringContext]) -> dict:
    """Read compact run settings for structure and MD engineering decisions."""

    return _read_run_settings(ctx.context.run_dir)


@sdk_function_tool
def list_engineering_artifacts(ctx: RunContextWrapper[EngineeringContext], limit: int = 100) -> list[str]:
    """List bounded artifacts relevant to structure and MD engineering."""

    paths = _list_artifacts(ctx.context.run_dir, limit=max(1, limit))
    prefixes = [
        "artifacts/structures/",
        "artifacts/experiments/",
        "artifacts/active_learning/",
        "artifacts/md/",
        "artifacts/evaluation/",
    ]
    return [path for path in paths if any(path.startswith(prefix) for prefix in prefixes)]


@sdk_function_tool
def read_engineering_artifact_excerpt(
    ctx: RunContextWrapper[EngineeringContext],
    artifact_path: str,
    max_chars: int = 8000,
) -> str:
    """Read a bounded excerpt from an engineering artifact."""

    prefixes = [
        "artifacts/structures/",
        "artifacts/experiments/",
        "artifacts/active_learning/",
        "artifacts/md/",
        "artifacts/evaluation/",
    ]
    _require_allowed_prefix(artifact_path, prefixes)
    return _read_artifact_excerpt(ctx.context.run_dir, artifact_path, max_chars=max(1, max_chars))


@sdk_function_tool
def build_engineering_md_protocol_bundle(
    ctx: RunContextWrapper[EngineeringContext],
    iteration: int,
    query_batch: dict,
) -> dict:
    """Build audited GROMACS protocol files for the selected MD query batch."""

    settings = _read_run_settings(ctx.context.run_dir)
    return _build_md_protocol_bundle(ctx.context.run_dir, iteration, query_batch, settings)


@sdk_function_tool
def run_engineering_gromacs_query_batch(
    ctx: RunContextWrapper[EngineeringContext],
    iteration: int,
    protocol_bundle: dict,
) -> dict:
    """Run audited GROMACS jobs for a prepared protocol bundle."""

    settings = _read_run_settings(ctx.context.run_dir)
    return _run_gromacs_query_batch(ctx.context.run_dir, iteration, protocol_bundle, settings)


def _require_allowed_prefix(path: str, prefixes: list[str]) -> None:
    """Reject artifact reads outside department-relevant prefixes.

    Inputs:
        path: Relative artifact path requested by the Agent.
        prefixes: Allowed relative prefixes.
    Outputs:
        None. Raises ValueError when path is outside the allowed prefixes.
    """

    if not any(path.startswith(prefix) for prefix in prefixes):
        raise ValueError(f"engineering tool cannot read artifact outside allowed prefixes: {path}")


__all__ = [
    "build_engineering_md_protocol_bundle",
    "list_engineering_artifacts",
    "read_engineering_artifact_excerpt",
    "read_engineering_run_settings",
    "run_engineering_gromacs_query_batch",
]


# End of file: SDK function tools for engineering department Agents.
