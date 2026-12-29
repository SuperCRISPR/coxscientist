from __future__ import annotations

from project_agents.reporting.context import ReportingContext
from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_tool.agent_tools import list_artifacts as _list_artifacts
from project_tool.agent_tools import read_artifact_excerpt as _read_artifact_excerpt


@sdk_function_tool
def list_reporting_artifacts(ctx: RunContextWrapper[ReportingContext], limit: int = 120) -> list[str]:
    """List bounded artifacts relevant to final reporting and submission audit."""

    paths = _list_artifacts(ctx.context.run_dir, limit=max(1, limit))
    prefixes = [
        "artifacts/reports/",
        "artifacts/submission/",
        "artifacts/reviews/",
        "artifacts/planning/",
        "artifacts/evaluation/",
        "artifacts/physical_labels/",
        "config/",
        "messages/",
        "logs/",
    ]
    return [path for path in paths if any(path.startswith(prefix) for prefix in prefixes)]


@sdk_function_tool
def read_reporting_artifact_excerpt(
    ctx: RunContextWrapper[ReportingContext],
    artifact_path: str,
    max_chars: int = 10000,
) -> str:
    """Read a bounded excerpt from a reporting or audit artifact."""

    prefixes = [
        "artifacts/reports/",
        "artifacts/submission/",
        "artifacts/reviews/",
        "artifacts/planning/",
        "artifacts/evaluation/",
        "artifacts/physical_labels/",
        "config/",
        "messages/",
        "logs/",
    ]
    _require_allowed_prefix(artifact_path, prefixes)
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
        raise ValueError(f"reporting tool cannot read artifact outside allowed prefixes: {path}")


__all__ = [
    "list_reporting_artifacts",
    "read_reporting_artifact_excerpt",
]


# End of file: SDK function tools for reporting department Agents.
