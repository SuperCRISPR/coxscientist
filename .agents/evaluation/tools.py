from __future__ import annotations

from project_agents.evaluation.context import EvaluationContext
from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_tool.agent_tools import list_artifacts as _list_artifacts
from project_tool.agent_tools import read_artifact_excerpt as _read_artifact_excerpt
from project_tool.agent_tools import read_run_settings as _read_run_settings
from project_tool.agent_tools import summarize_md_outputs as _summarize_md_outputs
from project_tool.md.trajectory_schema import validate_trajectory_analysis_manifest


@sdk_function_tool
def read_evaluation_run_settings(ctx: RunContextWrapper[EvaluationContext]) -> dict:
    """Read compact run settings for evaluation decisions."""

    return _read_run_settings(ctx.context.run_dir)


@sdk_function_tool
def list_evaluation_artifacts(ctx: RunContextWrapper[EvaluationContext], limit: int = 100) -> list[str]:
    """List bounded artifacts relevant to evaluation and scientific review."""

    paths = _list_artifacts(ctx.context.run_dir, limit=max(1, limit))
    prefixes = [
        "artifacts/evaluation/",
        "artifacts/md/",
        "artifacts/trajectory_analysis/",
        "artifacts/physical_labels/",
        "artifacts/reviews/",
        "artifacts/planning/",
        "config/",
    ]
    return [path for path in paths if any(path.startswith(prefix) for prefix in prefixes)]


@sdk_function_tool
def read_evaluation_artifact_excerpt(
    ctx: RunContextWrapper[EvaluationContext],
    artifact_path: str,
    max_chars: int = 8000,
) -> str:
    """Read a bounded excerpt from an evaluation-relevant artifact."""

    prefixes = [
        "artifacts/evaluation/",
        "artifacts/md/",
        "artifacts/trajectory_analysis/",
        "artifacts/physical_labels/",
        "artifacts/reviews/",
        "artifacts/planning/",
        "config/",
    ]
    _require_allowed_prefix(artifact_path, prefixes)
    return _read_artifact_excerpt(ctx.context.run_dir, artifact_path, max_chars=max(1, max_chars))


@sdk_function_tool
def summarize_evaluation_md_outputs(
    ctx: RunContextWrapper[EvaluationContext],
    iteration: int,
    md_run_summary: dict,
    protocol_bundle: dict,
) -> dict:
    """Analyze MD outputs and emit compact physical-label summaries."""

    settings = _read_run_settings(ctx.context.run_dir)
    return _summarize_md_outputs(ctx.context.run_dir, iteration, md_run_summary, protocol_bundle, settings)


@sdk_function_tool
def inspect_trajectory_analysis_contract(
    ctx: RunContextWrapper[EvaluationContext],
    iteration: int | None = None,
) -> dict:
    """Inspect the current trajectory-analysis manifest contract.

    Inputs:
        ctx: Evaluation Agent runtime context.
        iteration: Optional active-learning iteration. Defaults to context/settings.
    Outputs:
        Compact manifest summary, fallback policy, job counts, and validation result.
    """

    import json
    from pathlib import Path

    selected_iteration = int(iteration or ctx.context.current_iteration or ctx.context.settings.get("current_iteration", 1) or 1)
    path = Path(ctx.context.run_dir) / "artifacts" / "trajectory_analysis" / f"iter_{selected_iteration:03d}" / "trajectory_analysis_manifest.json"
    if not path.exists():
        return {
            "exists": False,
            "iteration": selected_iteration,
            "path": str(path.relative_to(Path(ctx.context.run_dir))),
            "validation": {"valid": False, "errors": ["missing_trajectory_analysis_manifest"], "warnings": []},
        }
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validation = validate_trajectory_analysis_manifest(manifest)
    return {
        "exists": True,
        "iteration": selected_iteration,
        "path": str(path.relative_to(Path(ctx.context.run_dir))),
        "analysis_status": manifest.get("analysis_status"),
        "job_status_counts": manifest.get("job_status_counts", {}),
        "fallback_policy": manifest.get("fallback_policy", {}),
        "blocker_count": len(manifest.get("blockers", [])),
        "blocker_classes": sorted({item.get("blocker_class") for item in manifest.get("blockers", []) if item.get("blocker_class")}),
        "artifact_contract": manifest.get("artifact_contract", {}),
        "validation": validation,
    }


def _require_allowed_prefix(path: str, prefixes: list[str]) -> None:
    """Reject artifact reads outside department-relevant prefixes.

    Inputs:
        path: Relative artifact path requested by the Agent.
        prefixes: Allowed relative prefixes.
    Outputs:
        None. Raises ValueError when path is outside the allowed prefixes.
    """

    if not any(path.startswith(prefix) for prefix in prefixes):
        raise ValueError(f"evaluation tool cannot read artifact outside allowed prefixes: {path}")


__all__ = [
    "list_evaluation_artifacts",
    "read_evaluation_artifact_excerpt",
    "read_evaluation_run_settings",
    "inspect_trajectory_analysis_contract",
    "summarize_evaluation_md_outputs",
]


# End of file: SDK function tools for evaluation department Agents.
