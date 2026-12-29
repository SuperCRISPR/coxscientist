from __future__ import annotations

from project_agents.requirements.context import RequirementsContext
from project_agents.sdk import RunContextWrapper, sdk_function_tool
from project_tool.agent_tools import read_task_context as _read_task_context
from project_tool.agent_tools import write_requirement_outputs as _write_requirement_outputs


@sdk_function_tool
def read_requirements_task_context(ctx: RunContextWrapper[RequirementsContext]) -> dict:
    """Read compact task metadata for requirements analysis."""

    return _read_task_context(ctx.context.run_dir)


@sdk_function_tool
def write_requirements_artifacts(
    ctx: RunContextWrapper[RequirementsContext],
    constraints_md: str,
    checklist_md: str,
    policy_md: str,
) -> dict:
    """Write constraints, submission checklist, and forbidden-data policy artifacts."""

    return _write_requirement_outputs(ctx.context.run_dir, constraints_md, checklist_md, policy_md)


@sdk_function_tool
def validate_forbidden_data_policy(ctx: RunContextWrapper[RequirementsContext], policy_md: str) -> dict:
    """Validate that the forbidden-data policy names required competition exclusions."""

    required_terms = ["MD trajectories", "crystal structures", "NMR ensembles"]
    missing = [term for term in required_terms if term not in policy_md]
    return {
        "valid": not missing,
        "missing_terms": missing,
        "run_id": ctx.context.run_id,
    }


__all__ = [
    "read_requirements_task_context",
    "validate_forbidden_data_policy",
    "write_requirements_artifacts",
]


# End of file: SDK function tools for requirements department Agents.
