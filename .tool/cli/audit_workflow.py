from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / ".tool"))
    sys.path.insert(0, str(repo_root))
    from venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
    from agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded
else:
    repo_root = Path(__file__).resolve().parents[2]
    from project_tool.venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
    from project_tool.agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded

ensure_project_tool_loaded()
ensure_project_agents_loaded()

from project_tool.runtime.core.db import count_rows, latest_artifact_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.status import update_status

from project_tool.workflow.stages.workflow_audit_stage import WorkflowAuditStage  # noqa: E402


def run(args: argparse.Namespace) -> int:
    """Generate an audit report for an existing run."""
    ctx = RunContext.from_cwd(args.run_id)
    ctx.ensure_layout()
    result = WorkflowAuditStage().execute(ctx)
    update_status(
        ctx.status_path,
        status=result.status,
        current_stage="WorkflowAuditAgent",
        artifact_count=count_rows(ctx.db_path, "artifacts"),
        message_count=count_rows(ctx.db_path, "agent_messages"),
        latest_report=latest_artifact_path(ctx.db_path, "report"),
    )
    print(result.created_artifacts[0])
    return 0


def main() -> int:
    """Parse CLI arguments and run workflow audit generation."""
    parser = argparse.ArgumentParser(description="Generate a workflow audit report for an existing run.")
    parser.add_argument("--run-id", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: generates workflow audit reports for existing `.venv`-managed runs.
