from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agents.workflow_audit_agent import WorkflowAuditAgent
from src.core.db import count_rows, latest_artifact_path
from src.core.run_context import RunContext
from src.core.status import update_status


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id)
    ctx.ensure_layout()
    result = WorkflowAuditAgent().execute(ctx)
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
    parser = argparse.ArgumentParser(description="Generate a workflow audit report for an existing run.")
    parser.add_argument("--run-id", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

