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

from project_tool.runtime.core.artifact_io import register_artifact
from project_tool.runtime.core.db import count_rows, latest_artifact_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.status import update_status
from project_tool.submission.package import package_submission


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id)
    ctx.ensure_layout()
    output_path = package_submission(ctx.run_dir, dry_run=args.dry_run)
    relative = output_path.relative_to(ctx.run_dir)
    register_artifact(
        ctx,
        "submission.package",
        str(relative),
        "SubmissionPackager",
    )
    update_status(
        ctx.status_path,
        submission_package=str(relative),
        artifact_count=count_rows(ctx.db_path, "artifacts"),
        latest_report=latest_artifact_path(ctx.db_path, "report"),
    )
    print(f"submission package: {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Package generated structures and agent.log into output.zip.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: packages generated run artifacts through the workspace `.venv`.
