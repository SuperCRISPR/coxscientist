from __future__ import annotations

import argparse
import json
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
from project_tool.runtime.core.status import read_status


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id)
    status = read_status(ctx.status_path)
    if ctx.db_path.exists():
        status["artifact_count"] = count_rows(ctx.db_path, "artifacts")
        status["message_count"] = count_rows(ctx.db_path, "agent_messages")
        status["decision_count"] = count_rows(ctx.db_path, "decisions")
        status["latest_report"] = latest_artifact_path(ctx.db_path, "report")
    print(json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Print research run status.")
    parser.add_argument("--run-id", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: prints status for existing `.venv`-managed research runs.
