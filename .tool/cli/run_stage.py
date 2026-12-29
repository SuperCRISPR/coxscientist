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

from project_tool.cli.common import build_agent, build_llm_runtime
from project_tool.runtime.core.db import count_rows, latest_artifact_path, update_run_status
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.status import update_status
from project_tool.runtime.core.time import utc_now


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id)
    ctx.ensure_layout()
    if getattr(args, "generator_backend", None):
        ctx.update_run_settings(generator_backend=args.generator_backend)
    llm_runtime = build_llm_runtime(args)
    result = build_agent(args.agent, llm_runtime=llm_runtime).execute(ctx)
    llm_meta = result.metadata.get("llm", {})
    update_status(
        ctx.status_path,
        status=result.status,
        current_stage=args.agent,
        artifact_count=count_rows(ctx.db_path, "artifacts"),
        message_count=count_rows(ctx.db_path, "agent_messages"),
        latest_report=latest_artifact_path(ctx.db_path, "report"),
        llm_mode=llm_runtime.settings.mode,
        model=llm_runtime.settings.model,
        last_llm_error=llm_meta.get("fallback_reason"),
    )
    update_run_status(ctx.db_path, ctx.run_id, result.status, utc_now())
    print(f"{args.agent}: {result.status} - {result.summary}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Agent stage for an existing run.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--llm-mode", choices=["off", "optional", "required"], default="optional")
    parser.add_argument("--model", default=None)
    parser.add_argument("--disable-tracing", action="store_true")
    parser.add_argument("--generator-backend", choices=["baseline", "esmfold", "afdb", "af3", "boltz"], default=None)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: runs one workflow stage for an existing `.venv`-managed run.
