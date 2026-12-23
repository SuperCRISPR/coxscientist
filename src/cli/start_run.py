from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.cli.common import PIPELINES, build_agent, build_llm_runtime
from src.core.db import count_rows, latest_artifact_path, update_run_status
from src.core.run_context import RunContext
from src.core.status import update_status
from src.core.time import utc_now


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id)
    ctx.bootstrap(Path(args.task_dir), Path(args.competition_md))
    ctx.write_run_settings(
        {
            "generator_backend": getattr(args, "generator_backend", "baseline"),
            "iterations": int(getattr(args, "iterations", 1)),
            "current_iteration": 1,
            "seed": int(getattr(args, "seed", 1000)),
            "diversification_strength": float(getattr(args, "diversification_strength", 1.0)),
            "esmfold_command": getattr(args, "esmfold_command", None),
            "afdb_accession_map_path": getattr(args, "afdb_accession_map", None),
            "afdb_cache_dir": getattr(args, "afdb_cache_dir", ".cache/afdb"),
            "afdb_timeout_seconds": int(getattr(args, "afdb_timeout_seconds", 30)),
            "literature_timeout_seconds": int(getattr(args, "literature_timeout_seconds", 20)),
            "literature_limit_per_source": int(getattr(args, "literature_limit_per_source", 5)),
            "literature_rank_limit": int(getattr(args, "literature_rank_limit", 12)),
        }
    )
    llm_runtime = build_llm_runtime(args)
    pipeline = getattr(args, "pipeline", "planning")

    try:
        final_status = "succeeded"
        last_llm_error = None
        if pipeline == "real_research_v1":
            final_status, last_llm_error = _run_real_research_v1(ctx, llm_runtime)
        else:
            for agent_name in PIPELINES[pipeline]:
                result = build_agent(agent_name, llm_runtime=llm_runtime).execute(ctx)
                llm_meta = result.metadata.get("llm", {})
                if llm_meta.get("fallback_reason") and llm_meta.get("fallback_reason") != "llm_mode_off":
                    last_llm_error = llm_meta["fallback_reason"]
                if result.status != "succeeded":
                    final_status = result.status
        update_status(
            ctx.status_path,
            status=final_status,
            current_stage="complete",
            pipeline=pipeline,
            artifact_count=count_rows(ctx.db_path, "artifacts"),
            message_count=count_rows(ctx.db_path, "agent_messages"),
            latest_report=latest_artifact_path(ctx.db_path, "report"),
            llm_mode=llm_runtime.settings.mode,
            model=llm_runtime.settings.model,
            last_llm_error=last_llm_error,
        )
        update_run_status(ctx.db_path, ctx.run_id, final_status, utc_now())
    except Exception as exc:
        update_status(
            ctx.status_path,
            status="failed",
            latest_error=str(exc),
            llm_mode=llm_runtime.settings.mode,
            model=llm_runtime.settings.model,
            last_llm_error=str(exc),
        )
        update_run_status(ctx.db_path, ctx.run_id, "failed", utc_now())
        raise
    print(f"run completed: {ctx.run_dir}")
    return 0


def _run_agent(ctx: RunContext, llm_runtime, agent_name: str) -> tuple[str, str | None]:
    result = build_agent(agent_name, llm_runtime=llm_runtime).execute(ctx)
    llm_meta = result.metadata.get("llm", {})
    llm_error = None
    if llm_meta.get("fallback_reason") and llm_meta.get("fallback_reason") != "llm_mode_off":
        llm_error = llm_meta["fallback_reason"]
    return result.status, llm_error


def _run_real_research_v1(ctx: RunContext, llm_runtime) -> tuple[str, str | None]:
    final_status = "succeeded"
    last_llm_error = None
    pre_agents = [
        "RequirementAgent",
        "LiteratureSearchAgent",
        "PaperReaderAgent",
        "MethodSelectorAgent",
        "PlannerAgent",
        "CodingTaskAgent",
    ]
    post_agents = [
        "ReviewerAgent",
        "ReportWriterAgent",
        "WorkflowAuditAgent",
    ]
    for agent_name in pre_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status

    settings = ctx.load_run_settings()
    iterations = max(1, min(3, int(settings.get("iterations", 1))))
    for iteration in range(1, iterations + 1):
        ctx.update_run_settings(current_iteration=iteration, iterations=iterations)
        for agent_name in ["StructureGeneratorAgent", "EvaluatorAgent", "IterationAgent"]:
            status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
            last_llm_error = llm_error or last_llm_error
            if status != "succeeded":
                final_status = status

    for agent_name in post_agents:
        status, llm_error = _run_agent(ctx, llm_runtime, agent_name)
        last_llm_error = llm_error or last_llm_error
        if status != "succeeded":
            final_status = status
    return final_status, last_llm_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Start a local multi-agent research run.")
    parser.add_argument("--task-dir", required=True)
    parser.add_argument("--competition-md", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--llm-mode", choices=["off", "optional", "required"], default="optional")
    parser.add_argument("--model", default=None)
    parser.add_argument("--disable-tracing", action="store_true")
    parser.add_argument("--pipeline", choices=sorted(PIPELINES), default="planning")
    parser.add_argument("--generator-backend", choices=["baseline", "esmfold", "afdb"], default="baseline")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--diversification-strength", type=float, default=1.0)
    parser.add_argument("--esmfold-command", default=None)
    parser.add_argument("--afdb-accession-map", default=None)
    parser.add_argument("--afdb-cache-dir", default=".cache/afdb")
    parser.add_argument("--afdb-timeout-seconds", type=int, default=30)
    parser.add_argument("--literature-timeout-seconds", type=int, default=20)
    parser.add_argument("--literature-limit-per-source", type=int, default=5)
    parser.add_argument("--literature-rank-limit", type=int, default=12)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
