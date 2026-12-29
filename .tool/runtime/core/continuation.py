from __future__ import annotations

import json
from pathlib import Path

from project_tool.runtime.core.db import count_rows, latest_artifact_path
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.status import read_status
from project_tool.runtime.core.time import utc_now


def build_continuation_context(
    ctx: RunContext,
    feedback_file: str | Path | None = None,
    findings_file: str | Path | None = None,
    max_log_chars: int = 12000,
) -> dict:
    """Build a compact run-resume context for manager and planner stages.

    Args:
        ctx: Existing run context whose artifacts should be continued.
        feedback_file: Optional path to human feedback markdown, usually
            `temp_prompt.md`.
        findings_file: Optional path to workflow findings JSON.
        max_log_chars: Maximum characters kept from the tail of `agent.log`.

    Returns:
        A serializable dictionary summarizing prior run evidence and feedback.
    """

    status = read_status(ctx.status_path)
    settings = ctx.load_run_settings()
    latest_iteration = find_latest_iteration(ctx.run_dir)
    artifacts = _artifact_counts(ctx)
    feedback_path = _resolve_repo_path(ctx.repo_root, feedback_file or "temp_prompt.md")
    findings_path = _resolve_repo_path(ctx.repo_root, findings_file or ".review/workflow_findings.json")
    report_paths = [
        "artifacts/reports/workflow_audit_report.md",
        "artifacts/reports/system_report.md",
        "artifacts/reports/final_report_draft.md",
        "artifacts/reviews/review_v1.md",
        "departments/general_manager/outbox/general_manager_handoff.md",
    ]
    return {
        "schema_version": "continuation-context-v1",
        "built_at": utc_now(),
        "run_id": ctx.run_id,
        "status": status,
        "run_settings": settings,
        "task_summary": _task_summary(ctx),
        "human_feedback": {
            "path": str(feedback_path.relative_to(ctx.repo_root)) if _is_relative_to(feedback_path, ctx.repo_root) else str(feedback_path),
            "text": _read_text(feedback_path, ""),
        },
        "workflow_findings": _open_workflow_findings(findings_path),
        "latest_iteration": latest_iteration,
        "latest_iteration_metrics": _read_json(
            ctx.run_dir / f"artifacts/experiments/iter_{latest_iteration:03d}/metrics.json",
            {},
        )
        if latest_iteration
        else {},
        "latest_strategy_revision": _read_json(
            ctx.run_dir / f"artifacts/planning/strategy_revision_iter_{latest_iteration:03d}.json",
            {},
        )
        if latest_iteration
        else {},
        "final_metrics": _read_json(ctx.run_dir / "artifacts/evaluation/final_metrics.json", {}),
        "submission_manifest": _read_json(ctx.run_dir / "artifacts/submission/package_manifest.json", {}),
        "important_artifact_excerpts": {
            path: _read_text(ctx.run_dir / path, "")[:5000]
            for path in report_paths
            if (ctx.run_dir / path).exists()
        },
        "artifact_counts": artifacts,
        "latest_report": latest_artifact_path(ctx.db_path, "report") if ctx.db_path.exists() else None,
        "agent_log_tail": _tail_text(ctx.agent_log_path, max_log_chars),
        "continuation_intent": (
            "Resume from existing run artifacts, use human feedback and open "
            "workflow findings to make a revised plan, then continue with new "
            "iteration artifacts instead of overwriting prior work."
        ),
    }


def find_latest_iteration(run_dir: Path) -> int:
    """Find the highest numbered experiment iteration in a run directory.

    Args:
        run_dir: Existing run directory.

    Returns:
        Latest iteration number, or 0 when no iteration artifacts exist.
    """

    experiments = run_dir / "artifacts" / "experiments"
    if not experiments.exists():
        return 0
    latest = 0
    for path in experiments.glob("iter_*"):
        suffix = path.name.removeprefix("iter_")
        if suffix.isdigit():
            latest = max(latest, int(suffix))
    return latest


def find_latest_completed_iteration(run_dir: Path) -> int:
    """Find the highest iteration whose workflow review completed.

    Args:
        run_dir: Existing run directory.

    Returns:
        Highest iteration with an `iteration_report.md`, or 0 when no
        completed iteration artifacts exist.
    """

    experiments = run_dir / "artifacts" / "experiments"
    if not experiments.exists():
        return 0
    latest = 0
    for path in experiments.glob("iter_*"):
        suffix = path.name.removeprefix("iter_")
        if suffix.isdigit() and (path / "iteration_report.md").exists():
            latest = max(latest, int(suffix))
    return latest


def find_incomplete_iteration(run_dir: Path) -> int | None:
    """Find the earliest interrupted iteration that should be resumed.

    Args:
        run_dir: Existing run directory.

    Returns:
        Iteration number when an iteration has started but lacks its final
        `iteration_report.md`, otherwise None.
    """

    experiments = run_dir / "artifacts" / "experiments"
    if not experiments.exists():
        return None
    latest_completed = find_latest_completed_iteration(run_dir)
    candidates: list[int] = []
    for path in experiments.glob("iter_*"):
        suffix = path.name.removeprefix("iter_")
        if not suffix.isdigit() or (path / "iteration_report.md").exists():
            continue
        iteration = int(suffix)
        if iteration > latest_completed and _iteration_has_resume_artifacts(path):
            candidates.append(iteration)
    return min(candidates) if candidates else None


def _iteration_has_resume_artifacts(iteration_dir: Path) -> bool:
    """Return whether an iteration directory contains started-stage artifacts.

    Args:
        iteration_dir: Path such as `artifacts/experiments/iter_016`.

    Returns:
        True when the directory contains artifacts that indicate the iteration
        started and should be completed rather than skipped.
    """

    if (iteration_dir / "structure_manifest.json").exists():
        return True
    if (iteration_dir / "metrics.json").exists():
        return True
    if (iteration_dir / "boltz_sampling_schedule.json").exists():
        return True
    if (iteration_dir / "structure_generation_blocker.json").exists():
        return True
    structures_dir = iteration_dir / "structures"
    return structures_dir.exists() and any(structures_dir.glob("*/*_pred.cif"))


def next_continuation_index(run_dir: Path) -> int:
    """Return the next continuation request index for a run.

    Args:
        run_dir: Existing run directory.

    Returns:
        One-based continuation request number.
    """

    root = run_dir / "artifacts" / "orchestration"
    if not root.exists():
        return 1
    latest = 0
    for path in root.glob("continuation_request_*.json"):
        suffix = path.stem.removeprefix("continuation_request_")
        if suffix.isdigit():
            latest = max(latest, int(suffix))
    return latest + 1


def current_continuation_label(ctx: RunContext) -> str | None:
    """Return the current continuation label from run settings.

    Args:
        ctx: Active run context.

    Returns:
        A label such as `continuation_001`, or None for ordinary runs.
    """

    settings = ctx.load_run_settings()
    label = settings.get("continuation_label")
    return str(label) if label else None


def continuation_relative_path(ctx: RunContext, relative_path: str) -> str:
    """Route continuation artifacts under a versioned continuation directory.

    Args:
        ctx: Active run context.
        relative_path: Normal run-relative artifact path.

    Returns:
        Original path for ordinary runs, or a continuation-scoped path for
        resumed planning/report/review artifacts.
    """

    label = current_continuation_label(ctx)
    if not label:
        return relative_path
    path = Path(relative_path)
    if relative_path.startswith("artifacts/planning/"):
        return str(Path("artifacts/planning") / label / path.name)
    if relative_path.startswith("artifacts/orchestration/"):
        return str(Path("artifacts/orchestration") / label / path.name)
    if relative_path.startswith("artifacts/reviews/"):
        return str(Path("artifacts/reviews") / label / path.name)
    if relative_path.startswith("artifacts/reports/"):
        return str(Path("artifacts/reports") / label / path.name)
    if relative_path.startswith("departments/general_manager/outbox/"):
        return str(Path("departments/general_manager/outbox") / label / path.name)
    return relative_path


def _task_summary(ctx: RunContext) -> dict:
    """Read compact task metadata for continuation decisions.

    Args:
        ctx: Existing run context.

    Returns:
        Problem count and per-problem sequence/conformer metadata.
    """

    try:
        task = ctx.load_task_payload()
    except FileNotFoundError:
        return {"missing": "config/task.json"}
    problems = task.get("problems", [])
    return {
        "problem_count": len(problems),
        "competition_md": task.get("competition_md"),
        "problems": [
            {
                "problem_id": item.get("problem_id"),
                "name": item.get("name"),
                "sequence_length": len(item.get("sequence", "")),
                "reference_conformer_count": item.get("conformer_count"),
            }
            for item in problems
        ],
    }


def _artifact_counts(ctx: RunContext) -> dict:
    """Count durable artifacts and messages for a run.

    Args:
        ctx: Existing run context.

    Returns:
        Counts for database-backed run tables when available.
    """

    if not ctx.db_path.exists():
        return {}
    return {
        "artifacts": count_rows(ctx.db_path, "artifacts"),
        "agent_messages": count_rows(ctx.db_path, "agent_messages"),
        "decisions": count_rows(ctx.db_path, "decisions"),
    }


def _open_workflow_findings(path: Path) -> dict:
    """Read open workflow findings from a findings JSON file.

    Args:
        path: Workflow findings JSON path.

    Returns:
        Payload with only open entries retained.
    """

    payload = _read_json(path, {"entries": []})
    entries = [entry for entry in payload.get("entries", []) if entry.get("status") == "open"]
    return {
        "path": str(path),
        "schema_version": payload.get("schema_version"),
        "updated_at": payload.get("updated_at"),
        "open_entries": entries,
    }


def _resolve_repo_path(repo_root: Path, value: str | Path) -> Path:
    """Resolve a user-supplied path relative to the repository root.

    Args:
        repo_root: Workspace root.
        value: Absolute or repository-relative path.

    Returns:
        Resolved path.
    """

    path = Path(value)
    return path if path.is_absolute() else repo_root / path


def _read_json(path: Path, default: dict) -> dict:
    """Read JSON from disk with a fallback default.

    Args:
        path: JSON file path.
        default: Value returned when the file is missing or invalid.

    Returns:
        Parsed JSON dictionary or the supplied default.
    """

    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _read_text(path: Path, default: str) -> str:
    """Read text from disk with a fallback default.

    Args:
        path: Text file path.
        default: Value returned when the file is missing.

    Returns:
        File contents or the supplied default.
    """

    if not path.exists():
        return default
    return path.read_text(encoding="utf-8", errors="replace")


def _tail_text(path: Path, max_chars: int) -> str:
    """Read the tail of a text file.

    Args:
        path: Text file path.
        max_chars: Maximum characters to return.

    Returns:
        Tail text, or an empty string when the file is missing.
    """

    text = _read_text(path, "")
    return text[-max(0, max_chars) :]


def _is_relative_to(path: Path, root: Path) -> bool:
    """Check whether a path is contained by a root path.

    Args:
        path: Candidate path.
        root: Parent root path.

    Returns:
        True when `path` is inside `root`.
    """

    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


# End of file: continuation helpers for resuming existing research runs.
