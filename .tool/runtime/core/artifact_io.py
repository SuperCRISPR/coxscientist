from __future__ import annotations

from pathlib import Path
import hashlib
import uuid

from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.db import insert_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.time import utc_now
from project_agents.schemas.artifacts import ArtifactRecord


def _safe_target(run_dir: Path, relative_path: str) -> Path:
    target = (run_dir / relative_path).resolve()
    root = run_dir.resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"artifact path escapes run directory: {relative_path}")
    return target


def write_artifact(
    ctx: RunContext,
    artifact_type: str,
    relative_path: str,
    content: str,
    producer_agent: str,
) -> ArtifactRecord:
    target = _safe_target(ctx.run_dir, relative_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    record = ArtifactRecord(
        artifact_id=f"artifact_{uuid.uuid4().hex}",
        run_id=ctx.run_id,
        artifact_type=artifact_type,
        path=str(target.relative_to(ctx.run_dir)),
        sha256=digest,
        producer_agent=producer_agent,
        created_at=utc_now(),
    )
    insert_artifact(ctx.db_path, record)
    append_agent_log(
        ctx.agent_log_path,
        producer_agent,
        "artifact_written",
        f"{record.path} type={artifact_type} sha256={digest[:12]}",
    )
    return record


def register_artifact(
    ctx: RunContext,
    artifact_type: str,
    relative_path: str,
    producer_agent: str,
) -> ArtifactRecord:
    target = _safe_target(ctx.run_dir, relative_path)
    if not target.exists():
        raise FileNotFoundError(f"artifact does not exist: {target}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    record = ArtifactRecord(
        artifact_id=f"artifact_{uuid.uuid4().hex}",
        run_id=ctx.run_id,
        artifact_type=artifact_type,
        path=str(target.relative_to(ctx.run_dir)),
        sha256=digest,
        producer_agent=producer_agent,
        created_at=utc_now(),
    )
    insert_artifact(ctx.db_path, record)
    append_agent_log(
        ctx.agent_log_path,
        producer_agent,
        "artifact_registered",
        f"{record.path} type={artifact_type} sha256={digest[:12]}",
    )
    return record
