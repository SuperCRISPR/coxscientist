from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

from project_agents.schemas.agent_message import AgentMessage
from project_agents.schemas.artifacts import ArtifactRecord
from project_tool.runtime.core.time import utc_now


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  task_path TEXT,
  competition_md_path TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
  artifact_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  artifact_type TEXT NOT NULL,
  path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  producer_agent TEXT NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS agent_messages (
  message_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  from_agent TEXT NOT NULL,
  to_agent TEXT NOT NULL,
  artifact_type TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS decisions (
  decision_id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  title TEXT NOT NULL,
  decision_md_path TEXT NOT NULL,
  based_on TEXT,
  created_at TEXT NOT NULL,
  FOREIGN KEY(run_id) REFERENCES runs(run_id)
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def upsert_run(
    db_path: Path,
    run_id: str,
    status: str,
    task_path: str | None,
    competition_md_path: str | None,
    now: str,
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (run_id, status, task_path, competition_md_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
              status = excluded.status,
              task_path = COALESCE(excluded.task_path, runs.task_path),
              competition_md_path = COALESCE(excluded.competition_md_path, runs.competition_md_path),
              updated_at = excluded.updated_at
            """,
            (run_id, status, task_path, competition_md_path, now, now),
        )


def update_run_status(db_path: Path, run_id: str, status: str, now: str) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
            (status, now, run_id),
        )


def insert_artifact(db_path: Path, record: ArtifactRecord) -> None:
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO artifacts
              (artifact_id, run_id, artifact_type, path, sha256, producer_agent, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.artifact_id,
                record.run_id,
                record.artifact_type,
                record.path,
                record.sha256,
                record.producer_agent,
                record.created_at,
            ),
        )


def insert_agent_message(db_path: Path, message: AgentMessage) -> None:
    payload = json.dumps(message.to_dict(), ensure_ascii=False, sort_keys=True)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO agent_messages
              (message_id, run_id, from_agent, to_agent, artifact_type, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message.message_id,
                message.run_id,
                message.from_agent,
                message.to_agent,
                message.artifact_type,
                payload,
                message.created_at,
            ),
        )


def insert_decision(
    db_path: Path,
    run_id: str,
    title: str,
    decision_md_path: str,
    based_on: list[str] | None = None,
) -> str:
    decision_id = f"decision_{uuid.uuid4().hex}"
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO decisions
              (decision_id, run_id, title, decision_md_path, based_on, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                run_id,
                title,
                decision_md_path,
                json.dumps(based_on or [], ensure_ascii=False),
                utc_now(),
            ),
        )
    return decision_id


def count_rows(db_path: Path, table: str) -> int:
    if table not in {"runs", "artifacts", "agent_messages", "decisions"}:
        raise ValueError(f"unsupported table: {table}")
    with connect(db_path) as conn:
        row = conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()
    return int(row["count"])


def latest_artifact_path(db_path: Path, artifact_type_prefix: str | None = None) -> str | None:
    where = ""
    params: tuple[str, ...] = ()
    if artifact_type_prefix:
        where = "WHERE artifact_type LIKE ?"
        params = (f"{artifact_type_prefix}%",)
    with connect(db_path) as conn:
        row = conn.execute(
            f"SELECT path FROM artifacts {where} ORDER BY created_at DESC LIMIT 1",
            params,
        ).fetchone()
    return None if row is None else str(row["path"])
