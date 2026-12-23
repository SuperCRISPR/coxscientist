from __future__ import annotations

import json
from pathlib import Path

from src.core.artifact_io import write_artifact
from src.core.db import count_rows
from src.core.messages import append_agent_message
from src.core.run_context import RunContext


def make_ctx(tmp_path: Path) -> RunContext:
    ctx = RunContext(run_id="test001", repo_root=tmp_path)
    ctx.bootstrap(Path.cwd() / "Competition_topic/demo", Path.cwd() / "Competition_topic/competition.md")
    return ctx


def test_run_context_bootstrap_creates_layout(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    assert ctx.db_path.exists()
    assert (ctx.config_dir / "task.json").exists()
    assert ctx.messages_path.parent.exists()
    assert ctx.agent_log_path.parent.exists()
    payload = json.loads((ctx.config_dir / "task.json").read_text(encoding="utf-8"))
    assert len(payload["problems"]) == 3


def test_artifact_and_message_are_registered(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    record = write_artifact(ctx, "test", "artifacts/planning/test.md", "hello", "TestAgent")
    assert (ctx.run_dir / record.path).read_text(encoding="utf-8") == "hello"
    assert len(record.sha256) == 64
    append_agent_message(ctx, "A", "B", "test", [record.path], "succeeded", "ok")
    assert count_rows(ctx.db_path, "artifacts") == 1
    assert count_rows(ctx.db_path, "agent_messages") == 1
    assert ctx.messages_path.read_text(encoding="utf-8").strip()

