from __future__ import annotations

from pathlib import Path

from project_tool.runtime.core.time import utc_now


def append_agent_log(log_path: Path, agent_name: str, event: str, summary: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{utc_now()}] [{agent_name}] {event}: {summary}\n"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line)

