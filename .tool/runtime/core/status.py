from __future__ import annotations

import json
from pathlib import Path

from project_tool.runtime.core.time import utc_now


def read_status(status_path: Path) -> dict:
    if not status_path.exists():
        return {}
    return json.loads(status_path.read_text(encoding="utf-8"))


def write_status(status_path: Path, payload: dict) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["updated_at"] = utc_now()
    status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def update_status(status_path: Path, **updates: object) -> dict:
    payload = read_status(status_path)
    payload.update(updates)
    write_status(status_path, payload)
    return payload

