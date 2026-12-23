from __future__ import annotations

import json
import uuid

from src.core.db import insert_agent_message
from src.core.run_context import RunContext
from src.core.time import utc_now
from src.schemas.agent_message import AgentMessage


def append_agent_message(
    ctx: RunContext,
    from_agent: str,
    to_agent: str,
    artifact_type: str,
    paths: list[str],
    status: str,
    summary: str,
    metadata: dict | None = None,
) -> AgentMessage:
    message = AgentMessage(
        schema_version="agent-msg-v1",
        run_id=ctx.run_id,
        message_id=f"msg_{uuid.uuid4().hex}",
        from_agent=from_agent,
        to_agent=to_agent,
        artifact_type=artifact_type,
        paths=paths,
        status=status,
        summary=summary,
        metadata=metadata or {},
        created_at=utc_now(),
    )
    ctx.messages_path.parent.mkdir(parents=True, exist_ok=True)
    with ctx.messages_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(message.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    insert_agent_message(ctx.db_path, message)
    return message
