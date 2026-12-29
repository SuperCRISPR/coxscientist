from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class AgentMessage:
    schema_version: str
    run_id: str
    message_id: str
    from_agent: str
    to_agent: str
    artifact_type: str
    paths: list[str] = field(default_factory=list)
    status: str = "created"
    summary: str = ""
    metadata: dict = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
