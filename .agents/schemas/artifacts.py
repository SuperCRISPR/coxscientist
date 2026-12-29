from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ArtifactRecord:
    artifact_id: str
    run_id: str
    artifact_type: str
    path: str
    sha256: str
    producer_agent: str
    created_at: str

    def to_dict(self) -> dict:
        return asdict(self)

