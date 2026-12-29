from __future__ import annotations

from pathlib import Path
import json
import time
import uuid

from project_tool.runtime.core.json_utils import to_jsonable
from project_tool.runtime.core.time import utc_now


SENSITIVE_KEYS = {"api_key", "apikey", "token", "secret", "password", "authorization"}


class LLMTraceLogger:
    def __init__(
        self,
        run_dir: Path,
        agent_name: str,
        model: str | None,
        mode: str,
        output_schema: type | None,
        context_sources: list[str] | None,
    ) -> None:
        self.run_dir = run_dir
        self.agent_name = agent_name
        self.model = model
        self.mode = mode
        self.output_schema = output_schema
        self.context_sources = context_sources or []
        self.call_id = f"{int(time.time())}_{agent_name}_{uuid.uuid4().hex[:10]}"
        self.relative_dir = Path("artifacts/llm_traces") / self.call_id
        self.trace_dir = run_dir / self.relative_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = utc_now()

    @property
    def relative_path(self) -> str:
        return str(self.relative_dir)

    def write_request(self, instruction: str, prompt: str, context: dict) -> None:
        request = {
            "schema_version": "llm-trace-v1",
            "call_id": self.call_id,
            "agent_name": self.agent_name,
            "model": self.model,
            "llm_mode": self.mode,
            "output_schema": self.output_schema.__name__ if self.output_schema else None,
            "context_sources": self.context_sources,
            "created_at": self.started_at,
            "instruction": instruction,
            "context": _scrub(context),
        }
        self._write_json("request.json", request)
        (self.trace_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    def write_success(self, raw_text: str, structured: object, metadata: dict) -> None:
        (self.trace_dir / "response_raw.txt").write_text(raw_text, encoding="utf-8")
        self._write_json("response_structured.json", to_jsonable(structured))
        self._write_json(
            "metadata.json",
            {
                "status": "succeeded",
                "completed_at": utc_now(),
                **to_jsonable(metadata),
            },
        )

    def write_failure(self, error: str, metadata: dict | None = None) -> None:
        (self.trace_dir / "response_raw.txt").write_text("", encoding="utf-8")
        self._write_json("response_structured.json", {})
        self._write_json(
            "metadata.json",
            {
                "status": "failed",
                "completed_at": utc_now(),
                "error": error,
                **to_jsonable(metadata or {}),
            },
        )

    def _write_json(self, filename: str, payload: object) -> None:
        (self.trace_dir / filename).write_text(
            json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def _scrub(value):
    if isinstance(value, dict):
        scrubbed = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str.lower() in SENSITIVE_KEYS or any(marker in key_str.lower() for marker in SENSITIVE_KEYS):
                scrubbed[key_str] = "***REDACTED***"
            else:
                scrubbed[key_str] = _scrub(item)
        return scrubbed
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    return to_jsonable(value)

