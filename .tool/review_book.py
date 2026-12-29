from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_agent_lessons(repo_root: Path, active_only: bool = True) -> dict[str, Any]:
    """Load reusable Agent execution lessons from the project review book.

    Args:
        repo_root: Project root containing `.review/agent_lessons.json`.
        active_only: Whether to keep only entries with `status == "active"`.

    Returns:
        Structured lesson payload with a stable schema and filtered entries.
    """

    path = repo_root / ".review" / "agent_lessons.json"
    if not path.exists():
        return {"schema_version": "agent-lessons-v1", "entries": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries", [])
    if active_only:
        entries = [entry for entry in entries if entry.get("status", "active") == "active"]
    return {
        "schema_version": payload.get("schema_version", "agent-lessons-v1"),
        "updated_at": payload.get("updated_at"),
        "purpose": payload.get("purpose", ""),
        "entries": entries,
    }


def build_department_guidance(lessons: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Convert Agent lessons into department-specific guidance.

    Args:
        lessons: Payload returned by load_agent_lessons().

    Returns:
        Mapping from department name to concise prompt-adjustment records.
    """

    guidance: dict[str, list[dict[str, str]]] = {}
    for entry in lessons.get("entries", []):
        lesson_id = str(entry.get("lesson_id", "unknown"))
        issue = str(entry.get("observed_issue", ""))
        for adjustment in entry.get("recommended_agent_prompt_adjustments", []):
            department = str(adjustment.get("department", "")).strip()
            instruction = str(adjustment.get("instruction", "")).strip()
            if not department or not instruction:
                continue
            guidance.setdefault(department, []).append(
                {
                    "lesson_id": lesson_id,
                    "issue": issue,
                    "instruction": instruction,
                }
            )
    return guidance


def render_department_guidance_md(department: str, guidance: list[dict[str, str]]) -> str:
    """Render one department's General Manager review guidance.

    Args:
        department: Target department identifier.
        guidance: Guidance records for the department.

    Returns:
        Markdown guidance suitable for a durable handoff artifact.
    """

    if not guidance:
        body = "No active review-book lessons are currently routed to this department."
    else:
        sections = []
        for item in guidance:
            sections.append(
                "\n".join(
                    [
                        f"## {item['lesson_id']}",
                        "",
                        f"- Observed issue: {item['issue']}",
                        f"- Required adjustment: {item['instruction']}",
                    ]
                )
            )
        body = "\n\n".join(sections)
    return f"""# General Manager Review Guidance: {department}

This handoff is derived from `.review/agent_lessons.json`. It is targeted
guidance for this department only; downstream Agents should follow it when
performing their normal responsibilities.

{body}
"""


# End of file: loads Agent review lessons and renders manager-routed guidance.
