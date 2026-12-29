from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SHARED_KNOWLEDGE_SCHEMA = "shared-knowledge-v1"
SHARED_KNOWLEDGE_JSON = "shared_knowledge.json"
SHARED_KNOWLEDGE_MD = "shared_knowledge.md"


def load_shared_knowledge(repo_root: Path, active_only: bool = True, limit: int | None = None) -> dict[str, Any]:
    """Load reusable cross-run knowledge from the project review directory.

    Args:
        repo_root: Project root containing the `.review` directory.
        active_only: Whether to keep only entries whose status is active.
        limit: Optional maximum number of newest entries to return.

    Returns:
        Shared knowledge payload with a stable schema and filtered entries.
    """

    path = repo_root / ".review" / SHARED_KNOWLEDGE_JSON
    if not path.exists():
        return _empty_payload()
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("entries", [])
    if active_only:
        entries = [entry for entry in entries if entry.get("status", "active") == "active"]
    entries = sorted(entries, key=lambda item: str(item.get("created_at", "")), reverse=True)
    if limit is not None:
        entries = entries[: max(0, limit)]
    return {
        "schema_version": payload.get("schema_version", SHARED_KNOWLEDGE_SCHEMA),
        "updated_at": payload.get("updated_at"),
        "purpose": payload.get("purpose", _default_purpose()),
        "entries": entries,
    }


def render_shared_knowledge_context(payload: dict[str, Any], max_entries: int = 8) -> str:
    """Render shared knowledge as compact markdown for planning Agents.

    Args:
        payload: Payload returned by load_shared_knowledge().
        max_entries: Maximum number of entries to include.

    Returns:
        Markdown text summarizing reusable knowledge and linked artifacts.
    """

    entries = payload.get("entries", [])[: max(0, max_entries)]
    if not entries:
        return "No active shared cross-run knowledge is currently available."

    lines = [
        "# Shared Cross-Run Knowledge",
        "",
        "Use these artifact-backed records as reusable context only when they match the current task.",
        "",
    ]
    for entry in entries:
        lines.extend(
            [
                f"## {entry.get('knowledge_id', 'unknown')}",
                "",
                f"- Title: {entry.get('title', 'Untitled')}",
                f"- Source run: `{entry.get('run_id', 'unknown')}`",
                f"- Category: `{entry.get('category', 'general')}`",
                f"- Reuse value: {entry.get('reuse_value', '')}",
                f"- Caution: {entry.get('caution', 'Verify artifacts before reuse.')}",
                "- Linked artifacts:",
                *[f"  - `{path}`" for path in entry.get("artifact_links", [])[:5]],
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def _empty_payload() -> dict[str, Any]:
    """Build an empty shared knowledge payload.

    Args:
        None.

    Returns:
        Empty shared-knowledge payload with the current schema.
    """

    return {"schema_version": SHARED_KNOWLEDGE_SCHEMA, "purpose": _default_purpose(), "entries": []}


def _default_purpose() -> str:
    """Describe the purpose of shared cross-run knowledge.

    Args:
        None.

    Returns:
        Human-readable purpose string for shared knowledge files.
    """

    return "Reusable summaries and artifact links curated from completed independent workflow runs."


# End of file: utilities for reading project-level reusable cross-run knowledge.
