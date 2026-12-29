from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_tool.runtime.core.time import utc_now
from project_tool.shared_memory import SHARED_KNOWLEDGE_JSON, SHARED_KNOWLEDGE_MD, SHARED_KNOWLEDGE_SCHEMA
from project_tool.workflow.base import StageResult, WorkflowStage


class KnowledgeCuratorStage(WorkflowStage):
    """Curate reusable run outputs for future independent runs.

    Inputs:
        Completed or partially completed run context with durable artifacts.
    Outputs:
        Run-local curation report and project-level shared knowledge files.
    """

    name = "KnowledgeCuratorAgent"
    stage_name = "KnowledgeCuratorStage"
    next_agent = "DirectorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        """Scan a run and publish reusable cross-run knowledge.

        Args:
            ctx: Active run context.
            input_artifacts: Optional upstream artifact hints.

        Returns:
            StageResult containing run-local and project-level curation paths.
        """

        print(f"[{utc_now()}] KnowledgeCuratorAgent started for run {ctx.run_id}")
        entries = _build_entries(ctx)
        report_md = _render_run_report(ctx, entries, input_artifacts)
        report_artifact = write_artifact(
            ctx,
            "review.shared_knowledge_curation",
            "artifacts/reports/shared_knowledge_curation.md",
            report_md,
            self.name,
        )
        review_dir = ctx.repo_root / ".review"
        review_dir.mkdir(parents=True, exist_ok=True)
        json_path = review_dir / SHARED_KNOWLEDGE_JSON
        md_path = review_dir / SHARED_KNOWLEDGE_MD
        payload = _merge_payload(json_path, ctx.run_id, entries)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(_render_project_markdown(payload), encoding="utf-8")
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "shared_knowledge_updated",
            f"entries={len(entries)} project_files=.review/{SHARED_KNOWLEDGE_JSON},.review/{SHARED_KNOWLEDGE_MD}",
        )
        print(f"[{utc_now()}] KnowledgeCuratorAgent curated {len(entries)} entries")
        return StageResult(
            status="succeeded",
            summary=f"Curated {len(entries)} reusable knowledge entries for future independent runs.",
            created_artifacts=[
                report_artifact.path,
                f".review/{SHARED_KNOWLEDGE_JSON}",
                f".review/{SHARED_KNOWLEDGE_MD}",
            ],
            messages=["Shared cross-run knowledge files are updated."],
            next_actions=["Future runs should read `.review/shared_knowledge.*` during planning."],
            metadata={"curated_entry_count": len(entries)},
        )


def _build_entries(ctx: RunContext) -> list[dict[str, Any]]:
    """Build artifact-backed reusable knowledge entries for a run.

    Args:
        ctx: Active run context.

    Returns:
        List of shared-knowledge records with existing artifact links only.
    """

    candidates = [
        _entry(
            ctx,
            suffix="active-learning-loop",
            category="workflow_architecture",
            title="Predict-MD-Update active-learning loop artifacts",
            reuse_value=(
                "Shows how this workflow connected candidate generation, evaluation, MD selection, "
                "MD execution, MD analysis, physical labels, strategy revision, and iteration selection."
            ),
            patterns=[
                "artifacts/active_learning/*/active_learning_plan.md",
                "artifacts/active_learning/*/md_query_batch.json",
                "artifacts/md/*/md_run_summary.json",
                "artifacts/md_analysis/*/analysis_summary.json",
                "artifacts/physical_labels/*/physical_label_summary.json",
                "artifacts/planning/strategy_revision_iter_*.json",
                "artifacts/planning/iteration_*_report.md",
            ],
            caution="Reuse the loop structure only after verifying that linked iteration artifacts exist for the current target and budget.",
        ),
        _entry(
            ctx,
            suffix="model-generation-code",
            category="code_reference",
            title="Structure generation and model-adaptation code references",
            reuse_value=(
                "Provides existing scripts, manifests, and configs that future runs can inspect before modifying "
                "Boltz/LoRA generation or adaptation logic."
            ),
            patterns=[
                "artifacts/coding/patches/*",
                "artifacts/training/*/boltz_adaptation_manifest.json",
                "artifacts/training/*/boltz_adapter_config.json",
                "artifacts/structures/*/structure_manifest.json",
                "artifacts/structures/final/structure_manifest.json",
            ],
            caution="A config or dataset manifest is not evidence of completed fine-tuning unless it links a real checkpoint.",
        ),
        _entry(
            ctx,
            suffix="evaluation-lessons",
            category="evaluation_experience",
            title="Evaluation, review, and reporting lessons",
            reuse_value=(
                "Captures final metrics, review findings, audit traces, and reports that can prevent repeated "
                "claim/report mismatches in later runs."
            ),
            patterns=[
                "artifacts/evaluation/*.json",
                "artifacts/reviews/*.md",
                "artifacts/reports/*.md",
                "artifacts/submission/*",
                "logs/agent.log",
                "status.json",
            ],
            caution="Use these records as reporting and QA guidance; recompute metrics for each new run.",
        ),
        _entry(
            ctx,
            suffix="literature-method-context",
            category="knowledge_base",
            title="Literature and method-selection context",
            reuse_value=(
                "Preserves literature cards, method rationale, and risk registers that can seed future strategy "
                "without repeating already completed reading."
            ),
            patterns=[
                "artifacts/literature/summaries/*.md",
                "artifacts/literature/paper_cards/*.md",
                "artifacts/methods/*.md",
                "artifacts/planning/model_plan*.md",
            ],
            caution="Verify source relevance and recency before carrying literature conclusions into a new independent run.",
        ),
    ]
    return [entry for entry in candidates if entry["artifact_links"]]


def _entry(
    ctx: RunContext,
    suffix: str,
    category: str,
    title: str,
    reuse_value: str,
    patterns: list[str],
    caution: str,
) -> dict[str, Any]:
    """Create one shared-knowledge entry from matching artifacts.

    Args:
        ctx: Active run context.
        suffix: Stable suffix for the knowledge identifier.
        category: Reuse category.
        title: Human-readable entry title.
        reuse_value: Description of how future runs can reuse the entry.
        patterns: Run-relative glob patterns to collect artifact links.
        caution: Reuse warning for future Agents.

    Returns:
        Shared-knowledge entry with only existing artifact links.
    """

    links = _collect_links(ctx, patterns)
    return {
        "knowledge_id": f"knowledge-{ctx.run_id}-{suffix}",
        "run_id": ctx.run_id,
        "status": "active",
        "category": category,
        "title": title,
        "reuse_value": reuse_value,
        "artifact_links": links,
        "caution": caution,
        "created_at": utc_now(),
    }


def _collect_links(ctx: RunContext, patterns: list[str], limit: int = 12) -> list[str]:
    """Collect existing run artifact links for project-level sharing.

    Args:
        ctx: Active run context.
        patterns: Run-relative glob patterns.
        limit: Maximum number of links to return.

    Returns:
        Sorted project-relative paths such as `runs/{ID}/artifacts/...`.
    """

    links: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for path in sorted(ctx.run_dir.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(ctx.repo_root).as_posix()
            if rel in seen:
                continue
            links.append(rel)
            seen.add(rel)
            if len(links) >= limit:
                return links
    return links


def _merge_payload(json_path: Path, run_id: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge new entries into the project-level shared knowledge payload.

    Args:
        json_path: Existing `.review/shared_knowledge.json` path.
        run_id: Current run identifier whose old entries should be replaced.
        entries: New curated entries.

    Returns:
        Updated payload ready to write.
    """

    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema_version": SHARED_KNOWLEDGE_SCHEMA,
            "purpose": "Reusable summaries and artifact links curated from completed independent workflow runs.",
            "entries": [],
        }
    old_entries = [entry for entry in payload.get("entries", []) if entry.get("run_id") != run_id]
    merged = sorted([*old_entries, *entries], key=lambda item: str(item.get("created_at", "")), reverse=True)
    payload.update(
        {
            "schema_version": payload.get("schema_version", SHARED_KNOWLEDGE_SCHEMA),
            "updated_at": utc_now(),
            "purpose": payload.get(
                "purpose",
                "Reusable summaries and artifact links curated from completed independent workflow runs.",
            ),
            "entries": merged,
        }
    )
    return payload


def _render_run_report(ctx: RunContext, entries: list[dict[str, Any]], input_artifacts: list[str]) -> str:
    """Render the run-local curation report.

    Args:
        ctx: Active run context.
        entries: Curated shared-knowledge entries.
        input_artifacts: Optional upstream artifact hints.

    Returns:
        Markdown curation report for this run.
    """

    lines = [
        "# Shared Knowledge Curation Report",
        "",
        f"- Run ID: `{ctx.run_id}`",
        f"- Curated entries: {len(entries)}",
        f"- Input artifact hints: {len(input_artifacts)}",
        "",
        "## Sharing Modes",
        "",
        "1. Summarized reusable records are written to `.review/shared_knowledge.json` and `.review/shared_knowledge.md`.",
        "2. Artifact-link references point future runs to concrete files under `runs/{ID}/artifacts/...` or `runs/{ID}/logs/...`.",
        "",
        "## Curated Entries",
        "",
    ]
    if not entries:
        lines.append("No reusable artifact-backed entries were found for this run.")
    for entry in entries:
        lines.extend(
            [
                f"### {entry['title']}",
                "",
                f"- Knowledge ID: `{entry['knowledge_id']}`",
                f"- Category: `{entry['category']}`",
                f"- Reuse value: {entry['reuse_value']}",
                f"- Caution: {entry['caution']}",
                "- Artifact links:",
                *[f"  - `{path}`" for path in entry["artifact_links"]],
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


def _render_project_markdown(payload: dict[str, Any]) -> str:
    """Render the project-level shared knowledge markdown index.

    Args:
        payload: Shared-knowledge payload.

    Returns:
        Markdown index for human and Agent readers.
    """

    lines = [
        "# Shared Cross-Run Knowledge",
        "",
        payload.get("purpose", "Reusable summaries and artifact links curated from workflow runs."),
        "",
        f"- Schema version: `{payload.get('schema_version', SHARED_KNOWLEDGE_SCHEMA)}`",
        f"- Updated at: `{payload.get('updated_at', 'unknown')}`",
        "",
        "## Entries",
        "",
    ]
    entries = payload.get("entries", [])
    if not entries:
        lines.append("No shared knowledge entries are currently available.")
    for entry in entries:
        lines.extend(
            [
                f"### {entry.get('knowledge_id', 'unknown')}",
                "",
                f"- Title: {entry.get('title', 'Untitled')}",
                f"- Source run: `{entry.get('run_id', 'unknown')}`",
                f"- Category: `{entry.get('category', 'general')}`",
                f"- Status: `{entry.get('status', 'active')}`",
                f"- Reuse value: {entry.get('reuse_value', '')}",
                f"- Caution: {entry.get('caution', 'Verify artifacts before reuse.')}",
                "- Artifact links:",
                *[f"  - `{path}`" for path in entry.get("artifact_links", [])],
                "",
            ]
        )
    return "\n".join(lines).strip() + "\n"


# End of file: terminal workflow stage that curates reusable cross-run knowledge.
