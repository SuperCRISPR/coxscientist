from __future__ import annotations

import json

from src.agents.base import AgentResult, BaseAgent
from src.core.artifact_io import write_artifact
from src.core.db import insert_decision
from src.core.run_context import RunContext
from src.schemas.methods import IterationDecision


class IterationAgent(BaseAgent):
    name = "IterationAgent"
    next_agent = "ReviewerAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        total_iterations = int(settings.get("iterations", 1))
        metrics_path = ctx.run_dir / f"artifacts/experiments/iter_{iteration:03d}/metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"missing iteration metrics: {metrics_path}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        best = settings.get("best_iteration") or {}
        current_score = float(metrics.get("proxy_score", 0.0))
        best_score = float(best.get("proxy_score", -1.0))
        selected = current_score >= best_score
        best_iteration = iteration if selected else int(best.get("iteration", iteration))
        next_strength = _next_strength(float(settings.get("diversification_strength", 1.0)), metrics)

        decision = IterationDecision(
            iteration=iteration,
            selected_as_best=selected,
            best_iteration=best_iteration,
            next_generator_backend=str(settings.get("generator_backend", "baseline")),
            next_diversification_strength=next_strength,
            rationale=_rationale(metrics, selected),
        )
        report_artifact = write_artifact(
            ctx,
            "experiment.iteration_report",
            f"artifacts/experiments/iter_{iteration:03d}/iteration_report.md",
            _render_report(decision, metrics),
            self.name,
        )
        config_artifact = write_artifact(
            ctx,
            "experiment.generation_config",
            f"artifacts/experiments/iter_{iteration:03d}/generation_config.json",
            json.dumps({"settings": settings, "decision": decision.to_dict()}, ensure_ascii=False, indent=2),
            self.name,
        )
        decision_id = insert_decision(
            ctx.db_path,
            ctx.run_id,
            f"Iteration {iteration} proxy evaluation decision",
            report_artifact.path,
            [f"artifacts/experiments/iter_{iteration:03d}/metrics.json"],
        )

        updates = {
            "diversification_strength": next_strength,
        }
        if selected:
            updates["best_iteration"] = {"iteration": iteration, "proxy_score": current_score}
        ctx.update_run_settings(**updates)

        final_paths: list[str] = []
        if iteration >= total_iterations:
            final_paths = _write_final_selection(ctx, best_iteration, self.name)

        status = "succeeded"
        return AgentResult(
            status=status,
            summary=f"Iteration {iteration}/{total_iterations} reviewed; best_iteration={best_iteration}.",
            created_artifacts=[report_artifact.path, config_artifact.path, *final_paths],
            messages=["Iteration decision is recorded."],
            next_actions=["Run another generation/evaluation iteration or final review."],
            metadata={"decision_id": decision_id, "iteration": iteration, "best_iteration": best_iteration, "selected_as_best": selected},
        )


def _next_strength(current: float, metrics: dict) -> float:
    if int(metrics.get("invalid_file_count", 0)) > 0:
        return round(max(0.25, current * 0.75), 3)
    if float(metrics.get("redundancy_rate", 0.0)) > 0.25 or float(metrics.get("diversity_score", 0.0)) < 0.2:
        return round(min(2.0, current * 1.25), 3)
    return round(current, 3)


def _rationale(metrics: dict, selected: bool) -> str:
    if int(metrics.get("invalid_file_count", 0)) > 0:
        return "Invalid structures were observed, so the next iteration should reduce diversification strength."
    if float(metrics.get("redundancy_rate", 0.0)) > 0.25:
        return "Conformers are redundant, so the next iteration should increase diversification."
    if selected:
        return "This iteration has the best proxy score observed so far."
    return "A previous iteration has a better proxy score."


def _render_report(decision: IterationDecision, metrics: dict) -> str:
    return f"""# Iteration {decision.iteration} Report

- Selected as best: `{decision.selected_as_best}`
- Best iteration: `{decision.best_iteration}`
- Next backend: `{decision.next_generator_backend}`
- Next diversification strength: `{decision.next_diversification_strength}`
- Proxy score: {metrics.get("proxy_score")}
- Invalid file count: {metrics.get("invalid_file_count")}
- Diversity score: {metrics.get("diversity_score")}
- Redundancy rate: {metrics.get("redundancy_rate")}

## Rationale

{decision.rationale}

## Reminder

This proxy score is not an official competition score and does not use hidden GT structures.
"""


def _write_final_selection(ctx: RunContext, best_iteration: int, producer: str) -> list[str]:
    manifest_path = ctx.run_dir / f"artifacts/experiments/iter_{best_iteration:03d}/structure_manifest.json"
    metrics_path = ctx.run_dir / f"artifacts/experiments/iter_{best_iteration:03d}/metrics.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing best manifest: {manifest_path}")
    manifest = manifest_path.read_text(encoding="utf-8")
    metrics = metrics_path.read_text(encoding="utf-8") if metrics_path.exists() else "{}"
    final_manifest = write_artifact(
        ctx,
        "structure.final_manifest",
        "artifacts/structures/final/structure_manifest.json",
        manifest,
        producer,
    )
    compatibility_manifest = write_artifact(
        ctx,
        "structure.manifest",
        "artifacts/structures/structure_manifest.json",
        manifest,
        producer,
    )
    final_metrics = write_artifact(
        ctx,
        "evaluation.final_metrics",
        "artifacts/evaluation/final_metrics.json",
        metrics,
        producer,
    )
    return [final_manifest.path, compatibility_manifest.path, final_metrics.path]
