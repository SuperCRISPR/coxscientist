from __future__ import annotations

from pathlib import Path

from project_agents.evaluation.outputs import ReviewDraft
from project_agents.reporting.outputs import ReportDraft
from project_agents.requirements.outputs import RequirementDraft
from project_agents.strategy.outputs import PlanDraft


def build_requirement_draft(task: dict, competition_path: Path, competition_text: str) -> RequirementDraft:
    problem_count = len(task["problems"])
    constraints = f"""# Competition Constraints

Source: `{competition_path}`

## Task

- Build an auditable research Agent system for protein conformational ensemble generation.
- Input contains single-chain protein sequences and reference conformer counts.
- Current demo problem count: {problem_count}.

## Submission Requirements

- Submit a single `output.zip` when structure generation is enabled.
- Include standard mmCIF files named `{{problem_id}}_conf{{N}}_pred.cif`.
- Include `agent.log` at the zip root.
- Use at most 10 conformers per problem.

## Audit Requirements

- Record literature and architecture decisions.
- Record code or parameter evolution and debug events.
- Record experiment observations and final selection rationale.
"""
    checklist = """# Submission Checklist

- [ ] Every problem has no more than 10 conformers.
- [ ] Every conformer is standard mmCIF with complete `_atom_site` records.
- [ ] Every conformer contains one protein chain.
- [ ] Coordinates are finite and physically plausible.
- [ ] `agent.log` exists and covers planning, implementation, evaluation, and reporting.
- [ ] No forbidden competition data was used.
"""
    forbidden = """# Forbidden Data Policy

The system must not use this competition's original MD trajectories, crystal structures, or NMR ensembles as model input.

Allowed sources include public pretrained models, public force fields, and general protein structure databases unrelated to the hidden targets. Every external source must be recorded in `agent.log` and the relevant artifact.
"""
    if "原始 MD 轨迹" not in competition_text:
        constraints += "\n> Note: source text did not include the expected Chinese forbidden-data phrase; policy kept conservative.\n"
    return RequirementDraft(constraints, checklist, forbidden)


def build_plan_draft(task: dict) -> PlanDraft:
    problems = task["problems"]
    rows = "\n".join(
        f"- `{p['problem_id']}` / `{p['name']}`: length={len(p['sequence'])}, chain_count={p['chain_count']}, reference_conformer_count={p['conformer_count']}"
        for p in problems
    )
    research_questions = f"""# Research Questions

## Competition Interpretation

{rows}

## MVP Questions

1. What artifacts must be produced for a fully auditable Agent run?
2. Which stage outputs must be stable before adding structure generation?
3. How will later model, evaluation, GROMACS, and Temporal stages reuse this run directory?
4. How can every decision be traced to input files, generated artifacts, and Agent messages?
"""
    model_plan = """# Model Plan v1

## Phase 1 Baseline

This run implements the Agent system before optimizing protein conformational quality. It produces constraints, planning artifacts, review output, reports, SQLite records, message logs, and an audit log.

## Later Structure Strategy

- Use sequence-only public pretrained structure models or local deterministic baselines.
- Generate candidate conformers per problem.
- Filter invalid coordinates and excessive redundancy.
- Package no more than 10 mmCIF conformers per problem.

## Compliance

No competition-provided raw MD trajectories, crystal structures, or NMR ensembles may be used as input.
"""
    system_plan = """# Agent System Plan

## Current MVP

`RequirementAgent -> PlannerAgent -> ReviewerAgent -> ReportWriterAgent`

All cross-stage state is written to `runs/{run_id}` as artifacts, SQLite rows, JSONL messages, and `agent.log` entries.

## Extension Points

- Phase 2: replace deterministic text generation with OpenAI Agents SDK while keeping the same artifact interface.
- Phase 3: add `StructureGeneratorAgent`, `EnsembleAgent`, `EvaluatorAgent`, and `SubmissionAgent`.
- Phase 4: move long stages into Temporal Workflow and Activity boundaries.
"""
    return PlanDraft(research_questions, model_plan, system_plan)


def build_review_draft(missing: list[str], log_exists: bool, has_forbidden_policy: bool) -> ReviewDraft:
    verdict = "succeeded" if not missing and log_exists and has_forbidden_policy else "needs_attention"
    review = f"""# Review v1

## Artifact Completeness

- Missing required artifacts: {missing if missing else "none"}
- Agent log exists: {log_exists}

## Compliance

- Forbidden data policy present: {has_forbidden_policy}
- Required policy: do not use competition raw MD trajectories, crystal structures, or NMR ensembles as model input.

## Verdict

{verdict}

## Next Actions

- If verdict is `succeeded`, proceed to report generation.
- If verdict is `needs_attention`, regenerate missing artifacts before adding structure generation.
"""
    return ReviewDraft(verdict, review)


def build_report_draft(ctx_run_id: str, constraints: str, plan: str, review: str) -> ReportDraft:
    system_report = f"""# System Report

## Run

- Run ID: `{ctx_run_id}`
- Status: Agent system MVP completed.

## Constraints Summary

{constraints}

## Agent System Plan

{plan}

## Review

{review}
"""
    final_draft = """# Final Report Draft

## Abstract

This MVP establishes an auditable multi-Agent research workflow for the AI4S protein conformational ensemble task.

## Current Capability

- Creates research runs.
- Reads competition rules and demo sequence inputs.
- Executes deterministic Agent stages.
- Persists artifacts, SQLite metadata, JSONL messages, and `agent.log`.

## Deferred Capability

- OpenAI Agents SDK text generation.
- Structure generation and mmCIF submission packaging.
- Temporal orchestration for long-running stages.
"""
    return ReportDraft(system_report, final_draft)
