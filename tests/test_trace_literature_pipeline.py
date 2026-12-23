from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path

from src.cli import audit_workflow, start_run


def test_trace_literature_pipeline_outputs_traces_and_seed_literature(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    args = Namespace(
        task_dir=str(repo / "Competition_topic/demo"),
        competition_md=str(repo / "Competition_topic/competition.md"),
        run_id="trace_lit",
        llm_mode="off",
        model=None,
        disable_tracing=False,
        pipeline="trace_literature",
    )
    assert start_run.run(args) == 0
    run_dir = tmp_path / "runs/trace_lit"

    assert (run_dir / "artifacts/literature/papers.json").exists()
    assert (run_dir / "artifacts/literature/claims.json").exists()
    assert (run_dir / "artifacts/literature/literature_synthesis_v1.md").exists()
    assert (run_dir / "artifacts/planning/model_plan_v2.md").exists()
    assert (run_dir / "artifacts/planning/iteration_plan_v1.md").exists()
    assert (run_dir / "artifacts/reports/workflow_audit_report.md").exists()

    papers = json.loads((run_dir / "artifacts/literature/papers.json").read_text(encoding="utf-8"))
    assert {paper["paper_id"] for paper in papers} == {"bioemu_2025", "p2dflow_2025", "starling_2026"}

    traces = sorted((run_dir / "artifacts/llm_traces").glob("*"))
    assert traces
    first_request = json.loads((traces[0] / "request.json").read_text(encoding="utf-8"))
    assert "OPENAI_API_KEY" not in json.dumps(first_request)
    assert (traces[0] / "prompt.txt").exists()
    assert (traces[0] / "response_raw.txt").exists()
    assert (traces[0] / "response_structured.json").exists()

    messages = [
        json.loads(line)
        for line in (run_dir / "messages/agent_messages.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trace_paths = [
        msg.get("metadata", {}).get("llm", {}).get("trace_path")
        for msg in messages
        if msg.get("metadata", {}).get("llm")
    ]
    assert trace_paths
    assert all((run_dir / path).exists() for path in trace_paths if path)


def test_audit_workflow_cli_regenerates_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    assert start_run.run(
        Namespace(
            task_dir=str(repo / "Competition_topic/demo"),
            competition_md=str(repo / "Competition_topic/competition.md"),
            run_id="auditonly",
            llm_mode="off",
            model=None,
            disable_tracing=False,
            pipeline="planning",
        )
    ) == 0
    assert audit_workflow.run(Namespace(run_id="auditonly")) == 0
    report = tmp_path / "runs/auditonly/artifacts/reports/workflow_audit_report.md"
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "RequirementAgent" in text
    assert "PlannerAgent" in text

