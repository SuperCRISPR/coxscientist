from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path

from src.cli import start_run
from src.cli.status import run as status_run


def test_start_run_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    args = Namespace(
        task_dir=str(repo / "Competition_topic/demo"),
        competition_md=str(repo / "Competition_topic/competition.md"),
        run_id="devtest",
    )
    assert start_run.run(args) == 0
    run_dir = tmp_path / "runs/devtest"
    expected = [
        "config/constraints.md",
        "config/submission_checklist.md",
        "config/forbidden_data_policy.md",
        "artifacts/planning/research_questions.md",
        "artifacts/planning/model_plan_v1.md",
        "artifacts/planning/agent_system_plan.md",
        "artifacts/reviews/review_v1.md",
        "artifacts/reports/system_report.md",
        "artifacts/reports/final_report_draft.md",
        "logs/agent.log",
        "messages/agent_messages.jsonl",
        "db/project.sqlite",
        "status.json",
    ]
    for rel in expected:
        assert (run_dir / rel).exists(), rel
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "succeeded"
    assert status["artifact_count"] >= 9

    import sqlite3

    conn = sqlite3.connect(run_dir / "db/project.sqlite")
    db_status = conn.execute("SELECT status FROM runs WHERE run_id = 'devtest'").fetchone()[0]
    assert db_status == "succeeded"

    assert status_run(Namespace(run_id="devtest")) == 0
    printed = capsys.readouterr().out
    assert '"status": "succeeded"' in printed
