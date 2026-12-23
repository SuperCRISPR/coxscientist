from __future__ import annotations

from pathlib import Path

from src.schemas.task import load_demo_tasks


def test_load_demo_tasks_from_repo() -> None:
    tasks = load_demo_tasks(Path("Competition_topic/demo"))
    assert [task.problem_id for task in tasks] == ["1", "2", "3"]
    assert all(task.chain_count == 1 for task in tasks)
    assert all(len(task.sequence) > 100 for task in tasks)

