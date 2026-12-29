from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import re
from time import sleep

from project_tool.runtime.core import db
from project_tool.runtime.core.status import update_status, write_status
from project_tool.runtime.core.time import utc_now
from project_agents.schemas.task import ProteinTask, load_demo_tasks


DEPARTMENT_IDS = [
    "general_manager",
    "requirements",
    "research",
    "strategy",
    "engineering",
    "evaluation",
    "reporting",
    "operations",
]

TIMESTAMP_RUN_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")


def timestamp_run_id(now: datetime | None = None) -> str:
    """Build a local timestamp run ID.

    Args:
        now: Optional datetime to format. Defaults to the local current time.

    Returns:
        Timestamp string in `YYYYMMDD_HHMMSS` format.
    """
    return (now or datetime.now()).strftime("%Y%m%d_%H%M%S")


def is_timestamp_run_id(run_id: str) -> bool:
    """Validate the timestamp run ID format.

    Args:
        run_id: Candidate run directory name.

    Returns:
        True when the run ID uses `YYYYMMDD_HHMMSS`.
    """
    return bool(TIMESTAMP_RUN_ID_PATTERN.fullmatch(run_id))


@dataclass(frozen=True)
class RunContext:
    run_id: str
    repo_root: Path

    @property
    def run_dir(self) -> Path:
        return self.repo_root / "runs" / self.run_id

    @property
    def config_dir(self) -> Path:
        return self.run_dir / "config"

    @property
    def artifacts_dir(self) -> Path:
        return self.run_dir / "artifacts"

    @property
    def db_path(self) -> Path:
        return self.run_dir / "db" / "project.sqlite"

    @property
    def messages_path(self) -> Path:
        return self.run_dir / "messages" / "agent_messages.jsonl"

    @property
    def department_messages_path(self) -> Path:
        """Return the durable department-level message stream path."""
        return self.run_dir / "messages" / "department_messages.jsonl"

    @property
    def agent_log_path(self) -> Path:
        return self.run_dir / "logs" / "agent.log"

    @property
    def status_path(self) -> Path:
        return self.run_dir / "status.json"

    @classmethod
    def from_cwd(cls, run_id: str) -> "RunContext":
        """Create a run context rooted at the current working directory.

        Args:
            run_id: Run directory name under `runs/`.

        Returns:
            RunContext bound to the current workspace.
        """
        return cls(run_id=run_id, repo_root=Path.cwd())

    @classmethod
    def from_cwd_timestamp(cls) -> "RunContext":
        """Create a run context with a local timestamp run ID.

        Returns:
            RunContext whose output directory is `runs/YYYYMMDD_HHMMSS`.
        """
        repo_root = Path.cwd()
        run_id = timestamp_run_id()
        while (repo_root / "runs" / run_id).exists():
            sleep(1)
            run_id = timestamp_run_id()
        return cls(run_id=run_id, repo_root=repo_root)

    def ensure_layout(self) -> None:
        """Create the run directory, artifact, database, and department layout."""
        for rel in [
            "config",
            "db",
            "messages",
            "artifacts/planning",
            "artifacts/literature/summaries",
            "artifacts/literature/search_results",
            "artifacts/literature/paper_cards",
            "artifacts/methods",
            "artifacts/llm_traces",
            "artifacts/coding/issues",
            "artifacts/coding/patches",
            "artifacts/coding/reviews",
            "artifacts/reviews",
            "artifacts/reports",
            "artifacts/experiments",
            "artifacts/structures/candidates",
            "artifacts/structures/final",
            "artifacts/evaluation",
            "artifacts/submission",
            "logs",
        ]:
            (self.run_dir / rel).mkdir(parents=True, exist_ok=True)
        for department in DEPARTMENT_IDS:
            for rel in ["inbox", "work", "outbox", "logs"]:
                (self.run_dir / "departments" / department / rel).mkdir(parents=True, exist_ok=True)
        db.init_db(self.db_path)

    def bootstrap(self, task_dir: Path, competition_md: Path) -> list[ProteinTask]:
        self.ensure_layout()
        tasks = load_demo_tasks(task_dir)
        task_payload = {
            "run_id": self.run_id,
            "task_dir": str(task_dir),
            "competition_md": str(competition_md),
            "problems": [task.to_dict() for task in tasks],
            "created_at": utc_now(),
        }
        task_path = self.config_dir / "task.json"
        task_path.write_text(json.dumps(task_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        db.upsert_run(
            self.db_path,
            self.run_id,
            "initialized",
            str(task_path.relative_to(self.run_dir)),
            str(competition_md),
            utc_now(),
        )
        write_status(
            self.status_path,
            {
                "run_id": self.run_id,
                "status": "initialized",
                "current_stage": "bootstrap",
                "executed_agents": [],
                "latest_error": None,
            },
        )
        return tasks

    def load_task_payload(self) -> dict:
        path = self.config_dir / "task.json"
        if not path.exists():
            raise FileNotFoundError(f"missing task config: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def write_run_settings(self, settings: dict) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        (self.config_dir / "run_settings.json").write_text(
            json.dumps(settings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load_run_settings(self) -> dict:
        path = self.config_dir / "run_settings.json"
        if not path.exists():
            return {
                "generator_backend": "baseline",
                "iterations": 1,
                "current_iteration": 1,
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def update_run_settings(self, **updates) -> dict:
        settings = self.load_run_settings()
        settings.update(updates)
        self.write_run_settings(settings)
        return settings

    def mark_agent_executed(self, agent_name: str, status: str = "running") -> None:
        existing = {}
        if self.status_path.exists():
            existing = json.loads(self.status_path.read_text(encoding="utf-8"))
        executed = list(existing.get("executed_agents", []))
        if agent_name not in executed:
            executed.append(agent_name)
        update_status(
            self.status_path,
            status=status,
            current_stage=agent_name,
            executed_agents=executed,
            latest_error=None,
        )
        db.upsert_run(self.db_path, self.run_id, status, None, None, utc_now())

    def mark_failed(self, agent_name: str, error: str) -> None:
        update_status(
            self.status_path,
            status="failed",
            current_stage=agent_name,
            latest_error=error,
        )
        db.upsert_run(self.db_path, self.run_id, "failed", None, None, utc_now())


# End of file: defines run-level paths, timestamp IDs, bootstrap state, and status updates.
