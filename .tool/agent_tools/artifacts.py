from __future__ import annotations

import json
from pathlib import Path


def read_task_context(run_dir: str) -> dict:
    """Read the current task context for an SDK Agent.

    Inputs:
        run_dir: Path to a run directory containing `config/task.json`.
    Outputs:
        Parsed task metadata as a dictionary.
    """

    path = Path(run_dir) / "config" / "task.json"
    return json.loads(path.read_text(encoding="utf-8"))


def read_run_settings(run_dir: str) -> dict:
    """Read run settings for Agent planning decisions.

    Inputs:
        run_dir: Path to a run directory containing `config/run_settings.json`.
    Outputs:
        Parsed run settings as a dictionary, or an empty dictionary when absent.
    """

    path = Path(run_dir) / "config" / "run_settings.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def list_artifacts(run_dir: str, limit: int = 100) -> list[str]:
    """List artifact paths available to an SDK Agent.

    Inputs:
        run_dir: Path to the run directory.
        limit: Maximum number of artifact paths to return.
    Outputs:
        Relative artifact paths sorted by path name.
    """

    artifacts_dir = Path(run_dir) / "artifacts"
    if not artifacts_dir.exists():
        return []
    paths = sorted(path for path in artifacts_dir.rglob("*") if path.is_file())
    return [str(path.relative_to(Path(run_dir))) for path in paths[: max(1, limit)]]


def read_artifact_excerpt(run_dir: str, artifact_path: str, max_chars: int = 8000) -> str:
    """Read a bounded text excerpt from an artifact.

    Inputs:
        run_dir: Path to the run directory.
        artifact_path: Relative artifact path inside the run directory.
        max_chars: Maximum characters to return.
    Outputs:
        Text excerpt for small-context Agent reasoning.
    """

    root = Path(run_dir).resolve()
    path = (root / artifact_path).resolve()
    if root not in path.parents and path != root:
        raise ValueError(f"artifact path escapes run directory: {artifact_path}")
    return path.read_text(encoding="utf-8", errors="replace")[: max(1, max_chars)]


# End of file: artifact-reading tools for SDK Agent declarations.
