from __future__ import annotations

import os
from pathlib import Path
import sys


_REEXEC_ENV = "COXSCIENTIST_WORKSPACE_VENV"


def workspace_venv_python(repo_root: Path) -> Path:
    """Return the expected Python executable for this workspace.

    Args:
        repo_root: Repository root that contains the `.venv` directory.

    Returns:
        Path to `.venv/bin/python`.
    """
    return repo_root / ".venv" / "bin" / "python"


def load_project_env(repo_root: Path | None = None) -> None:
    """Load non-secret project environment variables from `.venv/project.env`.

    Args:
        repo_root: Optional repository root. Defaults to the current working directory.

    Returns:
        None. Existing shell variables remain authoritative, except
        `LD_LIBRARY_PATH`, which is prepended by the configured project value.
    """
    root = (repo_root or Path.cwd()).resolve()
    env_path = root / ".venv" / "project.env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if key == "LD_LIBRARY_PATH":
            existing = os.environ.get("LD_LIBRARY_PATH", "")
            os.environ[key] = _prepend_path_entries(existing, value)
        else:
            os.environ.setdefault(key, value)


def _running_in_workspace_venv(repo_root: Path, expected_python: Path) -> bool:
    """Check whether the current process is already using the workspace venv.

    Args:
        repo_root: Repository root that contains `.venv`.
        expected_python: Expected `.venv/bin/python` executable.

    Returns:
        True when `sys.prefix` or the executable path indicates the workspace venv.
    """
    venv_root = repo_root / ".venv"
    try:
        if Path(sys.prefix).resolve() == venv_root.resolve():
            return True
    except FileNotFoundError:
        if Path(sys.prefix).absolute() == venv_root.absolute():
            return True
    return Path(sys.executable).absolute() == expected_python.absolute()


def ensure_workspace_venv(repo_root: Path | None = None) -> None:
    """Re-execute the current CLI command with the workspace `.venv` Python.

    Args:
        repo_root: Optional repository root. Defaults to the current working directory.

    Returns:
        None. This function only returns when the current interpreter is already
        the workspace virtual environment interpreter.

    Raises:
        FileNotFoundError: If `.venv/bin/python` is unavailable.
        RuntimeError: If re-execution was already attempted but did not switch interpreters.
    """
    root = (repo_root or Path.cwd()).resolve()
    expected_python = workspace_venv_python(root)
    if not expected_python.exists():
        raise FileNotFoundError(f"workspace virtualenv Python not found: {expected_python}")

    current_python = Path(sys.executable)
    if _running_in_workspace_venv(root, expected_python):
        load_project_env(root)
        return

    expected_marker = str(expected_python)
    if os.environ.get(_REEXEC_ENV) == expected_marker:
        raise RuntimeError(
            "workspace virtualenv re-exec was attempted but the interpreter did not change: "
            f"current={current_python}, expected={expected_python}"
        )

    env = os.environ.copy()
    project_env = _read_project_env(root)
    for key, value in project_env.items():
        if key == "LD_LIBRARY_PATH":
            existing = env.get("LD_LIBRARY_PATH", "")
            env[key] = _prepend_path_entries(existing, value)
        else:
            env.setdefault(key, value)
    env[_REEXEC_ENV] = expected_marker
    env["VIRTUAL_ENV"] = str(root / ".venv")
    env["PATH"] = f"{root / '.venv' / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    os.execvpe(str(expected_python), [str(expected_python), *sys.argv], env)


def _read_project_env(repo_root: Path) -> dict[str, str]:
    """Read `.venv/project.env` key-value pairs without mutating the process.

    Args:
        repo_root: Repository root containing `.venv/project.env`.

    Returns:
        Environment key-value pairs parsed from simple shell `export KEY=value` lines.
    """
    env_path = repo_root / ".venv" / "project.env"
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _prepend_path_entries(existing: str, prefix: str) -> str:
    """Prepend path entries while preserving order and avoiding duplicates.

    Args:
        existing: Current path-like environment variable value.
        prefix: Path-like value that should take precedence.

    Returns:
        Combined path string.
    """
    entries: list[str] = []
    for item in [*prefix.split(os.pathsep), *existing.split(os.pathsep)]:
        if item and item not in entries:
            entries.append(item)
    return os.pathsep.join(entries)


# End of file: defines workspace `.venv` detection and CLI re-exec helpers.
