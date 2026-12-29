from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlparse


DEFAULT_REFERENCE_REPOS = [
    "https://github.com/jwohlwend/boltz.git",
]


@dataclass(frozen=True)
class ReferenceRepoRecord:
    """Inspection record for one public reference repository.

    Inputs:
        name: Local repository name.
        source: Source URL or configured name.
        local_path: Local clone path.
        status: Inspection status.
        commit: Current commit when available.
        files: Relevant files discovered during inspection.
        entrypoints: Candidate training or inference entrypoints.
        blockers: Blocking acquisition or inspection issues.
    Outputs:
        Serializable repository inspection record.
    """

    name: str
    source: str
    local_path: str
    status: str
    commit: str | None = None
    files: list[str] = field(default_factory=list)
    entrypoints: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize the repository record."""

        return {
            "name": self.name,
            "source": self.source,
            "local_path": self.local_path,
            "status": self.status,
            "commit": self.commit,
            "files": self.files,
            "entrypoints": self.entrypoints,
            "blockers": self.blockers,
            "notes": self.notes,
        }


def inspect_reference_repositories(repo_root: Path, settings: dict) -> dict:
    """Clone or inspect configured public reference repositories.

    Args:
        repo_root: Project root.
        settings: Run settings with reference repository controls.

    Returns:
        Serializable summary containing repository inspection records.
    """

    cache_dir = Path(settings.get("reference_repo_cache_dir") or repo_root / ".cache" / "reference_repos").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    skip_clone = bool(settings.get("skip_reference_clone", False))
    limit = max(0, int(settings.get("reference_repo_limit", 3)))
    sources = _configured_sources(settings)[:limit]
    records = []
    for source in sources:
        records.append(_inspect_one_source(cache_dir, source, skip_clone).to_dict())
    return {
        "cache_dir": str(cache_dir),
        "skip_clone": skip_clone,
        "requested_count": len(sources),
        "records": records,
        "blockers": [blocker for record in records for blocker in record.get("blockers", [])],
    }


def render_reference_repo_report(summary: dict) -> str:
    """Render a Markdown report from repository inspection summary."""

    lines = [
        "# Reference Repository Inspection",
        "",
        f"- Cache directory: `{summary.get('cache_dir')}`",
        f"- Skip clone: `{summary.get('skip_clone')}`",
        f"- Repository count: {summary.get('requested_count', 0)}",
        "",
    ]
    for record in summary.get("records", []):
        lines.extend(
            [
                f"## {record.get('name')}",
                "",
                f"- Source: `{record.get('source')}`",
                f"- Local path: `{record.get('local_path')}`",
                f"- Status: `{record.get('status')}`",
                f"- Commit: `{record.get('commit')}`",
                f"- Blockers: {', '.join(record.get('blockers') or ['none'])}",
                "",
                "### Candidate Entrypoints",
                "",
            ]
        )
        entrypoints = record.get("entrypoints") or []
        lines.extend([f"- `{item}`" for item in entrypoints] or ["- none found"])
        lines.extend(["", "### Relevant Files", ""])
        files = record.get("files") or []
        lines.extend([f"- `{item}`" for item in files[:40]] or ["- none found"])
        lines.append("")
    return "\n".join(lines)


def _configured_sources(settings: dict) -> list[str]:
    """Return configured reference repository sources."""

    configured = settings.get("reference_repos") or []
    if isinstance(configured, str):
        configured = [configured]
    sources = [str(item).strip() for item in configured if str(item).strip()]
    return sources or list(DEFAULT_REFERENCE_REPOS)


def _inspect_one_source(cache_dir: Path, source: str, skip_clone: bool) -> ReferenceRepoRecord:
    """Inspect one source, cloning when permitted."""

    name = _repo_name(source)
    local_path = cache_dir / name
    blockers: list[str] = []
    notes: list[str] = []

    if skip_clone and not local_path.exists():
        blockers.append("clone skipped and local repository is absent")
        return ReferenceRepoRecord(
            name=name,
            source=source,
            local_path=str(local_path),
            status="blocked",
            blockers=blockers,
        )

    if not local_path.exists():
        if not _is_allowed_public_git_source(source):
            blockers.append("source is not an allowed public Git URL")
            return ReferenceRepoRecord(name, source, str(local_path), "blocked", blockers=blockers)
        clone_result = subprocess.run(
            ["git", "clone", "--depth", "1", source, str(local_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if clone_result.returncode != 0:
            blockers.append((clone_result.stderr or clone_result.stdout or "git clone failed")[-1000:])
            return ReferenceRepoRecord(name, source, str(local_path), "blocked", blockers=blockers)
        notes.append("cloned with --depth 1")
    elif (local_path / ".git").exists() and not skip_clone:
        fetch_result = subprocess.run(
            ["git", "-C", str(local_path), "fetch", "--depth", "1", "origin"],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if fetch_result.returncode != 0:
            notes.append("fetch failed; inspected existing checkout")

    if not local_path.exists():
        blockers.append("local path does not exist after clone step")
        return ReferenceRepoRecord(name, source, str(local_path), "blocked", blockers=blockers)

    commit = _git_commit(local_path)
    files = _relevant_files(local_path)
    entrypoints = _entrypoint_candidates(local_path, files)
    return ReferenceRepoRecord(
        name=name,
        source=source,
        local_path=str(local_path),
        status="succeeded" if not blockers else "blocked",
        commit=commit,
        files=files,
        entrypoints=entrypoints,
        blockers=blockers,
        notes=notes,
    )


def _repo_name(source: str) -> str:
    """Create a stable local repository name from URL or short name."""

    parsed = urlparse(source)
    if parsed.path:
        name = parsed.path.rstrip("/").split("/")[-1]
    else:
        name = source.rstrip("/").split("/")[-1]
    name = re.sub(r"\.git$", "", name)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) or "reference_repo"


def _is_allowed_public_git_source(source: str) -> bool:
    """Return whether a source is safe for automatic public cloning."""

    parsed = urlparse(source)
    return parsed.scheme in {"https", "http"} and parsed.netloc in {
        "github.com",
        "gitlab.com",
        "huggingface.co",
    }


def _git_commit(path: Path) -> str | None:
    """Read current git commit for a checkout."""

    if not (path / ".git").exists():
        return None
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _relevant_files(path: Path) -> list[str]:
    """Find compact relevant file paths for model adaptation inspection."""

    patterns = {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "README.md",
        "LICENSE",
        "LICENSE.md",
    }
    files: list[str] = []
    for candidate in sorted(path.rglob("*")):
        if not candidate.is_file():
            continue
        rel = str(candidate.relative_to(path))
        parts = set(candidate.parts)
        if {".git", "__pycache__", ".venv"} & parts:
            continue
        lower = rel.lower()
        if candidate.name in patterns or any(term in lower for term in ["train", "finetune", "fine_tune", "lora", "predict", "infer", "dataset", "adapter"]):
            files.append(rel)
        if len(files) >= 120:
            break
    return files


def _entrypoint_candidates(path: Path, files: list[str]) -> list[str]:
    """Find candidate executable entrypoints from relevant files."""

    candidates: list[str] = []
    for rel in files:
        lower = rel.lower()
        if lower.endswith(".py") and any(term in lower for term in ["train", "finetune", "fine_tune", "predict", "infer"]):
            candidates.append(rel)
    for script in ["pyproject.toml", "setup.py"]:
        if (path / script).exists() and script not in candidates:
            candidates.append(script)
    return candidates[:40]


# End of file: clones and inspects public reference repositories without executing foreign code.
