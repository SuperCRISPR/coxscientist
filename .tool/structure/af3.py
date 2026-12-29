from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
import shutil
import subprocess


AF3_ROOT = Path("/media/sshuser/ExtData1/data/AF3")
AF3_SOURCE_DIR = AF3_ROOT / "alphafold3"
AF3_MODELS_DIR = AF3_ROOT / "models"
AF3_DATABASES_DIR = AF3_ROOT / "public_databases"
AF3_INPUTS_DIR = AF3_ROOT / "inputs"
AF3_OUTPUTS_DIR = AF3_ROOT / "outputs"
AF3_LOGS_DIR = AF3_ROOT / "logs"


@dataclass(frozen=True)
class AF3DeploymentStatus:
    """Serializable AF3 deployment status.

    Inputs:
        None. Instances are built by `inspect_af3_deployment`.
    Outputs:
        Records local source, model, database, Docker, GPU, and disk status.
    """

    root: str
    source_dir: str
    models_dir: str
    databases_dir: str
    inputs_dir: str
    outputs_dir: str
    logs_dir: str
    source_present: bool
    source_commit: str | None
    model_parameters_present: bool
    database_present: bool
    docker_available: bool
    docker_usable: bool
    docker_image: str | None
    gpu_summary: str | None
    free_disk_gb: float | None
    blockers: list[str]

    def to_dict(self) -> dict:
        """Return the deployment status as a plain dictionary."""

        return asdict(self)


def af3_paths(settings: dict | None = None) -> dict[str, Path]:
    """Resolve AF3 deployment paths from settings and defaults.

    Inputs:
        settings: Optional run settings with AF3 path overrides.
    Outputs:
        Dictionary of resolved Path objects.
    """

    settings = settings or {}
    root = Path(settings.get("af3_root") or os.environ.get("AF3_ROOT") or AF3_ROOT)
    return {
        "root": root,
        "source_dir": Path(settings.get("af3_source_dir") or os.environ.get("AF3_SOURCE_DIR") or root / "alphafold3"),
        "models_dir": Path(settings.get("af3_models_dir") or os.environ.get("AF3_MODELS_DIR") or root / "models"),
        "databases_dir": Path(settings.get("af3_databases_dir") or os.environ.get("AF3_DATABASES_DIR") or root / "public_databases"),
        "inputs_dir": Path(settings.get("af3_inputs_dir") or os.environ.get("AF3_INPUTS_DIR") or root / "inputs"),
        "outputs_dir": Path(settings.get("af3_outputs_dir") or os.environ.get("AF3_OUTPUTS_DIR") or root / "outputs"),
        "logs_dir": Path(settings.get("af3_logs_dir") or os.environ.get("AF3_LOGS_DIR") or root / "logs"),
    }


def ensure_af3_layout(settings: dict | None = None) -> dict[str, Path]:
    """Create the AF3 deployment directory layout.

    Inputs:
        settings: Optional run settings with AF3 path overrides.
    Outputs:
        Resolved path dictionary.
    """

    paths = af3_paths(settings)
    for key, path in paths.items():
        if key != "source_dir":
            path.mkdir(parents=True, exist_ok=True)
    return paths


def inspect_af3_deployment(settings: dict | None = None) -> AF3DeploymentStatus:
    """Inspect local AF3 source, model, database, Docker, GPU, and disk readiness.

    Inputs:
        settings: Optional run settings with AF3 path and image overrides.
    Outputs:
        AF3DeploymentStatus with blockers suitable for run artifacts.
    """

    settings = settings or {}
    paths = ensure_af3_layout(settings)
    source_commit = _git_commit(paths["source_dir"])
    docker_image = str(settings.get("af3_docker_image") or os.environ.get("AF3_DOCKER_IMAGE") or "alphafold3")
    docker_available = shutil.which("docker") is not None
    docker_usable = _docker_usable() if docker_available else False
    status = AF3DeploymentStatus(
        root=str(paths["root"]),
        source_dir=str(paths["source_dir"]),
        models_dir=str(paths["models_dir"]),
        databases_dir=str(paths["databases_dir"]),
        inputs_dir=str(paths["inputs_dir"]),
        outputs_dir=str(paths["outputs_dir"]),
        logs_dir=str(paths["logs_dir"]),
        source_present=(paths["source_dir"] / "run_alphafold.py").exists(),
        source_commit=source_commit,
        model_parameters_present=_has_model_parameters(paths["models_dir"]),
        database_present=_has_databases(paths["databases_dir"]),
        docker_available=docker_available,
        docker_usable=docker_usable,
        docker_image=docker_image,
        gpu_summary=_gpu_summary(),
        free_disk_gb=_free_disk_gb(paths["root"]),
        blockers=[],
    )
    blockers = []
    if not status.source_present:
        blockers.append("AF3 source is missing; clone google-deepmind/alphafold3 into source_dir.")
    if not status.model_parameters_present:
        blockers.append("AF3 model parameters are missing; obtain the official authorized archive from Google and place it under models_dir.")
    if not status.database_present:
        blockers.append("AF3 public databases are missing; configure a populated database directory or provision enough disk for the official download.")
    if not status.docker_available and not settings.get("af3_command"):
        blockers.append("Docker is unavailable and no af3_command override is configured.")
    if status.docker_available and not status.docker_usable and not settings.get("af3_command"):
        blockers.append("Docker is installed but not usable by the current user; check Docker daemon/socket permissions or configure af3_command.")
    return AF3DeploymentStatus(**{**status.to_dict(), "blockers": blockers})


def write_af3_input(problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> Path:
    """Write an AlphaFold 3 JSON input for one monomer sequence.

    Inputs:
        problem_id: Competition problem ID.
        sequence: Amino-acid sequence.
        conformer_id: One-based conformer index.
        seed: AF3 model seed.
        settings: Run settings with AF3 input directory configuration.
    Outputs:
        Path to the generated JSON input.
    """

    paths = ensure_af3_layout(settings)
    input_path = paths["inputs_dir"] / f"{problem_id}_conf{conformer_id}_seed{seed}.json"
    payload = {
        "name": f"{problem_id}_conf{conformer_id}",
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": sequence,
                }
            }
        ],
        "modelSeeds": [seed],
        "dialect": "alphafold3",
        "version": 1,
    }
    input_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return input_path


def run_af3_inference(input_path: Path, settings: dict) -> Path:
    """Run configured AF3 inference and return the produced CIF path.

    Inputs:
        input_path: AF3 JSON input file.
        settings: Run settings with AF3 command or Docker options.
    Outputs:
        Path to a generated `.cif` file.
    """

    status = inspect_af3_deployment(settings)
    if status.blockers:
        raise RuntimeError("AF3 deployment is not ready: " + "; ".join(status.blockers))
    command = settings.get("af3_command") or os.environ.get("AF3_COMMAND")
    if command:
        _run_command([command, str(input_path)], status.logs_dir)
    else:
        _run_docker(input_path, settings, status)
    output_dir = Path(status.outputs_dir)
    candidates = sorted(output_dir.rglob("*.cif")) + sorted(output_dir.rglob("*.mmcif"))
    if not candidates:
        raise FileNotFoundError(f"AF3 completed but no CIF/mmCIF output was found under {output_dir}")
    return candidates[-1]


def _run_docker(input_path: Path, settings: dict, status: AF3DeploymentStatus) -> None:
    """Run official AF3 through Docker using mounted deployment directories."""

    image = status.docker_image or "alphafold3"
    paths = af3_paths(settings)
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "-v",
        f"{paths['inputs_dir']}:/root/af_input",
        "-v",
        f"{paths['outputs_dir']}:/root/af_output",
        "-v",
        f"{paths['models_dir']}:/root/models",
        "-v",
        f"{paths['databases_dir']}:/root/public_databases",
        image,
        "python",
        "run_alphafold.py",
        f"--json_path=/root/af_input/{input_path.name}",
        "--model_dir=/root/models",
        "--db_dir=/root/public_databases",
        "--output_dir=/root/af_output",
    ]
    _run_command(command, status.logs_dir)


def _run_command(command: list[str], logs_dir: str) -> None:
    """Run a command and persist stdout/stderr under the AF3 logs directory."""

    logs = Path(logs_dir)
    logs.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    (logs / "last_af3_stdout.log").write_text(result.stdout, encoding="utf-8")
    (logs / "last_af3_stderr.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"AF3 command failed with exit code {result.returncode}; see {logs}")


def _has_model_parameters(path: Path) -> bool:
    return any(path.glob("*.npz")) or any(path.glob("*.pt")) or any(path.glob("*.ckpt")) or any(path.glob("*.bin"))


def _has_databases(path: Path) -> bool:
    if not path.exists():
        return False
    return any(child.is_file() for child in path.rglob("*"))


def _git_commit(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except Exception:
        return None


def _gpu_summary() -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def _docker_usable() -> bool:
    """Return whether the current user can talk to the Docker daemon."""

    try:
        result = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
        return result.returncode == 0
    except Exception:
        return False


def _free_disk_gb(path: Path) -> float | None:
    try:
        usage = shutil.disk_usage(path if path.exists() else path.parent)
    except Exception:
        return None
    return round(usage.free / (1024**3), 2)


# End of file: AF3 deployment inspection, input writing, and inference boundary.
