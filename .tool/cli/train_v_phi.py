from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / ".tool"))
    sys.path.insert(0, str(repo_root))
    from venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
    from agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded
else:
    repo_root = Path(__file__).resolve().parents[2]
    from project_tool.venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
    from project_tool.agent_loader import ensure_project_agents_loaded, ensure_project_tool_loaded

ensure_project_tool_loaded()
ensure_project_agents_loaded()

from project_tool.training.v_phi_local_trainer import train_local_v_phi_model  # noqa: E402


def run(args: argparse.Namespace) -> int:
    """Launch the configured V_phi training backend.

    Args:
        args: Parsed CLI arguments forwarded from the workflow stage.

    Returns:
        Process exit code from the backend command or local trainer.
    """

    backend_command = os.environ.get("V_PHI_TRAINER_COMMAND") or os.environ.get("V_PHI_TRAINER_ENTRYPOINT")
    if not backend_command:
        print("[train_v_phi] backend=repo_local_v_phi_model", file=sys.stderr)
        result = train_local_v_phi_model(
            training_data=args.training_data,
            output_model=args.output_model,
            output_metrics=args.output_metrics,
        )
        return int(result.get("exit_code", 4))
    forwarded_arguments = [
        "--training-data",
        args.training_data,
        "--output-model",
        args.output_model,
    ]
    if args.output_metrics:
        forwarded_arguments.extend(["--output-metrics", args.output_metrics])
    resolved_command = " ".join(
        [backend_command]
        + [shlex.quote(argument) for argument in forwarded_arguments]
    )
    print(f"[train_v_phi] backend={backend_command}", file=sys.stderr)
    print(f"[train_v_phi] resolved={resolved_command}", file=sys.stderr)
    completed = subprocess.run(
        ["bash", "-lc", resolved_command],
        cwd=Path(os.environ.get("RUN_DIR", repo_root)),
        env=os.environ.copy(),
        check=False,
    )
    return completed.returncode


def main() -> int:
    """Parse CLI arguments and execute the V_phi training wrapper."""

    parser = argparse.ArgumentParser(description="Launch the project-standard V_phi training backend.")
    parser.add_argument("--training-data", required=True)
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--output-metrics", default=None)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: standard V_phi training wrapper with repo-local default and optional external backend.
