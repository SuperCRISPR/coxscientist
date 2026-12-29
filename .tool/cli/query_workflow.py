from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / ".tool"))
    sys.path.insert(0, str(repo_root))
    from venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)
else:
    repo_root = Path(__file__).resolve().parents[2]
    from project_tool.venv_guard import ensure_workspace_venv

    ensure_workspace_venv(repo_root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Query a Temporal workflow for a research run.")
    parser.add_argument("--run-id", required=True)
    parser.parse_args()
    raise SystemExit("Temporal workflow support is planned for Phase 4 and is not implemented in the local MVP.")


if __name__ == "__main__":
    raise SystemExit(main())


# End of file: placeholder Temporal query CLI that still enforces workspace `.venv`.
