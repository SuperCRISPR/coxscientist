from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.artifact_io import register_artifact
from src.core.db import count_rows, latest_artifact_path
from src.core.run_context import RunContext
from src.core.status import update_status
from src.submission.package import package_submission


def run(args: argparse.Namespace) -> int:
    ctx = RunContext.from_cwd(args.run_id)
    ctx.ensure_layout()
    output_path = package_submission(ctx.run_dir, dry_run=args.dry_run)
    relative = output_path.relative_to(ctx.run_dir)
    register_artifact(
        ctx,
        "submission.package",
        str(relative),
        "SubmissionPackager",
    )
    update_status(
        ctx.status_path,
        submission_package=str(relative),
        artifact_count=count_rows(ctx.db_path, "artifacts"),
        latest_report=latest_artifact_path(ctx.db_path, "report"),
    )
    print(f"submission package: {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Package generated structures and agent.log into output.zip.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
