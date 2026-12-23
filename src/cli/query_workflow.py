from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Query a Temporal workflow for a research run.")
    parser.add_argument("--run-id", required=True)
    parser.parse_args()
    raise SystemExit("Temporal workflow support is planned for Phase 4 and is not implemented in the local MVP.")


if __name__ == "__main__":
    raise SystemExit(main())
