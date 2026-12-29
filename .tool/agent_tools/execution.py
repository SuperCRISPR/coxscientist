from __future__ import annotations

from pathlib import Path

from project_tool.active_learning.selection import build_md_query_batch
from project_tool.md.analysis import analyze_md_jobs
from project_tool.md.gromacs_runner import run_md_query_batch
from project_tool.md.protocol import build_protocol_bundle


def write_requirement_outputs(run_dir: str, constraints_md: str, checklist_md: str, policy_md: str) -> dict:
    """Write requirement artifacts requested by an SDK Agent.

    Inputs:
        run_dir: Path to the run directory.
        constraints_md: Markdown competition constraints.
        checklist_md: Markdown submission checklist.
        policy_md: Markdown forbidden-data policy.
    Outputs:
        Relative paths of the written artifacts.
    """

    root = Path(run_dir)
    targets = {
        "constraints": root / "artifacts" / "config" / "constraints.md",
        "checklist": root / "artifacts" / "config" / "submission_checklist.md",
        "policy": root / "artifacts" / "config" / "forbidden_data_policy.md",
    }
    targets["constraints"].parent.mkdir(parents=True, exist_ok=True)
    targets["constraints"].write_text(constraints_md, encoding="utf-8")
    targets["checklist"].write_text(checklist_md, encoding="utf-8")
    targets["policy"].write_text(policy_md, encoding="utf-8")
    return {key: str(path.relative_to(root)) for key, path in targets.items()}


def build_active_learning_batch(run_dir: str, iteration: int, settings: dict) -> dict:
    """Build an MD query batch for active learning.

    Inputs:
        run_dir: Path to the run directory.
        iteration: Current active-learning iteration.
        settings: Run settings controlling MD budget and protocol defaults.
    Outputs:
        Serializable MD query batch payload.
    """

    return build_md_query_batch(Path(run_dir), iteration, settings)


def build_md_protocol_bundle(run_dir: str, iteration: int, query_batch: dict, settings: dict | None = None) -> dict:
    """Build GROMACS protocol files for selected MD queries.

    Inputs:
        run_dir: Path to the run directory.
        iteration: Current active-learning iteration.
        query_batch: MD query batch payload.
        settings: Optional run settings with MD preflight thresholds.
    Outputs:
        Serializable protocol bundle payload.
    """

    return build_protocol_bundle(Path(run_dir), iteration, query_batch, settings=settings or {})


def run_gromacs_query_batch(run_dir: str, iteration: int, protocol_bundle: dict, settings: dict) -> dict:
    """Run real GROMACS jobs for a protocol bundle.

    Inputs:
        run_dir: Path to the run directory.
        iteration: Current active-learning iteration.
        protocol_bundle: MD protocol bundle payload.
        settings: Run settings including GROMACS command and library paths.
    Outputs:
        MD run summary payload.
    """

    return run_md_query_batch(Path(run_dir), iteration, protocol_bundle, settings)


def summarize_md_outputs(run_dir: str, iteration: int, md_run_summary: dict, protocol_bundle: dict, settings: dict) -> dict:
    """Analyze MD jobs and emit physical-label artifacts.

    Inputs:
        run_dir: Path to the run directory.
        iteration: Current active-learning iteration.
        md_run_summary: GROMACS run summary payload.
        protocol_bundle: MD protocol bundle payload.
        settings: Run settings used for analysis.
    Outputs:
        MD analysis summary payload.
    """

    return analyze_md_jobs(Path(run_dir), iteration, md_run_summary, protocol_bundle, settings)


# End of file: execution tools exposed to SDK Agent declarations.
