from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from project_tool.md.preflight import summarize_rejection
from project_tool.md.preflight import validate_gro_box_for_solvation
from project_tool.runtime.core.progress import ProgressReporter, run_with_progress
from project_tool.runtime.core.run_context import RunContext
from project_tool.structure.mmcif import mmcif_to_pdb_text


class GromacsUnavailableError(RuntimeError):
    """Raised when the requested real GROMACS backend is unavailable."""


def run_md_query_batch(run_dir: Path, iteration: int, protocol_bundle: dict, settings: dict) -> dict:
    """Run selected MD jobs through real GROMACS commands.

    Inputs:
        run_dir: Run directory with candidate structures and protocol files.
        iteration: Active-learning iteration.
        protocol_bundle: Protocol manifest containing job definitions.
        settings: Run settings with `gmx_command` and execution options.

    Outputs:
        A serializable run summary with job status and output paths.
    """
    gmx = str(settings.get("gmx_command") or "gmx")
    jobs = protocol_bundle.get("jobs", [])
    if not jobs:
        summary = {
            "schema_version": "md-run-summary-v1",
            "iteration": iteration,
            "gmx_command": gmx,
            "job_count": 0,
            "candidate_count": 0,
            "succeeded_jobs": 0,
            "failed_jobs": 0,
            "skipped_jobs": 0,
            "resume_reused_jobs": 0,
            "protocol_rejected_job_count": protocol_bundle.get("rejected_job_count", 0),
            "protocol_rejected_jobs": protocol_bundle.get("rejected_jobs", []),
            "jobs": [],
        }
        summary_path = run_dir / "artifacts" / "md" / f"iter_{iteration:03d}" / "md_run_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    if shutil.which(gmx) is None:
        raise GromacsUnavailableError(f"GROMACS command not found: {gmx}")
    env = build_gromacs_env(settings)
    env["PROJECT_MD_WAIT_TIMEOUT_SECONDS"] = str(int(settings.get("md_wait_timeout_seconds", 172800)))
    verify_gromacs_available(gmx, env)
    run_id = run_dir.name
    reporter = ProgressReporter(RunContext(run_id=run_id, repo_root=run_dir.parents[1]), "GromacsJobAgent", iteration)
    resume_enabled = bool(settings.get("resume_from_interrupted_iteration")) and int(settings.get("resume_iteration", 0) or 0) == iteration
    job_summaries: list[dict] = []
    for job in jobs:
        skipped_followup = _skip_unpromoted_long_followup(run_dir, job, settings, job_summaries)
        if skipped_followup:
            job_summaries.append(skipped_followup)
            continue
        job_summaries.append(_run_one_job(run_dir, job, gmx, env, settings, reporter, resume_enabled=resume_enabled))
    summary = {
        "schema_version": "md-run-summary-v1",
        "iteration": iteration,
        "gmx_command": gmx,
        "job_count": len(job_summaries),
        "candidate_count": len({item.get("candidate_id") for item in job_summaries}),
        "succeeded_jobs": sum(1 for item in job_summaries if item["status"] == "succeeded"),
        "failed_jobs": sum(1 for item in job_summaries if item["status"] == "failed"),
        "skipped_jobs": sum(1 for item in job_summaries if item["status"] == "skipped"),
        "resume_reused_jobs": sum(1 for item in job_summaries if item.get("resume_reused_existing_outputs")),
        "protocol_rejected_job_count": protocol_bundle.get("rejected_job_count", 0),
        "protocol_rejected_jobs": protocol_bundle.get("rejected_jobs", []),
        "jobs": job_summaries,
    }
    summary_path = run_dir / "artifacts" / "md" / f"iter_{iteration:03d}" / "md_run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_gromacs_env(settings: dict) -> dict:
    """Build the subprocess environment for GROMACS commands.

    Inputs:
        settings: Run settings with optional `gmx_library_path`.

    Outputs:
        Environment dictionary with library paths applied.
    """
    env = os.environ.copy()
    library_path = (
        settings.get("gmx_library_path")
        or os.environ.get("GMX_LD_LIBRARY_PATH")
        or os.environ.get("GROMACS_LD_LIBRARY_PATH")
    )
    if library_path:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{library_path}:{existing}" if existing else str(library_path)
    return env


def verify_gromacs_available(gmx: str, env: dict) -> None:
    """Verify that GROMACS can start before launching expensive jobs.

    Inputs:
        gmx: GROMACS command path or name.
        env: Subprocess environment.

    Outputs:
        None; raises GromacsUnavailableError on failure.
    """
    completed = subprocess.run([gmx, "--version"], text=True, capture_output=True, env=env)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown startup failure"
        raise GromacsUnavailableError(f"GROMACS failed preflight: {detail}")


def _run_one_job(run_dir: Path, job: dict, gmx: str, env: dict, settings: dict, reporter: ProgressReporter, resume_enabled: bool = False) -> dict:
    job_dir = run_dir / job["job_dir"]
    inputs_dir = run_dir / job["inputs_dir"]
    gromacs_dir = run_dir / job["gromacs_dir"]
    analysis_dir = run_dir / job["analysis_dir"]
    gromacs_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    status_path = job_dir / "status.json"
    if resume_enabled:
        resumed = _resume_existing_success(status_path, run_dir)
        if resumed:
            return resumed
    try:
        md_job_id = job.get("md_job_id", job["candidate_id"])
        reporter.emit(
            "md_job_start",
            f"starting MD job {md_job_id}",
            details={"candidate_id": job.get("candidate_id"), "md_job_id": md_job_id, "replicate_id": job.get("replicate_id")},
        )
        start_pdb = inputs_dir / "start_structure.pdb"
        start_pdb.write_text(mmcif_to_pdb_text(run_dir / job["structure_path"]), encoding="utf-8")
        maxwarn = str(job["protocol"].get("grompp_maxwarn", 3))
        _run([gmx, "pdb2gmx", "-f", str(start_pdb), "-o", "processed.gro", "-p", "topol.top", "-ff", job["protocol"]["force_field"], "-water", job["protocol"]["water_model"], "-ignh"], gromacs_dir, env, reporter, f"{md_job_id}:pdb2gmx")
        _run([gmx, "editconf", "-f", "processed.gro", "-o", "boxed.gro", "-bt", job["protocol"]["box_type"], "-d", str(job["protocol"]["box_distance_nm"])], gromacs_dir, env, reporter, f"{md_job_id}:editconf")
        runtime_preflight = validate_gro_box_for_solvation(
            gromacs_dir / "boxed.gro",
            settings,
            protocol=job["protocol"],
            candidate_id=job["candidate_id"],
        )
        (inputs_dir / "runtime_solvation_preflight.json").write_text(
            json.dumps(runtime_preflight, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if not runtime_preflight["valid_for_md"]:
            raise RuntimeError(f"runtime solvation preflight failed: {summarize_rejection(runtime_preflight)}")
        _run([gmx, "solvate", "-cp", "boxed.gro", "-cs", "spc216.gro", "-o", "solvated.gro", "-p", "topol.top"], gromacs_dir, env, reporter, f"{md_job_id}:solvate")
        _run([gmx, "grompp", "-f", str(inputs_dir / "em.mdp"), "-c", "solvated.gro", "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", maxwarn], gromacs_dir, env, reporter, f"{md_job_id}:ions_grompp")
        if job["protocol"].get("neutralize", True):
            _run_with_input([gmx, "genion", "-s", "ions.tpr", "-o", "ionized.gro", "-p", "topol.top", "-pname", "NA", "-nname", "CL", "-neutral", "-conc", str(job["protocol"]["ion_concentration_molar"])], "SOL\n", gromacs_dir, env, reporter, f"{md_job_id}:genion")
            start_gro = "ionized.gro"
        else:
            start_gro = "solvated.gro"
        _run([gmx, "grompp", "-f", str(inputs_dir / "em.mdp"), "-c", start_gro, "-p", "topol.top", "-o", "em.tpr", "-maxwarn", maxwarn], gromacs_dir, env, reporter, f"{md_job_id}:em_grompp")
        _run([gmx, "mdrun", "-deffnm", "em"], gromacs_dir, env, reporter, f"{md_job_id}:em_mdrun")
        _run([gmx, "grompp", "-f", str(inputs_dir / "nvt.mdp"), "-c", "em.gro", "-r", "em.gro", "-p", "topol.top", "-o", "nvt.tpr", "-maxwarn", maxwarn], gromacs_dir, env, reporter, f"{md_job_id}:nvt_grompp")
        _run([gmx, "mdrun", "-deffnm", "nvt"], gromacs_dir, env, reporter, f"{md_job_id}:nvt_mdrun")
        if job["protocol"].get("run_npt", True):
            _run([gmx, "grompp", "-f", str(inputs_dir / "npt.mdp"), "-c", "nvt.gro", "-r", "nvt.gro", "-t", "nvt.cpt", "-p", "topol.top", "-o", "npt.tpr", "-maxwarn", maxwarn], gromacs_dir, env, reporter, f"{md_job_id}:npt_grompp")
            _run([gmx, "mdrun", "-deffnm", "npt"], gromacs_dir, env, reporter, f"{md_job_id}:npt_mdrun")
            production_start = ["-c", "npt.gro", "-t", "npt.cpt"]
        else:
            production_start = ["-c", "nvt.gro", "-t", "nvt.cpt"]
        _run([gmx, "grompp", "-f", str(inputs_dir / "md.mdp"), *production_start, "-p", "topol.top", "-o", "md.tpr", "-maxwarn", maxwarn], gromacs_dir, env, reporter, f"{md_job_id}:production_grompp")
        _run([gmx, "mdrun", "-deffnm", "md"], gromacs_dir, env, reporter, f"{md_job_id}:production_mdrun")
        result = {
            "candidate_id": job["candidate_id"],
            "md_job_id": md_job_id,
            "replicate_id": job.get("replicate_id"),
            "replicate_seed": job.get("replicate_seed"),
            "status": "succeeded",
            "job_dir": job["job_dir"],
            "gromacs_dir": job["gromacs_dir"],
            "analysis_dir": job["analysis_dir"],
            "outputs": _existing_outputs(gromacs_dir),
        }
    except Exception as exc:
        result = {
            "candidate_id": job["candidate_id"],
            "md_job_id": job.get("md_job_id", job["candidate_id"]),
            "replicate_id": job.get("replicate_id"),
            "replicate_seed": job.get("replicate_seed"),
            "status": "failed",
            "job_dir": job["job_dir"],
            "gromacs_dir": job["gromacs_dir"],
            "analysis_dir": job["analysis_dir"],
            "error": f"{type(exc).__name__}: {exc}",
            "outputs": _existing_outputs(gromacs_dir),
        }
    status_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _skip_unpromoted_long_followup(run_dir: Path, job: dict, settings: dict, prior_summaries: list[dict]) -> dict | None:
    """Skip long follow-up jobs unless their short screen has succeeded.

    Inputs:
        run_dir: Run directory containing existing MD job status files.
        job: Candidate job manifest.
        settings: Run settings; `md_auto_run_long_followup` can allow gated long runs.
        prior_summaries: Job summaries already produced in this invocation.

    Outputs:
        A skipped-job summary when the follow-up must not run yet, otherwise `None`.
    """

    if job.get("md_stage_id") != "long_followup":
        return None
    if not bool(settings.get("md_auto_run_long_followup", False)):
        return _skipped_long_followup(job, "md_auto_run_long_followup_disabled")
    upstream_job_id = str(job.get("upstream_md_job_id") or "")
    if not upstream_job_id:
        return _skipped_long_followup(job, "missing_upstream_short_screen_job")
    prior = next((item for item in prior_summaries if str(item.get("md_job_id")) == upstream_job_id), None)
    if prior is None:
        status_path = run_dir / "artifacts" / "md" / f"iter_{int(job.get('iteration', 0)):03d}" / f"job_{upstream_job_id}" / "status.json"
        prior = _read_json(status_path)
    if prior.get("status") != "succeeded":
        return _skipped_long_followup(job, f"upstream_short_screen_not_succeeded:{prior.get('status', 'missing')}")
    return None


def _skipped_long_followup(job: dict, reason: str) -> dict:
    """Build a skipped long-follow-up job summary.

    Inputs:
        job: Candidate job manifest.
        reason: Skip reason.

    Outputs:
        Serializable skipped job result.
    """

    return {
        "candidate_id": job["candidate_id"],
        "md_job_id": job.get("md_job_id", job["candidate_id"]),
        "replicate_id": job.get("replicate_id"),
        "replicate_seed": job.get("replicate_seed"),
        "md_stage_id": job.get("md_stage_id"),
        "md_stage_role": job.get("md_stage_role"),
        "upstream_md_job_id": job.get("upstream_md_job_id"),
        "status": "skipped",
        "skip_reason": reason,
        "job_dir": job["job_dir"],
        "gromacs_dir": job["gromacs_dir"],
        "analysis_dir": job["analysis_dir"],
        "outputs": {},
    }


def _read_json(path: Path) -> dict:
    """Read a JSON object from disk if available.

    Inputs:
        path: JSON path.

    Outputs:
        Parsed object or empty dictionary.
    """

    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _run(command: list[str], cwd: Path, env: dict, reporter: ProgressReporter, stage_step: str) -> None:
    _run_command(command, None, cwd, env, reporter, stage_step)


def _run_with_input(command: list[str], stdin_text: str, cwd: Path, env: dict, reporter: ProgressReporter, stage_step: str) -> None:
    _run_command(command, stdin_text, cwd, env, reporter, stage_step)


def _run_command(command: list[str], stdin_text: str | None, cwd: Path, env: dict, reporter: ProgressReporter, stage_step: str) -> None:
    """Run one GROMACS command while teeing output to a durable log.

    Inputs:
        command: Command argv.
        stdin_text: Optional standard input text.
        cwd: Working directory.
        env: Subprocess environment.
    Outputs:
        None. Raises RuntimeError on failure or timeout.
    """

    log_path = cwd / "commands.log"
    timeout = _command_timeout(env)
    completed_returncode = run_with_progress(
        command,
        cwd=cwd,
        env=env,
        reporter=reporter,
        stage_step=stage_step,
        stdin_text=stdin_text,
        timeout=timeout,
        log_path=log_path,
        eta_parser=_gromacs_eta_parser,
    )
    if completed_returncode != 0:
        raise RuntimeError(f"command failed ({completed_returncode}): {' '.join(command)}\n{_tail_file(log_path)}")


def _gromacs_eta_parser(log_path: Path | None, elapsed: float) -> tuple[float | None, str, str | None]:
    """Parse GROMACS logs for an ETA when possible.

    Inputs:
        log_path: Combined command log path.
        elapsed: Elapsed seconds.
    Outputs:
        ETA seconds, ETA status, and optional heartbeat message.
    """

    if log_path is None or not log_path.exists():
        return None, "unknown", None
    tail = _tail_file(log_path, 8000)
    for marker in ["Remaining runtime:", "Will finish"]:
        if marker in tail:
            return None, "unknown", f"running GROMACS command; {marker} present in log"
    return None, "unknown", "running GROMACS command; ETA=unknown"


def _resume_existing_success(status_path: Path, run_dir: Path) -> dict | None:
    """Reuse an already completed MD job during interrupted-run resume.

    Inputs:
        status_path: Existing job status path.
        run_dir: Active run directory used to validate output paths.
    Outputs:
        Existing successful job result with a resume marker, or None.
    """

    if not status_path.exists():
        return None
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if payload.get("status") != "succeeded":
        return None
    outputs = payload.get("outputs", {})
    required = ["md.xtc", "md.edr", "md.tpr"]
    for name in required:
        relative_path = outputs.get(name)
        if not relative_path:
            return None
        output_path = run_dir / str(relative_path)
        if not output_path.exists() or not output_path.is_file():
            return None
    payload = dict(payload)
    payload["resume_reused_existing_outputs"] = True
    payload["resume_status_path"] = str(status_path.relative_to(run_dir))
    return payload


def _append_command_log(cwd: Path, command: list[str], completed: subprocess.CompletedProcess) -> None:
    log_path = cwd / "commands.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(command)}\n")
        handle.write(f"returncode={completed.returncode}\n")
        if completed.stdout:
            handle.write("[stdout]\n" + completed.stdout[-4000:] + "\n")
        if completed.stderr:
            handle.write("[stderr]\n" + completed.stderr[-4000:] + "\n")


def _append_timeout_log(cwd: Path, command: list[str], exc: subprocess.TimeoutExpired) -> None:
    """Append timeout details to the GROMACS command log.

    Inputs:
        cwd: Job working directory.
        command: Timed-out command.
        exc: Timeout exception.
    Outputs:
        None. The command log is appended.
    """

    log_path = cwd / "commands.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(command)}\n")
        handle.write(f"timeout_seconds={exc.timeout}\n")
        if exc.stdout:
            handle.write("[stdout]\n" + _tail_text(exc.stdout) + "\n")
        if exc.stderr:
            handle.write("[stderr]\n" + _tail_text(exc.stderr) + "\n")


def _command_timeout(env: dict) -> int | None:
    """Return the configured per-command MD timeout.

    Inputs:
        env: Subprocess environment.
    Outputs:
        Timeout seconds, or None for indefinite wait.
    """

    value = int(env.get("PROJECT_MD_WAIT_TIMEOUT_SECONDS", "172800") or 0)
    return value if value > 0 else None


def _tail_text(value: str | bytes, limit: int = 4000) -> str:
    """Return a short tail of subprocess output.

    Inputs:
        value: Text or bytes output.
        limit: Maximum trailing characters.
    Outputs:
        Text tail.
    """

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[-limit:]
    return value[-limit:]


def _tail_file(path: Path, limit: int = 4000) -> str:
    """Return the tail of a text file for command diagnostics.

    Inputs:
        path: Text file path.
        limit: Maximum trailing characters.
    Outputs:
        Tail text or an empty string.
    """

    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[-limit:]


def _existing_outputs(gromacs_dir: Path) -> dict:
    names = ["em.gro", "nvt.gro", "npt.gro", "md.xtc", "md.edr", "md.tpr", "md.log", "topol.top", "commands.log"]
    run_dir = gromacs_dir.parents[4]
    return {name: str((gromacs_dir / name).relative_to(run_dir)) for name in names if (gromacs_dir / name).exists()}


# End of file: executes real GROMACS MD jobs and records command-level status.
