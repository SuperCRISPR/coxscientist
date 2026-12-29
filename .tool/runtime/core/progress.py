from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import time
from typing import Callable

from project_tool.runtime.core.agent_log import append_agent_log
from project_tool.runtime.core.status import update_status
from project_tool.runtime.core.time import utc_now


PROGRESS_HEARTBEAT_SECONDS = 60


@dataclass
class ProgressEvent:
    """Serializable progress event for terminal and run status updates.

    Args:
        run_id: Active run identifier.
        iteration: Current iteration number, when known.
        agent: Agent or stage producing the progress event.
        stage_step: Current high-level step inside the Agent.
        message: Human-readable progress message.
        elapsed_seconds: Seconds elapsed for the current step.
        eta_seconds: Estimated seconds remaining, when known.
        eta_status: `estimated`, `unknown`, or `not_applicable`.
        details: Additional machine-readable progress fields.

    Returns:
        ProgressEvent instances are converted to dictionaries for logging.
    """

    run_id: str
    iteration: int | None
    agent: str
    stage_step: str
    message: str
    elapsed_seconds: float | None = None
    eta_seconds: float | None = None
    eta_status: str = "unknown"
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary for this event.

        Args:
            None.

        Returns:
            Dictionary containing progress event fields.
        """

        return {
            "run_id": self.run_id,
            "iteration": self.iteration,
            "agent": self.agent,
            "stage_step": self.stage_step,
            "message": self.message,
            "elapsed_seconds": round(self.elapsed_seconds, 3) if self.elapsed_seconds is not None else None,
            "eta_seconds": round(self.eta_seconds, 3) if self.eta_seconds is not None else None,
            "eta_status": self.eta_status,
            "details": self.details,
            "timestamp": utc_now(),
        }


class ProgressReporter:
    """Report workflow progress to terminal, status.json, agent log, and JSONL.

    Args:
        ctx: Run context with run paths and current settings.
        agent: Agent or stage name for emitted events.
        iteration: Optional iteration override.

    Returns:
        A reporter used by stages and long-running command wrappers.
    """

    def __init__(self, ctx, agent: str, iteration: int | None = None) -> None:
        self.ctx = ctx
        self.agent = agent
        if iteration is None:
            try:
                iteration = int(ctx.load_run_settings().get("current_iteration", 1))
            except Exception:
                iteration = None
        self.iteration = iteration
        self.jsonl_path = ctx.run_dir / "artifacts" / "progress" / "events.jsonl"

    def emit(
        self,
        stage_step: str,
        message: str,
        *,
        elapsed_seconds: float | None = None,
        eta_seconds: float | None = None,
        eta_status: str = "unknown",
        details: dict | None = None,
    ) -> ProgressEvent:
        """Emit one progress event.

        Args:
            stage_step: Current step label.
            message: Human-readable message printed to terminal.
            elapsed_seconds: Optional elapsed seconds.
            eta_seconds: Optional ETA seconds.
            eta_status: ETA status label.
            details: Optional machine-readable metadata.

        Returns:
            The emitted ProgressEvent.
        """

        event = ProgressEvent(
            run_id=self.ctx.run_id,
            iteration=self.iteration,
            agent=self.agent,
            stage_step=stage_step,
            message=message,
            elapsed_seconds=elapsed_seconds,
            eta_seconds=eta_seconds,
            eta_status=eta_status,
            details=details or {},
        )
        payload = event.to_dict()
        print(_format_terminal_event(payload), flush=True)
        append_agent_log(self.ctx.agent_log_path, self.agent, "progress", f"{stage_step}: {message}")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        update_status(
            self.ctx.status_path,
            current_agent=self.agent,
            current_stage=self.agent,
            current_stage_step=stage_step,
            current_iteration=self.iteration,
            last_progress_at=payload["timestamp"],
            last_progress_message=message,
            last_progress_eta_status=eta_status,
            last_progress_eta_seconds=payload["eta_seconds"],
        )
        return event


def run_with_progress(
    command: list[str],
    *,
    cwd: Path,
    env: dict,
    reporter: ProgressReporter,
    stage_step: str,
    stdin_text: str | None = None,
    timeout: int | None = None,
    log_path: Path | None = None,
    eta_parser: Callable[[Path | None, float], tuple[float | None, str, str | None]] | None = None,
) -> int:
    """Run a subprocess with mandatory 60-second heartbeat progress.

    Args:
        command: Command argv to execute.
        cwd: Working directory.
        env: Subprocess environment.
        reporter: Progress reporter used for terminal/status updates.
        stage_step: Step label for progress events.
        stdin_text: Optional text passed to process stdin at start.
        timeout: Optional timeout in seconds.
        log_path: Optional combined stdout/stderr log path.
        eta_parser: Optional parser that derives ETA from a log file.

    Returns:
        Process return code.

    Raises:
        RuntimeError: If the process times out or cannot be started.
    """

    start = time.monotonic()
    deadline = start + timeout if timeout and timeout > 0 else None
    rendered = " ".join(command)
    reporter.emit(stage_step, f"started command: {rendered}", elapsed_seconds=0.0, eta_status="unknown", details={"command": command})
    log_handle = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("a", encoding="utf-8")
            log_handle.write(f"$ {rendered}\n")
            log_handle.flush()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            text=True,
            stdin=subprocess.PIPE if stdin_text is not None else None,
            stdout=log_handle or subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        if stdin_text is not None and process.stdin is not None:
            process.stdin.write(stdin_text)
            process.stdin.close()
        next_heartbeat = time.monotonic() + PROGRESS_HEARTBEAT_SECONDS
        while True:
            returncode = process.poll()
            now = time.monotonic()
            elapsed = now - start
            if returncode is not None:
                if log_handle is not None:
                    log_handle.write(f"returncode={returncode}\n")
                    log_handle.flush()
                reporter.emit(
                    stage_step,
                    f"finished command returncode={returncode}: {rendered}",
                    elapsed_seconds=elapsed,
                    eta_status="not_applicable",
                    details={"command": command, "returncode": returncode, "log_path": str(log_path) if log_path else None},
                )
                return int(returncode)
            if deadline is not None and now >= deadline:
                process.kill()
                if log_handle is not None:
                    log_handle.write(f"timeout_seconds={timeout}\n")
                    log_handle.flush()
                raise RuntimeError(f"command timed out after {timeout} seconds: {rendered}")
            if now >= next_heartbeat:
                eta_seconds = None
                eta_status = "unknown"
                eta_message = None
                if eta_parser is not None:
                    eta_seconds, eta_status, eta_message = eta_parser(log_path, elapsed)
                reporter.emit(
                    stage_step,
                    eta_message or f"running command: {rendered}",
                    elapsed_seconds=elapsed,
                    eta_seconds=eta_seconds,
                    eta_status=eta_status,
                    details={"command": command, "timeout_seconds": timeout, "log_path": str(log_path) if log_path else None},
                )
                next_heartbeat = now + PROGRESS_HEARTBEAT_SECONDS
            time.sleep(1.0)
    finally:
        if log_handle is not None:
            log_handle.close()


def _format_terminal_event(payload: dict) -> str:
    """Format one event for terminal display.

    Args:
        payload: Progress event dictionary.

    Returns:
        Single-line terminal message.
    """

    iter_part = f"iter={int(payload['iteration']):03d}" if payload.get("iteration") is not None else "iter=n/a"
    elapsed = payload.get("elapsed_seconds")
    elapsed_part = f"elapsed={_format_duration(elapsed)}" if elapsed is not None else "elapsed=n/a"
    eta = payload.get("eta_seconds")
    eta_status = payload.get("eta_status") or "unknown"
    eta_part = f"ETA={_format_duration(eta)}" if eta is not None else f"ETA={eta_status}"
    return (
        f"[workflow] {iter_part} agent={payload.get('agent')} step={payload.get('stage_step')} "
        f"{elapsed_part} {eta_part} message={payload.get('message')}"
    )


def _format_duration(value: float | int | None) -> str:
    """Format seconds as a compact duration string.

    Args:
        value: Duration in seconds.

    Returns:
        Human-readable duration.
    """

    if value is None:
        return "unknown"
    seconds = int(max(0, value))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


# End of file: mandatory workflow progress reporting and long-command runner.
