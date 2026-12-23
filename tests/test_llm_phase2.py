from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path

import pytest

from src.cli import start_run
from src.llm.runtime import LLMRequest, LLMRuntime, LLMSettings
from src.schemas.llm_outputs import RequirementDraft, coerce_requirement_draft


def _args(repo: Path, run_id: str, llm_mode: str) -> Namespace:
    return Namespace(
        task_dir=str(repo / "Competition_topic/demo"),
        competition_md=str(repo / "Competition_topic/competition.md"),
        run_id=run_id,
        llm_mode=llm_mode,
        model=None,
        disable_tracing=False,
    )


def test_llm_mode_off_records_fallback_metadata(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    assert start_run.run(_args(repo, "offrun", "off")) == 0
    message_line = (tmp_path / "runs/offrun/messages/agent_messages.jsonl").read_text(encoding="utf-8").splitlines()[0]
    payload = json.loads(message_line)
    assert payload["metadata"]["llm"]["llm_mode"] == "off"
    assert payload["metadata"]["llm"]["used_fallback"] is True


def test_optional_mode_falls_back_without_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    repo = Path(__file__).resolve().parents[1]
    assert start_run.run(_args(repo, "optionalrun", "optional")) == 0
    status = json.loads((tmp_path / "runs/optionalrun/status.json").read_text(encoding="utf-8"))
    assert status["status"] == "succeeded"
    assert status["llm_mode"] == "optional"
    assert "OPENAI_API_KEY" in status["last_llm_error"]


def test_required_mode_fails_without_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    repo = Path(__file__).resolve().parents[1]
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        start_run.run(_args(repo, "requiredrun", "required"))
    status = json.loads((tmp_path / "runs/requiredrun/status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"


def test_requirement_schema_validation_rejects_missing_forbidden_terms() -> None:
    draft = RequirementDraft(
        constraints_md="# Constraints",
        submission_checklist_md="# Checklist",
        forbidden_data_policy_md="# Policy\nNo forbidden terms here.",
    )
    with pytest.raises(ValueError, match="missing required terms"):
        coerce_requirement_draft(draft)


def test_runtime_off_does_not_call_openai() -> None:
    runtime = LLMRuntime(LLMSettings(mode="off"))
    response = runtime.generate_structured(
        LLMRequest(agent_name="TestAgent", instruction="x", context={}, output_schema=RequirementDraft),
        fallback=lambda reason: RequirementDraft(
            constraints_md="# C",
            submission_checklist_md="# S",
            forbidden_data_policy_md="# P\nMD trajectories\ncrystal structures\nNMR ensembles",
        ),
    )
    assert response.used_fallback is True
    assert response.fallback_reason == "llm_mode_off"
