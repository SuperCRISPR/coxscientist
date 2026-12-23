from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from zipfile import ZipFile

from src.cli import package_submission, start_run
from src.evaluation.metrics import validate_cif


def test_structure_pipeline_generates_manifest_metrics_and_zip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo = Path(__file__).resolve().parents[1]
    args = Namespace(
        task_dir=str(repo / "Competition_topic/demo"),
        competition_md=str(repo / "Competition_topic/competition.md"),
        run_id="phase3atest",
        llm_mode="off",
        model=None,
        disable_tracing=False,
        pipeline="structure",
    )
    assert start_run.run(args) == 0
    run_dir = tmp_path / "runs/phase3atest"

    manifest_path = run_dir / "artifacts/structures/structure_manifest.json"
    metrics_path = run_dir / "artifacts/evaluation/metrics.json"
    assert manifest_path.exists()
    assert metrics_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["records"]
    assert records
    assert {record["problem_id"] for record in records} == {"1", "2", "3"}
    first = records[0]
    validation = validate_cif(run_dir / first["cif_path"], first["sequence_length"])
    assert validation.valid
    assert validation.ca_count == first["sequence_length"]

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["invalid_file_count"] == 0
    assert metrics["conformer_count"] == len(records)

    assert package_submission.run(Namespace(run_id="phase3atest", dry_run=True)) == 0
    output_zip = run_dir / "artifacts/submission/output.zip"
    assert output_zip.exists()
    with ZipFile(output_zip) as archive:
        names = set(archive.namelist())
    assert "agent.log" in names
    assert any(name.startswith("1_conf") and name.endswith("_pred.cif") for name in names)
    assert all(name.endswith(".cif") or name == "agent.log" for name in names)

