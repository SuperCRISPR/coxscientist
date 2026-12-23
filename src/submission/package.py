from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json


def package_submission(run_dir: Path, dry_run: bool = True) -> Path:
    manifest_path = run_dir / "artifacts/structures/structure_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing structure manifest: {manifest_path}")
    agent_log = run_dir / "logs/agent.log"
    if not agent_log.exists():
        raise FileNotFoundError(f"missing agent.log: {agent_log}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_path = run_dir / "artifacts/submission/output.zip"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as archive:
        for record in manifest["records"]:
            source = run_dir / record["cif_path"]
            if not source.exists():
                raise FileNotFoundError(f"missing structure file: {source}")
            arcname = f"{record['problem_id']}_conf{record['conformer_id']}_pred.cif"
            archive.write(source, arcname)
        archive.write(agent_log, "agent.log")
    return output_path
