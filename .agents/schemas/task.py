from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class ProteinTask:
    problem_id: str
    name: str
    sequence: str
    chain_count: int
    conformer_count: int
    source_file: str

    def to_dict(self) -> dict:
        return asdict(self)


def _extract_task(raw: dict, source_file: Path) -> ProteinTask:
    sequences = raw.get("sequences") or []
    if not sequences:
        raise ValueError(f"{source_file} has no sequences")
    protein_chain = sequences[0].get("proteinChain") or {}
    sequence = protein_chain.get("sequence")
    if not sequence:
        raise ValueError(f"{source_file} has no protein sequence")
    return ProteinTask(
        problem_id=source_file.stem,
        name=raw.get("name") or source_file.stem,
        sequence=sequence,
        chain_count=int(protein_chain.get("count", 1)),
        conformer_count=int(raw.get("conformer_count", 0)),
        source_file=str(source_file),
    )


def load_demo_tasks(task_dir: Path) -> list[ProteinTask]:
    tasks: list[ProteinTask] = []
    for path in sorted(task_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else [payload]
        for raw in records:
            tasks.append(_extract_task(raw, path))
    if not tasks:
        raise ValueError(f"no JSON tasks found in {task_dir}")
    return tasks

