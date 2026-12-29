from __future__ import annotations

import json
import math
from pathlib import Path

from project_agents.schemas.structures import EvaluationMetrics, StructureManifest, StructureRecord, ValidationResult
from project_tool.structure.mmcif import parse_mmcif_atoms


def load_structure_manifest(run_dir: Path, relative_path: str = "artifacts/structures/structure_manifest.json") -> StructureManifest:
    payload = json.loads((run_dir / relative_path).read_text(encoding="utf-8"))
    return StructureManifest(
        schema_version=payload["schema_version"],
        run_id=payload["run_id"],
        records=[StructureRecord(**record) for record in payload["records"]],
    )


def evaluate_manifest(run_dir: Path, manifest: StructureManifest) -> EvaluationMetrics:
    validations: list[ValidationResult] = []
    ca_by_problem: dict[str, list[list[tuple[float, float, float]]]] = {}
    all_ca: list[tuple[float, float, float]] = []
    ca_clashes = 0

    for record in manifest.records:
        path = run_dir / record.cif_path
        validation = validate_cif(path, record.sequence_length)
        validations.append(validation)
        if validation.valid:
            ca_atoms = [atom for atom in parse_mmcif_atoms(path) if atom.atom_name == "CA"]
            coords = [(atom.x, atom.y, atom.z) for atom in ca_atoms]
            ca_by_problem.setdefault(record.problem_id, []).append(coords)
            all_ca.extend(coords)
            ca_clashes += _ca_clash_count(coords)

    pairwise = {
        problem_id: _pairwise_rmsd(coords_list)
        for problem_id, coords_list in ca_by_problem.items()
    }
    all_pairwise = [value for values in pairwise.values() for value in values]
    diversity = _diversity_score(all_pairwise)
    redundancy = _redundancy_rate(all_pairwise)
    coordinate_range = _coordinate_range_max(all_ca)
    validity_score = 1.0 - (sum(1 for item in validations if not item.valid) / max(1, len(validations)))
    clash_penalty = min(0.5, ca_clashes / max(1, len(all_ca)))
    proxy_score = round(max(0.0, min(1.0, 0.5 * validity_score + 0.3 * diversity + 0.2 * (1.0 - redundancy) - clash_penalty)), 4)
    return EvaluationMetrics(
        schema_version="evaluation-metrics-v1",
        run_id=manifest.run_id,
        problem_count=len({record.problem_id for record in manifest.records}),
        conformer_count=len(manifest.records),
        invalid_file_count=sum(1 for item in validations if not item.valid),
        validations=validations,
        pairwise_ca_rmsd=pairwise,
        diversity_score=diversity,
        redundancy_rate=redundancy,
        ca_clash_count=ca_clashes,
        coordinate_range_max=coordinate_range,
        proxy_score=proxy_score,
    )


def validate_cif(path: Path, expected_sequence_length: int) -> ValidationResult:
    errors: list[str] = []
    if not path.exists():
        return ValidationResult(str(path), False, 0, 0, False, False, ["file does not exist"])
    text = path.read_text(encoding="utf-8")
    if "_atom_site" not in text:
        errors.append("missing _atom_site block")
    atoms = parse_mmcif_atoms(path)
    ca_atoms = [atom for atom in atoms if atom.atom_name == "CA"]
    chain_count = len({atom.chain_id for atom in atoms})
    finite = all(
        math.isfinite(value)
        for atom in atoms
        for value in (atom.x, atom.y, atom.z)
    )
    if not ca_atoms:
        errors.append("missing CA atoms")
    if chain_count != 1:
        errors.append(f"expected one chain, found {chain_count}")
    if not finite:
        errors.append("coordinates include NaN or Inf")
    sequence_matches = len(ca_atoms) == expected_sequence_length
    if not sequence_matches:
        errors.append(f"CA count {len(ca_atoms)} != sequence length {expected_sequence_length}")
    return ValidationResult(
        cif_path=str(path),
        valid=not errors,
        ca_count=len(ca_atoms),
        chain_count=chain_count,
        finite_coordinates=finite,
        sequence_length_matches=sequence_matches,
        errors=errors,
    )


def _pairwise_rmsd(coords_list: list[list[tuple[float, float, float]]]) -> list[float]:
    values: list[float] = []
    for i in range(len(coords_list)):
        for j in range(i + 1, len(coords_list)):
            a = coords_list[i]
            b = coords_list[j]
            if len(a) != len(b) or not a:
                continue
            total = 0.0
            for ca, cb in zip(a, b):
                total += (ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2 + (ca[2] - cb[2]) ** 2
            values.append(round(math.sqrt(total / len(a)), 4))
    return values


def _diversity_score(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return round(max(0.0, min(1.0, mean / 10.0)), 4)


def _redundancy_rate(values: list[float]) -> float:
    if not values:
        return 0.0
    redundant = sum(1 for value in values if value < 0.5)
    return round(redundant / len(values), 4)


def _ca_clash_count(coords: list[tuple[float, float, float]]) -> int:
    clashes = 0
    for i in range(len(coords)):
        for j in range(i + 2, len(coords)):
            distance = math.sqrt(
                (coords[i][0] - coords[j][0]) ** 2
                + (coords[i][1] - coords[j][1]) ** 2
                + (coords[i][2] - coords[j][2]) ** 2
            )
            if distance < 2.0:
                clashes += 1
    return clashes


def _coordinate_range_max(coords: list[tuple[float, float, float]]) -> float:
    if not coords:
        return 0.0
    xs = [coord[0] for coord in coords]
    ys = [coord[1] for coord in coords]
    zs = [coord[2] for coord in coords]
    return round(max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)), 4)
