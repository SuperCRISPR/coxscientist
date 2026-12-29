from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class StructureRecord:
    problem_id: str
    problem_name: str
    conformer_id: int
    sequence_length: int
    cif_path: str
    generator: str
    dry_run_baseline: bool = True
    iteration: int = 1
    seed: int | None = None
    backend: str | None = None
    parameters: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StructureManifest:
    schema_version: str
    run_id: str
    records: list[StructureRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["records"] = [record.to_dict() for record in self.records]
        return payload


@dataclass(frozen=True)
class AtomRecord:
    atom_name: str
    residue_name: str
    chain_id: str
    residue_index: int
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class ValidationResult:
    cif_path: str
    valid: bool
    ca_count: int
    chain_count: int
    finite_coordinates: bool
    sequence_length_matches: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationMetrics:
    schema_version: str
    run_id: str
    problem_count: int
    conformer_count: int
    invalid_file_count: int
    validations: list[ValidationResult]
    pairwise_ca_rmsd: dict[str, list[float]]
    diversity_score: float = 0.0
    redundancy_rate: float = 0.0
    ca_clash_count: int = 0
    coordinate_range_max: float = 0.0
    proxy_score: float = 0.0

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["validations"] = [item.to_dict() for item in self.validations]
        return payload
