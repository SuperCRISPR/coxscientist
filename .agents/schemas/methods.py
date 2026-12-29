from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MethodCandidate:
    paper_id: str
    title: str
    method_family: str
    competition_relevance: int
    sequence_only_compatibility: int
    reproducibility: int
    single_gpu_feasibility: int
    data_compliance: int
    expected_gain: int
    implementation_cost: int
    total_score: int
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class IterationDecision:
    iteration: int
    selected_as_best: bool
    best_iteration: int
    next_generator_backend: str
    next_diversification_strength: float
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)
