from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import os
import subprocess
import tempfile
import urllib.request

from src.structure.mmcif import generate_baseline_mmcif
from src.structure.mmcif import perturb_mmcif_coordinates


@dataclass(frozen=True)
class GeneratedStructure:
    cif_text: str
    generator: str
    dry_run_baseline: bool
    parameters: dict = field(default_factory=dict)


class StructureBackend:
    name = "base"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        raise NotImplementedError


class BaselineBackend(StructureBackend):
    name = "baseline"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        strength = float(settings.get("diversification_strength", 1.0))
        cif = generate_baseline_mmcif(problem_id, sequence, conformer_id + int(strength * 10))
        return GeneratedStructure(
            cif_text=cif,
            generator="deterministic_ca_backbone_baseline",
            dry_run_baseline=True,
            parameters={"diversification_strength": strength},
        )


class ESMFoldBackend(StructureBackend):
    name = "esmfold"

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        command = settings.get("esmfold_command") or os.environ.get("ESMFOLD_COMMAND")
        if not command:
            raise RuntimeError("ESMFOLD_COMMAND is not set; install/configure a local ESMFold runner or use --generator-backend baseline")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fasta = tmp_path / f"{problem_id}_conf{conformer_id}.fasta"
            output_dir = tmp_path / "out"
            output_dir.mkdir()
            fasta.write_text(f">{problem_id}_conf{conformer_id}\n{sequence}\n", encoding="utf-8")
            subprocess.run(
                [command, "--fasta", str(fasta), "--output-dir", str(output_dir), "--seed", str(seed)],
                check=True,
                capture_output=True,
                text=True,
            )
            candidates = sorted(output_dir.glob("*.cif"))
            if not candidates:
                raise FileNotFoundError(f"ESMFold command completed but produced no .cif in {output_dir}")
            cif = candidates[0].read_text(encoding="utf-8")
        return GeneratedStructure(
            cif_text=cif,
            generator="external_esmfold_command",
            dry_run_baseline=False,
            parameters={"command": command, "seed": seed},
        )


class AlphaFoldDBBackend(StructureBackend):
    name = "afdb"

    def __init__(self) -> None:
        self.fallback = BaselineBackend()

    def generate(self, problem_id: str, sequence: str, conformer_id: int, seed: int, settings: dict) -> GeneratedStructure:
        accession = _afdb_accession(problem_id, settings)
        if not accession:
            generated = self.fallback.generate(problem_id, sequence, conformer_id, seed, settings)
            return GeneratedStructure(
                cif_text=generated.cif_text,
                generator="afdb_missing_accession_fallback_baseline",
                dry_run_baseline=True,
                parameters={**generated.parameters, "fallback_reason": "missing AFDB accession mapping"},
            )
        try:
            cif, metadata = _download_afdb_cif(accession, settings)
        except Exception as exc:
            generated = self.fallback.generate(problem_id, sequence, conformer_id, seed, settings)
            return GeneratedStructure(
                cif_text=generated.cif_text,
                generator="afdb_download_failed_fallback_baseline",
                dry_run_baseline=True,
                parameters={**generated.parameters, "accession": accession, "fallback_reason": f"{type(exc).__name__}: {exc}"},
            )
        strength = float(settings.get("diversification_strength", 1.0))
        perturbed = perturb_mmcif_coordinates(cif, conformer_id=conformer_id, strength=strength)
        return GeneratedStructure(
            cif_text=perturbed,
            generator="alphafold_db_initial_model",
            dry_run_baseline=False,
            parameters={
                "accession": accession,
                "seed": seed,
                "diversification_strength": strength,
                **metadata,
            },
        )


def build_structure_backend(name: str) -> StructureBackend:
    if name == "baseline":
        return BaselineBackend()
    if name == "esmfold":
        return ESMFoldBackend()
    if name == "afdb":
        return AlphaFoldDBBackend()
    raise ValueError(f"unknown generator backend {name}; expected baseline, esmfold, or afdb")


def _afdb_accession(problem_id: str, settings: dict) -> str | None:
    mapping = settings.get("afdb_accession_map") or {}
    path = settings.get("afdb_accession_map_path") or os.environ.get("AFDB_ACCESSION_MAP")
    if path:
        candidate = Path(path)
        if candidate.exists():
            mapping = json.loads(candidate.read_text(encoding="utf-8"))
        else:
            try:
                mapping = json.loads(path)
            except json.JSONDecodeError:
                mapping = mapping or {}
    accession = mapping.get(problem_id) or mapping.get(str(problem_id))
    return str(accession) if accession else None


def _download_afdb_cif(accession: str, settings: dict) -> tuple[str, dict]:
    cache_dir = Path(settings.get("afdb_cache_dir") or ".cache/afdb")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{accession}.cif"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8"), {"source": "cache", "cache_path": str(cache_path)}

    metadata_url = f"https://alphafold.ebi.ac.uk/api/prediction/{accession}"
    timeout = int(settings.get("afdb_timeout_seconds", 30))
    with urllib.request.urlopen(metadata_url, timeout=timeout) as response:
        metadata_payload = json.loads(response.read().decode("utf-8"))
    if not metadata_payload:
        raise FileNotFoundError(f"no AlphaFold DB prediction metadata for {accession}")
    first = metadata_payload[0]
    cif_url = first.get("cifUrl") or first.get("modelCifUrl") or f"https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v4.cif"
    with urllib.request.urlopen(cif_url, timeout=timeout) as response:
        raw = response.read()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    cif = raw.decode("utf-8", errors="replace")
    cache_path.write_text(cif, encoding="utf-8")
    return cif, {
        "source": "alphafold_db",
        "metadata_url": metadata_url,
        "cif_url": cif_url,
        "cache_path": str(cache_path),
        "entry_id": first.get("entryId"),
        "uniprot_accession": first.get("uniprotAccession") or accession,
    }
