from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path

from src.cli import start_run
from src.core.db import count_rows
from src.core.run_context import RunContext
from src.literature.search import LiteratureSearchClient, SearchResponse, parse_search_response, rank_and_dedupe
from src.structure.backends import AlphaFoldDBBackend
from src.structure.mmcif import parse_mmcif_atoms_text


def test_literature_search_parses_and_ranks_semantic_scholar() -> None:
    response = SearchResponse(
        source="semantic_scholar",
        query="protein ensemble flow matching",
        ok=True,
        raw_text=json.dumps(
            {
                "data": [
                    {
                        "paperId": "p1",
                        "title": "P2DFlow: A Protein Ensemble Generative Model with SE(3) Flow Matching",
                        "year": 2025,
                        "venue": "JCTC",
                        "url": "https://example.org/p2dflow",
                        "abstract": "Protein conformational ensemble generation with flow matching.",
                        "authors": [{"name": "A. Scientist"}],
                        "citationCount": 12,
                    }
                ]
            }
        ),
    )
    parsed = parse_search_response(response)
    ranked = rank_and_dedupe(parsed)
    assert len(ranked) == 1
    assert ranked[0].source == "semantic_scholar"
    assert "P2DFlow" in ranked[0].title
    assert ranked[0].score > 0


def test_real_research_v1_pipeline_records_search_method_and_iterations(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo = Path(__file__).resolve().parents[1]

    def fake_search_all(self, query: str, limit: int = 5):
        return [
            SearchResponse(
                source="semantic_scholar",
                query=query,
                ok=True,
                raw_text=json.dumps(
                    {
                        "data": [
                            {
                                "paperId": "p1",
                                "title": "P2DFlow: A Protein Ensemble Generative Model with SE(3) Flow Matching",
                                "year": 2025,
                                "venue": "JCTC",
                                "url": "https://example.org/p2dflow",
                                "abstract": "Protein conformational ensemble generation with SE(3) flow matching.",
                                "authors": [{"name": "A. Scientist"}],
                                "citationCount": 12,
                            }
                        ]
                    }
                ),
            )
        ]

    monkeypatch.setattr(LiteratureSearchClient, "search_all", fake_search_all)
    args = Namespace(
        task_dir=str(repo / "Competition_topic/demo"),
        competition_md=str(repo / "Competition_topic/competition.md"),
        run_id="realv1",
        llm_mode="off",
        model=None,
        disable_tracing=False,
        pipeline="real_research_v1",
        generator_backend="baseline",
        iterations=2,
        seed=123,
        diversification_strength=1.0,
        esmfold_command=None,
        literature_timeout_seconds=1,
        literature_limit_per_source=1,
        literature_rank_limit=3,
    )
    assert start_run.run(args) == 0
    run_dir = tmp_path / "runs/realv1"
    ctx = RunContext(run_id="realv1", repo_root=tmp_path)

    assert (run_dir / "artifacts/literature/ranked_papers.json").exists()
    assert (run_dir / "artifacts/literature/paper_cards.json").exists()
    assert (run_dir / "artifacts/methods/chosen_method.md").exists()
    assert (run_dir / "artifacts/experiments/iter_001/metrics.json").exists()
    assert (run_dir / "artifacts/experiments/iter_002/iteration_report.md").exists()
    assert (run_dir / "artifacts/structures/final/structure_manifest.json").exists()
    assert count_rows(ctx.db_path, "decisions") >= 2

    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["pipeline"] == "real_research_v1"
    assert status["status"] == "succeeded"
    manifest = json.loads((run_dir / "artifacts/structures/structure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["records"]
    assert {record["iteration"] for record in manifest["records"]} <= {1, 2}


def test_afdb_backend_falls_back_when_accession_missing() -> None:
    backend = AlphaFoldDBBackend()
    generated = backend.generate("1", "ACDE", conformer_id=1, seed=1, settings={"generator_backend": "afdb"})
    assert generated.dry_run_baseline is True
    assert generated.generator == "afdb_missing_accession_fallback_baseline"
    assert "fallback_reason" in generated.parameters


def test_afdb_backend_downloads_and_perturbs_mocked_cif(tmp_path: Path, monkeypatch) -> None:
    cif_text = """data_AF_TEST
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N ALA A 1 0.000 0.000 0.000 1.00 90.00 1
ATOM 2 C CA ALA A 1 1.000 0.000 0.000 1.00 90.00 1
ATOM 3 N N CYS A 2 2.000 0.000 0.000 1.00 90.00 1
ATOM 4 C CA CYS A 2 3.000 0.000 0.000 1.00 90.00 1
#
"""

    class FakeResponse:
        def __init__(self, body: bytes) -> None:
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self) -> bytes:
            return self.body

    def fake_urlopen(url, timeout=30):
        if "/api/prediction/PTEST" in url:
            return FakeResponse(json.dumps([{"entryId": "AF-PTEST-F1", "uniprotAccession": "PTEST", "cifUrl": "https://example.org/PTEST.cif"}]).encode())
        if url == "https://example.org/PTEST.cif":
            return FakeResponse(cif_text.encode())
        raise AssertionError(url)

    monkeypatch.setattr("src.structure.backends.urllib.request.urlopen", fake_urlopen)
    backend = AlphaFoldDBBackend()
    generated = backend.generate(
        "1",
        "AC",
        conformer_id=2,
        seed=7,
        settings={
            "afdb_accession_map": {"1": "PTEST"},
            "afdb_cache_dir": str(tmp_path / "afdb"),
            "diversification_strength": 1.0,
        },
    )
    atoms = parse_mmcif_atoms_text(generated.cif_text)
    assert generated.dry_run_baseline is False
    assert generated.generator == "alphafold_db_initial_model"
    assert generated.parameters["accession"] == "PTEST"
    assert [atom.atom_name for atom in atoms if atom.atom_name == "CA"] == ["CA", "CA"]
    assert any(atom.x != 1.0 for atom in atoms if atom.atom_name == "CA")
