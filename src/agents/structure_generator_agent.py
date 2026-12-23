from __future__ import annotations

import json

from src.agents.base import AgentResult, BaseAgent
from src.core.artifact_io import write_artifact
from src.core.agent_log import append_agent_log
from src.core.run_context import RunContext
from src.schemas.structures import StructureManifest, StructureRecord
from src.structure.backends import build_structure_backend


class StructureGeneratorAgent(BaseAgent):
    name = "StructureGeneratorAgent"
    next_agent = "EvaluatorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> AgentResult:
        task = ctx.load_task_payload()
        settings = ctx.load_run_settings()
        iteration = int(settings.get("current_iteration", 1))
        backend_name = str(settings.get("generator_backend", "baseline"))
        backend = build_structure_backend(backend_name)
        records: list[StructureRecord] = []
        created_paths: list[str] = []

        for problem in task["problems"]:
            problem_id = str(problem["problem_id"])
            conformer_count = max(1, min(10, int(problem.get("conformer_count") or 1)))
            sequence = problem["sequence"]
            for conformer_id in range(1, conformer_count + 1):
                seed = int(settings.get("seed", 1000)) + iteration * 100 + conformer_id
                generated = backend.generate(problem_id, sequence, conformer_id, seed, settings)
                relative_path = f"artifacts/experiments/iter_{iteration:03d}/structures/{problem_id}/{problem_id}_conf{conformer_id}_pred.cif"
                artifact = write_artifact(ctx, "structure.candidate", relative_path, generated.cif_text, self.name)
                created_paths.append(artifact.path)
                records.append(
                    StructureRecord(
                        problem_id=problem_id,
                        problem_name=problem["name"],
                        conformer_id=conformer_id,
                        sequence_length=len(sequence),
                        cif_path=artifact.path,
                        generator=generated.generator,
                        dry_run_baseline=generated.dry_run_baseline,
                        iteration=iteration,
                        seed=seed,
                        backend=backend_name,
                        parameters=generated.parameters,
                    )
                )

        manifest = StructureManifest(
            schema_version="structure-manifest-v1",
            run_id=ctx.run_id,
            records=records,
        )
        manifest_artifact = write_artifact(
            ctx,
            "structure.manifest",
            f"artifacts/experiments/iter_{iteration:03d}/structure_manifest.json",
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
            self.name,
        )
        compatibility_manifest = write_artifact(
            ctx,
            "structure.manifest",
            "artifacts/structures/structure_manifest.json",
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
            self.name,
        )
        created_paths.append(manifest_artifact.path)
        created_paths.append(compatibility_manifest.path)
        append_agent_log(
            ctx.agent_log_path,
            self.name,
            "structure_generation",
            f"backend={backend_name} iteration={iteration} structures={len(records)}; proxy quality only unless backend is configured for real inference.",
        )
        return AgentResult(
            status="succeeded",
            summary=f"Generated {len(records)} structure candidates with backend={backend_name}, iteration={iteration}.",
            created_artifacts=created_paths,
            messages=["Structure candidates and manifest are ready for evaluation."],
            next_actions=["Run EvaluatorAgent."],
            metadata={"backend": backend_name, "iteration": iteration, "structure_count": len(records)},
        )
