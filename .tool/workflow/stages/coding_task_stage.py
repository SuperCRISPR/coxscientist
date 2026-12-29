from __future__ import annotations

from project_tool.workflow.base import StageResult, WorkflowStage
from project_tool.runtime.core.artifact_io import write_artifact
from project_tool.runtime.core.run_context import RunContext
from project_agents.schemas.coding import CodingTask


class CodingTaskStage(WorkflowStage):
    name = "CodingTaskAgent"
    stage_name = "CodingTaskStage"
    next_agent = "StructureGeneratorAgent"

    def run(self, ctx: RunContext, input_artifacts: list[str]) -> StageResult:
        tasks = [
            CodingTask(
                task_id="CT-0001",
                title="Baseline structure generation",
                goal="Generate deterministic dry-run mmCIF conformers from sequence-only demo inputs.",
                inputs=["config/task.json", "config/forbidden_data_policy.md"],
                outputs=["artifacts/structures/candidates/", "artifacts/structures/structure_manifest.json"],
                acceptance_criteria=[
                    "At least one mmCIF file is generated for each demo problem.",
                    "Every generated mmCIF includes an _atom_site loop and CA coordinates.",
                    "When AFDB is selected, every used accession and fallback reason is recorded in manifest parameters.",
                    "No competition raw MD trajectories, crystal structures, or NMR ensembles are used.",
                ],
                forbidden=[
                    "Do not claim this baseline is competition-quality.",
                    "Do not use hidden GT structures or trajectories.",
                ],
            ),
            CodingTask(
                task_id="CT-0003",
                title="Real literature search and method selection",
                goal="Use public literature APIs to gather, rank, read, and select methods for conformational ensemble generation.",
                inputs=["config/constraints.md", "artifacts/literature/search_plan.json"],
                outputs=["artifacts/literature/ranked_papers.json", "artifacts/methods/chosen_method.md"],
                acceptance_criteria=[
                    "Raw provider responses and failures are saved as artifacts.",
                    "Candidate papers are ranked and deduplicated.",
                    "Method choice records data compliance and single-GPU feasibility.",
                ],
                forbidden=[
                    "Do not hide failed searches or rate-limit errors.",
                    "Do not treat paper claims as implemented capabilities.",
                ],
            ),
            CodingTask(
                task_id="CT-0004",
                title="Proxy iteration loop",
                goal="Iteratively generate, evaluate, and select structure candidates using no-GT proxy metrics.",
                inputs=["artifacts/structures/structure_manifest.json", "artifacts/evaluation/metrics.json"],
                outputs=["artifacts/experiments/iter_*/iteration_report.md", "artifacts/structures/final/structure_manifest.json"],
                acceptance_criteria=[
                    "Each iteration records generation config, metrics, and selection rationale.",
                    "The final manifest points to the best proxy iteration.",
                    "Reports clearly state that proxy metrics are not official scores.",
                ],
                forbidden=[
                    "Do not use hidden GT structures or trajectories.",
                    "Do not report official competition score estimates.",
                ],
            ),
            CodingTask(
                task_id="CT-0002",
                title="Proxy evaluation",
                goal="Validate generated mmCIF files and produce no-GT proxy metrics.",
                inputs=["artifacts/structures/structure_manifest.json"],
                outputs=["artifacts/evaluation/metrics.json", "artifacts/evaluation/evaluation_report.md"],
                acceptance_criteria=[
                    "Every manifest entry is validated for file existence, one chain, finite coordinates, and CA count.",
                    "Pairwise CA-RMSD is computed when a problem has at least two conformers.",
                    "The evaluation report clearly states that no hidden GT score is computed.",
                ],
                forbidden=[
                    "Do not report official score estimates.",
                    "Do not silently skip invalid structures.",
                ],
            ),
        ]
        records = [
            write_artifact(
                ctx,
                "coding.issue",
                f"artifacts/coding/issues/{task.task_id}-{_slug(task.title)}.md",
                task.to_markdown(),
                self.name,
            )
            for task in tasks
        ]
        return StageResult(
            status="succeeded",
            summary=f"Generated {len(records)} coding task issue artifacts.",
            created_artifacts=[record.path for record in records],
            messages=["Coding task issues are ready for Phase 3B Codex execution."],
            next_actions=["Run StructureGeneratorAgent."],
        )


def _slug(value: str) -> str:
    return value.lower().replace(" ", "-").replace("/", "-")
