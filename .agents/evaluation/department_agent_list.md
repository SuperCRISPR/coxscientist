# Evaluation Department Agent List

Local SDK components: `context.py`, `outputs.py`, `tools.py`.

| SDK Agent | Declaration File | Role | Direct Tools | Output |
| --- | --- | --- | --- | --- |
| `EvaluationManagerAgent` | `evaluation_manager_agent.py` | Manage physical evidence, review, and active-learning loop continuation. | `read_evaluation_run_settings`, `list_evaluation_artifacts`, `read_evaluation_artifact_excerpt`, `summarize_evaluation_md_outputs`, worker Agent tools | `IterationDecisionDraft` |
| `TrajectoryAnalysisAgent` | `trajectory_analysis_agent.py` | Decide true trajectory-derived tICA/FES/MSM analysis plans, controlled code-generation needs, command scheduling, and blockers. | `read_evaluation_run_settings`, `list_evaluation_artifacts`, `read_evaluation_artifact_excerpt`, `inspect_trajectory_analysis_contract` | `TrajectoryAnalysisDecisionDraft` |
| `PhysicalEvidenceAgent` | `physical_evidence_agent.py` | Interpret MD-derived labels, failed runs, and uncertainty for active-learning decisions. | `read_evaluation_run_settings`, `list_evaluation_artifacts`, `read_evaluation_artifact_excerpt`, `summarize_evaluation_md_outputs` | `PhysicalEvidenceDraft` |
| `ReviewerAgent` | `reviewer_agent.py` | Review scientific claims, compliance, and missing evidence. | `list_evaluation_artifacts`, `read_evaluation_artifact_excerpt` | `ReviewDraft` |

Deterministic execution stages such as `EvaluatorStage`, `MDAnalysisStage`, `TrajectoryAnalysisStage`, `PhysicalLabelStage`, and `IterationStage` live under `.tool/workflow/stages/`.


# End of file: Evaluation Department SDK Agent inventory.
