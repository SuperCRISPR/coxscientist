# Research Department Agent List

Local SDK components: `context.py`, `outputs.py`, `tools.py`.

| SDK Agent | Declaration File | Role | Direct Tools | Output |
| --- | --- | --- | --- | --- |
| `ResearchManagerAgent` | `research_manager_agent.py` | Manage public literature synthesis and source-quality control. | `read_research_task_context`, `list_research_artifacts`, `read_research_artifact_excerpt`, `run_research_agent` | `ResearchSynthesisDraft` |
| `ResearchAgent` | `research_agent.py` | Plan and synthesize public literature evidence for downstream strategy. | `read_research_task_context`, `list_research_artifacts`, `read_research_artifact_excerpt` | `ResearchSynthesisDraft` |

Deterministic seed literature, public API search, and paper-card generation live under `.tool/workflow/stages/` and `.tool/literature/`.


# End of file: Research Department SDK Agent inventory.
