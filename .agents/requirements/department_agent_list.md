# Requirements Department Agent List

Local SDK components: `context.py`, `outputs.py`, `tools.py`.

| SDK Agent | Declaration File | Role | Direct Tools | Output |
| --- | --- | --- | --- | --- |
| `RequirementsManagerAgent` | `requirements_manager_agent.py` | Manage constraints and route approved requirements to research or strategy. | `read_requirements_task_context`, `validate_forbidden_data_policy`, `run_requirement_agent` | `RequirementDraft` |
| `RequirementAgent` | `requirement_agent.py` | Interpret competition constraints and write auditable requirement artifacts. | `read_requirements_task_context`, `validate_forbidden_data_policy`, `write_requirements_artifacts` | `RequirementDraft` |

Deterministic requirement artifact generation lives in `.tool/workflow/stages/requirement_stage.py`.


# End of file: Requirements Department SDK Agent inventory.
