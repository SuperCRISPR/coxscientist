# Reporting Department Agent List

Local SDK components: `context.py`, `outputs.py`, `tools.py`.

| SDK Agent | Declaration File | Role | Direct Tools | Output |
| --- | --- | --- | --- | --- |
| `ReportingManagerAgent` | `reporting_manager_agent.py` | Manage final report writing and submission audit. | `list_reporting_artifacts`, `read_reporting_artifact_excerpt`, `run_report_agent` | `ReportDraft` |
| `ReportAgent` | `reporter_agent.py` | Write final reports from auditable artifacts without unsupported claims. | `list_reporting_artifacts`, `read_reporting_artifact_excerpt` | `ReportDraft` |

Deterministic audit and package generation live in:

- `.tool/workflow/stages/workflow_audit_stage.py`
- `.tool/workflow/stages/submission_packager_stage.py`


# End of file: Reporting Department SDK Agent inventory and deterministic package stage notes.
