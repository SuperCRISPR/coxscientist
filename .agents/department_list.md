# Department List

| Department ID | Department Name | Manager SDK Agent | Runtime Workspace | Required For MVP |
| --- | --- | --- | --- | --- |
| `general_manager` | General Management and Orchestration | `GeneralManagerAgent` | `runs/{run_id}/departments/general_manager/` | yes |
| `requirements` | Requirements and Compliance | `RequirementsManagerAgent` | `runs/{run_id}/departments/requirements/` | yes |
| `research` | Research and Knowledge | `ResearchManagerAgent` | `runs/{run_id}/departments/research/` | yes |
| `strategy` | Strategy and Model Planning | `StrategyManagerAgent` | `runs/{run_id}/departments/strategy/` | yes |
| `engineering` | Engineering and Experiment | `EngineeringManagerAgent` | `runs/{run_id}/departments/engineering/` | yes |
| `evaluation` | Evaluation and Scientific QA | `EvaluationManagerAgent` | `runs/{run_id}/departments/evaluation/` | yes |
| `reporting` | Reporting and Submission | `ReportingManagerAgent` | `runs/{run_id}/departments/reporting/` | yes |

## Escalation

Department managers call their own worker Agents as SDK tools through `Agent.as_tool()` so they can retain control inside the department. Cross-department ownership moves through `handoff_names`, for example `GeneralManagerAgent -> RequirementsManagerAgent -> ResearchManagerAgent -> StrategyManagerAgent -> EngineeringManagerAgent -> EvaluationManagerAgent -> ReportingManagerAgent`.


# End of file: stable department inventory for project SDK Agent orchestration.
