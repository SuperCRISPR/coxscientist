# Strategy Department Agent List

Local SDK components: `context.py`, `outputs.py`, `tools.py`.

| SDK Agent | Declaration File | Role | Direct Tools | Output |
| --- | --- | --- | --- | --- |
| `StrategyManagerAgent` | `strategy_manager_agent.py` | Manage method strategy, planning, and active-learning query decisions. | `read_strategy_task_context`, `read_strategy_run_settings`, `list_strategy_artifacts`, `read_strategy_artifact_excerpt`, `build_strategy_active_learning_batch`, worker Agent tools | `PlanDraft` |
| `MethodStrategyAgent` | `method_selector_agent.py` | Choose modeling methods and validation strategy from public evidence. | `list_strategy_artifacts`, `read_strategy_artifact_excerpt`, `read_strategy_run_settings` | `MethodStrategyDraft` |
| `PlanningAgent` | `planner_agent.py` | Turn requirements and evidence into an executable research plan. | `read_strategy_task_context`, `read_strategy_run_settings`, `list_strategy_artifacts`, `read_strategy_artifact_excerpt` | `PlanDraft` |
| `LiteraturePlanningAgent` | `literature_planner_agent.py` | Refine planning after literature synthesis. | `list_strategy_artifacts`, `read_strategy_artifact_excerpt` | `LiteraturePlanDraft` |
| `ActiveLearningAgent` | `active_learning_strategy_agent.py` | Select MD queries and explain active-learning tradeoffs. | `read_strategy_run_settings`, `list_strategy_artifacts`, `read_strategy_artifact_excerpt`, `build_strategy_active_learning_batch` | `ActiveLearningDecisionDraft` |

Deterministic strategy stages live under `.tool/workflow/stages/`.


# End of file: Strategy Department SDK Agent inventory.
