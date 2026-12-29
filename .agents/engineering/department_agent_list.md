# Engineering Department Agent List

Local SDK components: `context.py`, `outputs.py`, `tools.py`.

| SDK Agent | Declaration File | Role | Direct Tools | Output |
| --- | --- | --- | --- | --- |
| `EngineeringManagerAgent` | `engineering_manager_agent.py` | Manage structure readiness, MD protocols, and controlled GROMACS execution. | `read_engineering_run_settings`, `list_engineering_artifacts`, `read_engineering_artifact_excerpt`, `build_engineering_md_protocol_bundle`, `run_engineering_gromacs_query_batch`, worker Agent tools | `StructureEngineeringDecision` |
| `StructureEngineeringAgent` | `structure_engineering_agent.py` | Inspect structure generation artifacts and coordinate candidate readiness. | `read_engineering_run_settings`, `list_engineering_artifacts`, `read_engineering_artifact_excerpt` | `StructureEngineeringDecision` |
| `MDProtocolDecisionAgent` | `md_protocol_agent.py` | Choose auditable GROMACS protocol settings and request protocol bundle creation. | `read_engineering_run_settings`, `list_engineering_artifacts`, `read_engineering_artifact_excerpt`, `build_engineering_md_protocol_bundle` | `MDProtocolDecisionDraft` |
| `GromacsExecutionAgent` | `gromacs_execution_agent.py` | Request real GROMACS execution through the controlled tool interface. | `read_engineering_run_settings`, `list_engineering_artifacts`, `read_engineering_artifact_excerpt`, `run_engineering_gromacs_query_batch` | `GromacsExecutionDecision` |

Deterministic execution stages such as `CodingTaskStage`, `StructureGeneratorStage`, and `GromacsJobStage` live under `.tool/workflow/stages/`.


# End of file: Engineering Department SDK Agent inventory.
