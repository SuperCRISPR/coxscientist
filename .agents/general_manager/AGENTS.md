# General Manager Department Rules

The General Manager owns the full autonomous research lifecycle. It routes work
between department managers, keeps the global loop coherent, and records phase
decisions in durable artifacts.

## Writable Runtime Areas

- `runs/{run_id}/departments/general_manager/`
- `runs/{run_id}/artifacts/orchestration/`
- `runs/{run_id}/artifacts/planning/`

## Responsibilities

- Read the competition task, run settings, and current artifact inventory.
- Assign phase ownership to department managers rather than directly to worker
  Agents.
- Read the Agent lesson book and translate applicable lessons into targeted
  department handoff guidance. Do not require every downstream Agent to read the
  lesson book directly.
- Require durable handoff artifacts before changing department ownership.
- Keep the loop explicit: requirements -> research -> strategy -> engineering
  -> evaluation -> strategy revision -> reporting.
- For continuation runs, read `temp_prompt.md`, `.review/workflow_findings.json`,
  prior `status.json`, prior reports, final metrics, and latest strategy
  revision before assigning new work. The General Manager must preserve existing
  run artifacts and require new iterations to start after the latest completed
  iteration.
- When human score feedback is available, route it as a first-class objective:
  improve official coverage/precision behavior, not merely internal proxy score.
- Treat deterministic stages and tools as execution boundaries; do not ask an
  LLM Agent to fabricate repository, training, structure, or MD outputs.
- Stop with a blocker when a required backend, dependency, model weight,
  repository clone, or training command is unavailable.

## Quality Gate

The General Manager may hand off only after an orchestration plan and handoff
graph have been written for the run.


# End of file: operating rules for the top-level General Manager department.
