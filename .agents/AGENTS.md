# Project SDK Agent Declaration Rules

This directory contains OpenAI Agents SDK-style Agent declarations and department metadata.

## Boundaries

- SDK Agent declarations live in department subfolders under `.agents/`.
- Each department folder should keep nearby `context.py`, `outputs.py`, and `tools.py` modules for SDK context models, structured outputs, and `@function_tool` wrappers.
- Department packages should remain lightweight; the central registry imports explicit Agent scripts instead of relying on package-level side effects.
- Prompt files live in `.agents/prompts/`.
- Shared artifact schemas live in `.agents/schemas/`; Agent-specific outputs should live in the owning department.
- Deterministic workflow stages, runtime libraries, CLI code, and domain helper utilities live in `.tool/`.
- Compatibility modules may export old `*Agent` class names, but they must only alias workflow stages or SDK declarations.
- Runtime artifacts remain under `runs/{run_id}/`.
- Python loads this directory as the synthetic package `project_agents` through `project_tool.agent_loader`.

## Handoff Rules

- SDK Agents should declare `handoff_names` in department subfolders under `.agents/` when another LLM Agent is a natural downstream owner.
- Department manager Agents should call same-department worker Agents through `tool_agent_names`, which is converted to SDK `Agent.as_tool()` at build time.
- Cross-department routing should use `handoff_names`; same-department coordination should prefer manager-as-tool orchestration.
- SDK Agents must use small tool functions for artifact reads/writes instead of embedding deterministic implementation code in declaration files.
- Large outputs, trajectories, and logs must stay in artifacts; tools should return compact summaries to Agents.
- Workflow stages in `.tool/workflow/` remain responsible for deterministic lifecycle ordering and audit status.

## Compliance Rules

- Do not use competition raw MD trajectories, crystal structures, or NMR ensembles as model input.
- Record external data and model sources when they are used.
- Keep generated claims aligned with actual artifacts and executed steps.


# End of file: project-wide rules for Agent declarations under `.agents/`.
