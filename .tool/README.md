# Tools

This directory contains deterministic code and SDK tool functions. In this project, `Agent` means an OpenAI Agents SDK LLM declaration under `.agents/`; code here is the executable layer those Agents or workflow stages call.

- `.tool/cli/`: command line entrypoints for starting runs, running one stage, checking status, auditing, and packaging.
- `.tool/workflow/`: deterministic lifecycle stages and pipeline registry.
- `.tool/runtime/`: run context, artifact persistence, SQLite helpers, status files, logs, and LLM runtime bridge.
- `.tool/agent_tools/`: small SDK-tool-facing functions for artifact reads/writes, active-learning batches, MD protocol construction, GROMACS execution, and MD summaries.
- `.tool/literature/`: public literature search helper clients and ranking utilities.
- `.tool/structure/`: mmCIF generation/parsing and structure backend helpers.
- `.tool/evaluation/`: no-ground-truth proxy metric utilities.
- `.tool/active_learning/`: candidate scoring and MD query selection helpers.
- `.tool/md/`: GROMACS protocol, real-run execution, and trajectory-summary helpers.
- `.tool/submission/`: output package builder.
- `.tool/agent_loader.py`: loader that exposes `.agents/` as `project_agents` and `.tool/` as `project_tool`.

The workflow runner calls `.tool/workflow/` stages for reproducibility. SDK Agents may call functions from `.tool/agent_tools/` when LLM reasoning is enabled.


# End of file: documents helper tool ownership.
