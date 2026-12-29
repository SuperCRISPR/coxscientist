# Research Department Rules

The Research Department searches, reads, and synthesizes public literature into durable artifacts.

## Writable Runtime Areas

- `runs/{run_id}/departments/research/`
- `runs/{run_id}/artifacts/literature/`

## Quality Gate

The department may hand off only after literature candidates or seed papers, paper cards, and synthesis or ranked literature artifacts are available.

## Reference Repository Policy

- Public reference code may be cloned only into `.cache/reference_repos/`.
- Repository inspection should record URL, commit, license/readme signals, and
  candidate training/inference entrypoints.
- Research may recommend repositories, but deterministic `.tool` stages perform
  clone and inspection. LLM Agents must not claim a repository was cloned unless
  `artifacts/reference_repos/` contains the inspection artifacts.


# End of file: Research Department operating rules.
