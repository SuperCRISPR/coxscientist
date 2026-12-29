# Engineering Department Rules

The Engineering Department creates coding task packets and generates structure candidates.

## Writable Runtime Areas

- `runs/{run_id}/departments/engineering/`
- `runs/{run_id}/artifacts/coding/`
- `runs/{run_id}/artifacts/experiments/`
- `runs/{run_id}/artifacts/structures/`

## Quality Gate

The department may hand off only after bounded task packets or generated structures and manifests exist.

## Reference-Code and Training Boundaries

- Reference repositories cloned by the workflow are inspection inputs only; do
  not execute foreign code unless a narrow command is explicitly configured.
- Boltz adaptation must write dataset, validation split, adapter config,
  manifest, and report artifacts every time it runs.
- Boltz generation must record the active sampling schedule in each iteration
  and include checkpoint, potential-hook, step-scale, diffusion, and sampling
  parameters in per-conformer provenance.
- Structure generation should support a requested target of up to 10 conformers
  per problem when `target_conformers_per_problem` is set, while preserving
  deterministic seeds and per-conformer provenance.
- Interrupted-run resume must validate and register completed CIFs rather than
  regenerating them; generate only missing conformers and preserve the prior
  generation/runtime settings unless explicit resume overrides are requested.
- Engineering must not silently substitute baseline structures when a
  production backend is requested. Missing Boltz, MSA, AF3, GROMACS, or training
  dependencies should become blocker artifacts.
- If no stable Boltz training API or user-provided `--boltz-train-command`
  exists, report a blocker and keep the base Boltz backend unchanged.
- If `--boltz-train-command` is provided, pass dataset manifest, adapter config,
  and output checkpoint path explicitly, then validate the non-empty checkpoint
  and record sha256 before enabling the adapter for later generation.
- Training attempts must use the project `.venv`, project-local cache paths, and
  explicit memory cleanup after completion or failure.


# End of file: Engineering Department operating rules.
