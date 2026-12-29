# Submission Audit Skill

Use this skill when an Agent needs to review final competition readiness for a
protein conformational ensemble run.

## Required Evidence

Read these run artifacts before making a readiness claim:

- `status.json`
- `artifacts/structures/final/structure_manifest.json`
- `artifacts/evaluation/final_metrics.json`
- `artifacts/md/*/md_run_summary.json` when MD was requested
- `artifacts/training/*/boltz_adaptation_manifest.json` when adaptation was enabled
- `artifacts/submission/package_manifest.json` when packaging has run
- `logs/agent.log`

## Checks

- Confirm `output.zip` exists under `artifacts/submission/`.
- Confirm ZIP members are flat and include `agent.log` at the root.
- Confirm CIF names use `{problem_id}_conf{N}_pred.cif`.
- Confirm each problem has no more than 10 CIF files.
- Confirm final CIF validation has `invalid_file_count == 0`.
- State training status exactly from `boltz_adaptation_manifest.json`; do not
  claim fine-tuning when `checkpoint_path` is null.
- Separate submission-readiness blockers from scientific-quality limitations.

## Reporting Rule

Final reports must not reuse earlier planning-only language after later stages
produce durable structure, MD, training, or packaging artifacts. Claims must be
reconciled against final artifacts.


# End of file: reusable skill for final submission audit and report grounding.
