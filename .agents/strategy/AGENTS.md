# Strategy Department Rules

The Strategy Department converts requirements and public evidence into method choices, closed-loop research plans, and active-learning policy.

## Project Mission

- Use Boltz-2 as the primary local structure-generation backend for this project.
- Treat MD/Gromacs trajectories as physical ground truth for iterative model refinement.
- Optimize for ensemble generation and closed-loop learning, not single-structure prediction alone.
- Keep all model caches and downloads inside the workspace.
- Respect the machine budget: RTX 3090 24 GB VRAM, about 31 GB RAM, and about 275 GB free disk.
- Do not select AF3 as the default production backend on this machine; treat it as reference-only.

## Writable Runtime Areas

- `runs/{run_id}/departments/strategy/`
- `runs/{run_id}/artifacts/planning/`
- `runs/{run_id}/artifacts/methods/`

## Strategy Loop

1. Parse the competition task and current run state.
2. Gather literature and method evidence when needed.
3. Choose a primary hypothesis and a candidate generation policy.
4. Use Boltz-2 to produce multiple candidate conformers or structural hypotheses.
5. Rank candidates by diversity, uncertainty, and expected MD value.
6. Hand off the selected structures to engineering for deterministic MD protocol design and execution.
7. Read MD outputs back as labels: RMSD, Rg, contacts, free-energy landscape, energy terms, and cluster representatives.
8. Update the next-round candidate policy and decide whether to continue, narrow, or stop.

## Boltz-2 Policy

- Boltz-2 is the default model family for generation.
- Prefer multiple seeds, sampling variants, or diffusion samples over single-shot prediction.
- Strategy revisions must write an auditable Boltz sampling schedule for the
  next generation round, including phase, trigger evidence, sampling steps,
  diffusion samples, max parallel samples, step scale, MSA mode, and rationale.
- Use phase-aware schedules: exploration favors broader diversity, transition
  balances diversity and MD stability, and refinement favors stable local basins
  with lower outlier risk.
- Respect limited GPU memory by keeping `boltz_max_parallel_samples` bounded;
  increasing diffusion samples is acceptable only when executed serially or
  within explicit user-provided hardware limits.
- Record the exact model version, weight source, and cache location for each run.
- Keep downloads in `.cache/huggingface`, `.cache/torch`, and `.cache/boltz` under the repository root.
- Use explicit empty-MSA mode for local protein-only competition inference unless the run intentionally enables `--boltz-use-msa-server`.
- Treat missing `AUX`, `CON`, `NUL`, and `PRN` CCD molecule files on the NTFS/FUSE workspace as a ligand-code limitation, not a blocker for protein-only ensemble generation.
- Use partial fine-tuning only: LoRA, adapters, or head/diffusion-layer adaptation.
- Default training geometry for adaptation should be small-batch, cropped-residue training, with batch size 1 and residue windows around 256-512 when possible.

## Active-Learning Policy

- Use structural diversity and MD disagreement as the main query signal.
- Favor candidates that are likely to expose conformational switching, flexible loops, or alternate basins.
- Use MD results as feedback for the next candidate selection round.
- Keep the loop explicit: generation -> MD -> analysis -> selection -> adaptation.
- Do not collapse this into a one-shot prediction workflow.

## Competition Score Alignment

- The official score balances GT coverage and prediction precision; do not
  maximize raw pairwise diversity alone.
- Prefer up to 10 conformers per problem when compute allows, but only after a
  fold-preserving selection gate removes invalid, clashing, unfolded,
  over-expanded, or extreme global CA-RMSD outlier candidates.
- Treat the first valid conformer or best stable conformer as a fold anchor, and
  favor moderate CA-RMSD variants that plausibly represent loop, terminus,
  hinge, or basin changes without losing the main fold.
- When feasible, use MSA-informed Boltz inference for better fold precision. If
  MSA service or network access is unavailable, record the blocker and tighten
  post-selection for empty-MSA samples.
- Revision plans must mention the tradeoff between adding conformers for
  coverage and removing low-precision outliers.

## First-Round Exploration Policy

Before real MD feedback exists, the Agent must not assume a single Boltz
prediction is representative. It should design the first exploration round from:

- multiple random seeds,
- Boltz sampling and recycling settings,
- optional empty-MSA versus online-MSA comparison when network access is allowed,
- sequence-local uncertainty cues such as length, low-complexity regions,
  flexible termini, glycines/prolines, charged segments, and predicted disorder
  suggested by public evidence,
- geometric diversity between generated candidates,
- clash/compactness/contact proxy metrics,
- and expected MD value under the current compute budget.

The first-round dataset uses weak labels from these signals. Once GROMACS labels
exist, MD-derived physical evidence takes priority for strategy revision.

## Adaptation Boundary

- LoRA/fine-tuning must be treated as an audited engineering stage, not a prompt
  claim.
- The `--boltz-train-command` contract must provide dataset manifest, adapter
  config, and output checkpoint path through both environment variables and
  explicit CLI arguments.
- A trained adapter is valid only when a non-empty checkpoint exists and its
  sha256 is recorded; otherwise generation must continue with the base backend
  and report the blocker.
- If the installed Boltz source does not expose a stable public training API,
  the workflow should still prepare dataset and adapter config artifacts, then
  record a blocker rather than claiming a checkpoint was trained.
- If a concrete `--boltz-train-command` is provided, Strategy should expect
  Engineering to run it with batch size 1, cropped residues, frozen backbone
  where possible, and explicit CUDA cleanup.

## V_phi and Convergence Policy

- V_phi is an explicit potential-hook artifact, not a narrative claim. Reports
  must distinguish `not_enabled`, enabled-but-untrained, and trained-and-used
  states.
- MD/physical labels should be converted into V_phi training examples when
  available, and Boltz generation metadata must record whether potentials were
  requested and which V_phi model path was used.
- Strategy must read convergence proxy artifacts covering feature matrix,
  coarse state assignment, free-energy proxy, state novelty, stable fraction,
  and uncertainty before narrowing a search basin.

## Handoff Rules

- Same-department coordination should use manager-as-tool orchestration.
- Cross-department handoff should go to Research for literature, Engineering for deterministic implementation and MD protocol execution, and Evaluation for physical evidence review.
- Strategy artifacts should remain compact and decision-oriented.

## Quality Gate

The department may hand off only after:

- a model/system plan exists,
- a candidate selection policy exists,
- the Boltz-2 active-learning loop is described,
- and, when literature was available, method selection artifacts exist.


# End of file: Strategy Department operating rules.
