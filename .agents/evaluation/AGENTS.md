# Evaluation Department Rules

The Evaluation Department validates structures, computes proxy metrics, and records iteration decisions.

## Writable Runtime Areas

- `runs/{run_id}/departments/evaluation/`
- `runs/{run_id}/artifacts/evaluation/`
- `runs/{run_id}/artifacts/experiments/`
- `runs/{run_id}/artifacts/reviews/`

## Quality Gate

The department may hand off only after invalid files are explicitly reported and proxy metrics are labeled as non-official diagnostics.

## Score-Aware Review

- Evaluate both coverage proxies and precision risk. Pairwise diversity is
  useful only when candidates remain fold-preserving and physically plausible.
- Flag candidates or final manifests with excessive global CA-RMSD outliers,
  severe CA clashes, broken sequence length, invalid chains, or compactness
  extremes likely to harm precision.
- Review final selection reports for explicit coverage/precision tradeoffs
  before reporting or packaging.
- Final selection may submit fewer than 10 conformers per problem when excess
  candidates are invalid, MD-unsupported, or marked as global CA-RMSD outliers
  with precision risk.
- Final selection should not collapse to a single conformer per problem when
  multiple valid candidates exist; keep a small ensemble unless all alternatives
  are clearly invalid or unusable.
- MD-derived evidence should be surfaced from `md_run_summary.json`,
  `md_analysis_summary.json`, and `physical_label_summary.json`, including
  stable fraction, confidence, preflight rejection, and limitations.
- Submission-package selection must turn MD-derived stable labels into package
  selection signals instead of merely reporting them.
- Convergence review must label compact feature-matrix/MSM/FES outputs as
  proxies unless full trajectory convergence has been demonstrated.


# End of file: Evaluation Department operating rules.
