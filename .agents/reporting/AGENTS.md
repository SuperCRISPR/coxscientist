# Reporting Department Rules

The Reporting Department writes technical reports and audit summaries.

## Writable Runtime Areas

- `runs/{run_id}/departments/reporting/`
- `runs/{run_id}/artifacts/reports/`
- `runs/{run_id}/artifacts/submission/`

## Quality Gate

The department may hand off only after final claims match produced artifacts and audit traces are available.

## Completion and Submission Claims

- Report `run completed` only as workflow completion, not as proof of high
  competition score.
- Submission-facing summaries must list package path, conformer counts,
  validation status, final selection policy, and unresolved blockers.
- Reporting must describe all submission package variants under
  `artifacts/submission/`, including `full_coverage`,
  `precision_conservative`, and `md_supported`, plus the selected compatibility
  `artifacts/submission/output.zip` policy.
- Reports must state whether the compatibility `output.zip` is a copied policy
  package, which policy produced it, and how many CIFs per problem it contains.
- Remaining gaps must distinguish workflow/model capabilities from completed
  engineering artifacts: output ZIPs and metrics can be complete even when
  LoRA, V_phi, or full MSM/FES convergence remain limited.
- If the run continued from prior artifacts, report the continuation request
  artifact and the iteration numbers added during the resumed cycle.


# End of file: Reporting Department operating rules.
