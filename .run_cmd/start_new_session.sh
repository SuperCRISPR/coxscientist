#!/usr/bin/env bash

.venv/bin/python .tool/cli/start_run.py \
  --task-dir doc/competition_demo/demo \
  --competition-md doc/competition.md \
  --pipeline active_md_research_v1 \
  --iterations 3 \
  --llm-mode optional \
  --generator-backend boltz \
  --target-conformers-per-problem 10 \
  --boltz-use-msa-server \
  --boltz-diffusion-samples 2 \
  --boltz-sampling-steps 200 \
  --boltz-recycling-steps 3 \
  --boltz-timeout-seconds 720000 \
  --enable-boltz-finetune \
  --enable-v-phi \
  --boltz-train-command ".venv/bin/python .tool/cli/train_boltz.py" \
  --v-phi-train-command ".venv/bin/python .tool/cli/train_v_phi.py" \
  --boltz-use-potentials \
  --md-coverage-policy all_valid_candidates \
  --md-replicates-per-candidate 2 \
  --md-production-ps 10000 \
  --md-nvt-ps 100 \
  --md-npt-ps 100 \
  --md-output-interval-steps 5000 \
  --md-wait-timeout-seconds 172800

# End of file: starts a new full active-learning workflow run.
