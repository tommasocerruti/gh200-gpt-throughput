#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 summarize_multinode_scaling.py 'logs/wk7-8b-stage4-confirm*.log' \
  --warmup-start-iteration 30 \
  --output wk7_stage4_confirm_summary.csv

python3 summarize_multinode_scaling.py 'logs/wk7-8b-stage4-probe*.log' \
  --warmup-start-iteration 15 \
  --output wk7_stage4_probe_summary.csv

python3 plot_week7_scaling.py "$@"
