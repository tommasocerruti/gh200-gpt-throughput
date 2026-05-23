# Week 7 Challenge 2 - Multi-Node Throughput Scaling

This is the final Challenge 2 artifact directory. It contains the launcher, logs, summaries, and figures used for the confirmed TP2/MBS3 scaling result.

## Files

- `launch_multinode_scaling.sh`: Slurm-script generator and optional submitter for Clariden GH200 multi-node runs.
- `summarize_multinode_scaling.py`: Megatron log parser for throughput, memory, scaling efficiency, and run metadata.
- `plot_week7_scaling.py`: dependency-free SVG plot generator.
- `make_week7_figures.sh`: refreshes Stage 4 summaries and regenerates figures.
- `wk7_multinode_scaling_results.md`: campaign notes and final result tables.
- `wk7_stage*_summary.csv`: parsed summary CSVs.
- `generated/`: generated Slurm scripts for the tested shapes.
- `logs/`: Megatron logs backing the reported values.
- `figures/`: generated SVG figures and plotting source CSV.

## Final Recipe

```text
NNODES=8 TP=2 PP=1 MBS=3 GBS=48 SEQ=8192 BACKEND=fused TRAIN_ITERS=150
```

Generate or submit the final 32-GPU run:

```bash
SBATCH_TIME=01:00:00 \
TRAIN_ITERS=150 \
NNODES=8 TP=2 PP=1 MBS=3 GBS=48 \
RUN_TAG=stage4-confirm-tp2-8n-mbs3 \
./launch_multinode_scaling.sh custom

SBATCH_TIME=01:00:00 \
TRAIN_ITERS=150 \
NNODES=8 TP=2 PP=1 MBS=3 GBS=48 \
RUN_TAG=stage4-confirm-tp2-8n-mbs3 \
./launch_multinode_scaling.sh custom --submit
```

Regenerate summaries and figures:

```bash
./make_week7_figures.sh
```
