# GH200 GPT Throughput - Challenge 2

This repository contains the reproducibility artifacts for Challenge 2 of the ETH Large-Scale AI Engineering course: maximizing GPT pretraining throughput on Clariden GH200 nodes.

The final confirmed recipe for the fixed 8B GPT workload at sequence length 8192 is:

```text
TP=2, PP=1, MBS=3, Transformer Engine fused attention, bf16,
distributed optimizer, overlap grad reduce, overlap param gather,
dataloader_type=single, num_workers=4
```

At 32 GPUs this reaches `250805.76` aggregate tokens/sec while sustaining `7837.68` tokens/sec/GPU, within `0.2%` of the one-node value for the same recipe.

## Repository Layout

- [`gipfelsturm/`](./gipfelsturm) - course starter repository kept as a subtree, including the pinned Megatron-LM submodule entry, data conversion scripts, Slurm config, and the patch used to log tokens/sec/GPU.
- [`tracker/week7/challenge_2/`](./tracker/week7/challenge_2) - final multi-node launcher, generated Slurm scripts, logs, summaries, and SVG figures for the throughput scaling result.
- [`tracker/week6/challenge_2/`](./tracker/week6/challenge_2) - one-node 8B throughput search, data-loader stabilization, backend comparisons, and sustained TP4 reference runs.
- [`tracker/week5/challenge_2/`](./tracker/week5/challenge_2) - attention-backend probes used before the final sequence-8192 campaign.
- [`tracker/week2/challenge_2/`](./tracker/week2/challenge_2) - early 8B fit and memory exploration.
- [`tracker/week0/challenge2-proposal.md`](./tracker/week0/challenge2-proposal.md) - original project proposal.

Unrelated course artifacts, personal diaries, and Python bytecode have been removed so the repo is focused on the throughput challenge.

## Final Results

Final confirmation runs use 150 iterations and discard the first 30 iterations as warmup.

| Nodes | GPUs | TP | PP | DP | MBS | GBS | tokens/sec/GPU | total tokens/sec | peak reserved MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 2 | 1 | 2 | 3 | 6 | 7853.44 | 31413.76 | 91148 |
| 2 | 8 | 2 | 1 | 4 | 3 | 12 | 7859.68 | 62877.44 | 82308 |
| 4 | 16 | 2 | 1 | 8 | 3 | 24 | 7860.73 | 125771.68 | 77888 |
| 8 | 32 | 2 | 1 | 16 | 3 | 48 | 7837.68 | 250805.76 | 75788 |

The sustained TP4 reference used for comparison is `7443.03` tokens/sec/GPU from Week 6 confirmation runs.

## Setup

Clone with submodules, or initialize the Megatron-LM submodule after cloning:

```bash
git submodule update --init --recursive
```

The throughput patch is stored as a normal patch file so the Megatron submodule stays clean:

```bash
cd gipfelsturm/Megatron-LM
git apply --check ../patches/0001-log-tokens-per-sec-to-wandb.patch
```

## Reproducing the Final Runs

The launcher is designed for Clariden GH200 nodes with four GPUs per node. It generates Slurm scripts by default and submits only when `--submit` is passed.

```bash
cd tracker/week7/challenge_2

# 32-GPU final recipe, generate only
SBATCH_TIME=01:00:00 \
TRAIN_ITERS=150 \
NNODES=8 TP=2 PP=1 MBS=3 GBS=48 \
RUN_TAG=stage4-confirm-tp2-8n-mbs3 \
./launch_multinode_scaling.sh custom

# Submit the generated job
SBATCH_TIME=01:00:00 \
TRAIN_ITERS=150 \
NNODES=8 TP=2 PP=1 MBS=3 GBS=48 \
RUN_TAG=stage4-confirm-tp2-8n-mbs3 \
./launch_multinode_scaling.sh custom --submit
```

The generated scripts write logs to `tracker/week7/challenge_2/logs/` and include run metadata such as nodes, world size, TP, PP, DP, MBS, GBS, sequence length, backend, and pipeline microbatches.

## Regenerating Summaries and Figures

```bash
cd tracker/week7/challenge_2
./make_week7_figures.sh
```

This refreshes:

- `wk7_stage4_confirm_summary.csv`
- `wk7_stage4_probe_summary.csv`
- `figures/wk7_tp2_tokens_per_gpu.svg`
- `figures/wk7_tp2_total_tokens.svg`
- `figures/wk7_tp2_scaling_efficiency.svg`
- `figures/wk7_parallelism_comparison.svg`

To summarize an arbitrary set of logs:

```bash
python3 summarize_multinode_scaling.py 'logs/*.log' \
  --warmup-start-iteration 30 \
  --output wk7_all_current_summary.csv
```

## Notes

- The final workload is fixed at 32 layers, hidden size 4096, FFN hidden size 14336, 32 attention heads, 8 query groups, sequence length 8192, RoPE, SwiGLU, RMSNorm, untied embeddings, bf16, and Transformer Engine.
- The final data-loader setting is real data with `dataloader_type=single` and `num_workers=4`.
- `MBS=4` was tested on four nodes and failed with OOM after one iteration, with `92648` MB peak reserved memory observed in the log.
- The Week 7 result writeup is [`tracker/week7/challenge_2/wk7_multinode_scaling_results.md`](./tracker/week7/challenge_2/wk7_multinode_scaling_results.md).
