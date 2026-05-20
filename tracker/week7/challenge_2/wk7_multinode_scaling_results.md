# Week 7 Multi-Node Scaling Results

## Stage 0 tooling

Status: completed tooling only. No Stage 1 jobs were submitted.

Added:
- `launch_multinode_scaling.sh` for `stage1` and `custom` sbatch generation.
- `summarize_multinode_scaling.py` for Week 7 log summaries with multi-node metadata, total tokens/sec, scaling efficiency, and peak memory.
- Stage 1 sbatches under `generated/stage1` for:
  - `NNODES=1 TP=4 PP=1 DP=1 MBS=2 GBS=2 SEQ=8192 BACKEND=fused`
  - `NNODES=1 TP=2 PP=1 DP=2 MBS=2 GBS=4 SEQ=8192 BACKEND=fused`
  - `NNODES=1 TP=1 PP=4 DP=1 MBS=1 GBS=16 SEQ=8192 BACKEND=fused`

Validation run:
- `bash -n tracker/week7/challenge_2/launch_multinode_scaling.sh`
- `python3 -m py_compile tracker/week7/challenge_2/summarize_multinode_scaling.py`
- `cd tracker/week7/challenge_2 && ./launch_multinode_scaling.sh stage1`
- `bash -n` on all generated Stage 1 sbatches.
- `rg` inspection confirmed `pretrain_gpt.py`, transformer engine, fused backend, `num_workers=4`, intended parallelism/batch/sequence settings, multi-node torchrun rendezvous, and no profiler flags.
- Smoke-tested the summarizer on Week 6 confirmation logs with output to `/tmp/wk7_smoke_from_wk6.csv`.

The default scaling-efficiency baseline is the Week 6 sustained 1-node value, `7443.03 tokens/sec/GPU`, configurable with `--baseline-tokens-per-sec-per-gpu`.

No Megatron source files were edited.

## Stage 1 single-node sanity

All Stage 1 pilots completed on one 4-GPU node with `seq=8192`, `backend=fused`, `TRAIN_ITERS=75`, transformer engine, distributed optimizer, overlap grad reduce, overlap param gather, and real-data loading with `dataloader_type=single`, `num_workers=4`.

| Variant | Job | TP | PP | DP | MBS | GBS | Pipeline microbatches | tok/s/GPU mean | Total tok/s | Peak reserved MB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | 2254394 | 4 | 1 | 1 | 2 | 2 | 1 | 7537.10 | 30148.40 | 44782 | completed |
| lower-tp | 2255937 | 2 | 1 | 2 | 2 | 4 | 1 | 7794.49 | 31177.96 | 71498 | completed |
| pp-fit-gbs8 | 2256761 | 1 | 4 | 1 | 1 | 8 | 8 | 6809.52 | 27238.08 | 62418 | completed |

The lower-TP configuration fit and improved throughput versus the TP4 baseline, so `TP=2, PP=1` became the preferred scaling candidate. The `TP=1, PP=4` fit test completed, but was slower and must be interpreted with its 8 pipeline microbatches.

## Stage 2 two-node pilots

The three 2-node pilots were submitted with a 1-hour limit, started on `2026-05-16 21:48:43 CEST`, and all completed within roughly 2-5 minutes. Summary CSV: `wk7_stage2_summary.csv`.

| Variant | Job | Nodes | TP | PP | DP | MBS | GBS | Pipeline microbatches | tok/s/GPU mean | Total tok/s | Scaling efficiency | Peak reserved MB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lower-tp | 2256808 | 2 | 2 | 1 | 4 | 2 | 8 | 1 | 7828.07 | 62624.56 | 1.0517 | 62698 | completed |
| pp2 | 2256809 | 2 | 1 | 2 | 4 | 1 | 16 | 4 | 7655.27 | 61242.16 | 1.0285 | 59296 | completed |
| pure-dp | 2256810 | 2 | 4 | 1 | 2 | 2 | 4 | 1 | 7135.49 | 57083.92 | 0.9587 | 35962 | completed |

Decision: prioritize `TP=2, PP=1` for the next scaling batch because it was the best Stage 1 and Stage 2 shape. Keep `TP=1, PP=2` as a secondary candidate. Skip more `TP=4` pure-DP controls unless a later comparison specifically needs one.

## Stage 3 short-walltime scaling queue

Initially submitted on `2026-05-20 13:04 CEST` with `SBATCH_TIME=00:09:57` and `TRAIN_ITERS=75`. After confirming W&B was disabled, the pending jobs `2324106`, `2324108`, and `2324109` were cancelled and resubmitted at `2026-05-20 14:19 CEST` with W&B enabled. Slurm displays the requested limit as `10:00`.

W&B behavior: if `WANDB_API_KEY` is set, the launcher adds `--wandb-save-dir`, `--wandb-project`, and `--wandb-exp-name`, defaulting to project `gipfelsturm-week7`. The Stage 3 sbatches also enable `--log-timers-to-tensorboard`, `--log-memory-to-tensorboard`, and `--log-world-size-to-tensorboard`, so W&B should receive throughput, `tokens-per-sec-per-gpu`, iteration-time, memory, and world-size series.

| Variant | Job | Nodes | TP | PP | DP | MBS | GBS | Pipeline microbatches | Seq | Status at submit check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tp2-4n | 2324232 | 4 | 2 | 1 | 8 | 2 | 16 | 1 | 8192 | pending, maintenance reservation |
| tp2-8n | 2324234 | 8 | 2 | 1 | 16 | 2 | 32 | 1 | 8192 | pending, maintenance reservation |
| pp2-4n | 2324235 | 4 | 1 | 2 | 8 | 1 | 32 | 4 | 8192 | pending, maintenance reservation |
