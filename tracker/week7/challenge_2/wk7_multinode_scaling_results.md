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

The lower-TP configuration fit and improved per-GPU throughput versus the TP4 baseline, so `TP=2, PP=1` became the preferred scaling candidate. The `TP=1, PP=4` fit test completed, but was slower and must be interpreted with its 8 pipeline microbatches.

## Stage 2 two-node pilots

The three 2-node pilots were submitted with a 1-hour limit, started on `2026-05-16 21:48:43 CEST`, and all completed within roughly 2-5 minutes. Summary CSV: `wk7_stage2_summary.csv`.

| Variant | Job | Nodes | TP | PP | DP | MBS | GBS | Pipeline microbatches | tok/s/GPU mean | Total tok/s | Scaling efficiency | Peak reserved MB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lower-tp | 2256808 | 2 | 2 | 1 | 4 | 2 | 8 | 1 | 7828.07 | 62624.56 | 1.0517 | 62698 | completed |
| pp2 | 2256809 | 2 | 1 | 2 | 4 | 1 | 16 | 4 | 7655.27 | 61242.16 | 1.0285 | 59296 | completed |
| pure-dp | 2256810 | 2 | 4 | 1 | 2 | 2 | 4 | 1 | 7135.49 | 57083.92 | 0.9587 | 35962 | completed |

Decision: prioritize `TP=2, PP=1` for the next scaling batch because it was the best Stage 1 and Stage 2 shape. Keep `TP=1, PP=2` as a secondary candidate. Skip more `TP=4` pure-DP controls unless a later comparison specifically needs one.

## Stage 3 short-walltime scaling

Initially submitted on `2026-05-20 13:04 CEST` with `SBATCH_TIME=00:09:57` and `TRAIN_ITERS=75`. After confirming W&B was disabled, the pending jobs `2324106`, `2324108`, and `2324109` were cancelled and resubmitted at `2026-05-20 14:19 CEST` with W&B enabled. Slurm displays the requested limit as `10:00`.

W&B behavior: if `WANDB_API_KEY` is set, the launcher adds `--wandb-save-dir`, `--wandb-project`, and `--wandb-exp-name`, defaulting to project `gipfelsturm-week7`. The Stage 3 sbatches also enable `--log-timers-to-tensorboard`, `--log-memory-to-tensorboard`, and `--log-world-size-to-tensorboard`, so W&B should receive per-GPU throughput (`tokens-per-sec-per-gpu`), aggregate model throughput, iteration-time, memory, and world-size series.

All three Stage 3 jobs completed on `2026-05-20`; summary CSV: `wk7_stage3_summary.csv`. W&B synced successfully for all runs.

| Variant | Job | Nodes | TP | PP | DP | MBS | GBS | Pipeline microbatches | tok/s/GPU mean | Total tok/s | Scaling efficiency | Peak reserved MB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tp2-4n | 2324232 | 4 | 2 | 1 | 8 | 2 | 16 | 1 | 7776.57 | 124425.12 | 1.0448 | 58318 | completed |
| tp2-8n | 2324234 | 8 | 2 | 1 | 16 | 2 | 32 | 1 | 7670.48 | 245455.36 | 1.0306 | 56138 | completed |
| pp2-4n | 2324235 | 4 | 1 | 2 | 8 | 1 | 32 | 4 | 7415.38 | 118646.08 | 0.9963 | 54896 | completed |

Decision: `TP=2, PP=1` remains the winner. By the main Challenge 2 metric, the best Stage 3 per-GPU throughput is 4-node TP2 (`7776.57` tokens/sec/GPU), with 8-node TP2 close behind (`7670.48` tokens/sec/GPU) while delivering the highest aggregate throughput so far (`245455.36` tokens/sec). PP2 is viable but underperforms TP2 at 4 nodes.

## Stage 4 reliability and final MBS probe

Stage 4 used short-walltime confirmation runs to make the TP2 scaling curve presentation-grade. The main metric remains tokens/sec/GPU; aggregate tokens/sec is reported as the secondary scaling metric. Summary CSVs: `wk7_stage4_confirm_summary.csv` and `wk7_stage4_probe_summary.csv`.

The first Stage 4 reliability/probe pack was out of the queue by `2026-05-21 19:54 CEST`. Three final MBS3 confirmations then completed: job `2347205` for 1-node TP2 MBS3, job `2338622` for 2-node TP2 MBS3, and job `2338623` for 8-node TP2 MBS3. This completes the confirmed 1/2/4/8-node MBS3 curve.

| Variant | Job | Nodes | TP | PP | DP | MBS | GBS | Iters | tok/s/GPU mean | p10-p90 | Total tok/s | Scaling efficiency | Peak reserved MB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| confirm-tp2-1n | 2336260 | 1 | 2 | 1 | 2 | 2 | 4 | 150 | 7824.38 | 7746-7882 | 31297.52 | 1.0512 | 71498 | completed |
| confirm-tp2-1n-mbs3 | 2347205 | 1 | 2 | 1 | 2 | 3 | 6 | 150 | 7853.44 | 7811-7928 | 31413.76 | 1.0551 | 91148 | completed |
| confirm-tp2-2n | 2336261 | 2 | 2 | 1 | 4 | 2 | 8 | 150 | 7792.99 | 7729-7879 | 62343.92 | 1.0470 | 62698 | completed |
| confirm-tp2-2n-mbs3 | 2338622 | 2 | 2 | 1 | 4 | 3 | 12 | 150 | 7859.68 | 7823-7935 | 62877.44 | 1.0560 | 82308 | completed |
| confirm-tp2-4n | 2336262 | 4 | 2 | 1 | 8 | 2 | 16 | 150 | 7679.62 | 7632-7742 | 122873.92 | 1.0318 | 58318 | completed |
| confirm-tp2-8n | 2336263 | 8 | 2 | 1 | 16 | 2 | 32 | 150 | 7726.80 | 7695-7761 | 247257.60 | 1.0381 | 56138 | completed |
| confirm-tp2-4n-mbs3 | 2337583 | 4 | 2 | 1 | 8 | 3 | 24 | 150 | 7860.73 | 7820-7938 | 125771.68 | 1.0561 | 77888 | completed |
| confirm-tp2-8n-mbs3 | 2338623 | 8 | 2 | 1 | 16 | 3 | 48 | 150 | 7837.68 | 7789-7914 | 250805.76 | 1.0530 | 75788 | completed |

The reliability confirmations show that the TP2 MBS2 scaling curve is stable across 1, 2, 4, and 8 nodes. The MBS3 confirmations beat their matched MBS2 confirmations at every node count tested, so MBS3 is a real improvement direction, not just a single noisy pilot.

| Probe | Job | Nodes | TP | PP | DP | MBS | GBS | Iters | tok/s/GPU mean | p10-p90 | Total tok/s | Scaling efficiency | Peak reserved MB | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| probe-tp2-1n-mbs3 | 2337584 | 1 | 2 | 1 | 2 | 3 | 6 | 75 | 7940.85 | 7890-7981 | 31763.40 | 1.0669 | 91148 | completed |
| probe-tp2-2n-mbs3 | 2337585 | 2 | 2 | 1 | 4 | 3 | 12 | 75 | 7950.44 | 7885-7988 | 63603.52 | 1.0682 | 82308 | completed |
| probe-tp2-4n-mbs3 | 2336264 | 4 | 2 | 1 | 8 | 3 | 24 | 75 | 7939.34 | 7882-7982 | 127029.44 | 1.0667 | 77888 | completed |
| probe-tp2-8n-mbs3 | 2337586 | 8 | 2 | 1 | 16 | 3 | 48 | 75 | 7892.89 | 7839-7934 | 252572.48 | 1.0604 | 75788 | completed |
| probe-tp2-4n-mbs4 | 2336265 | 4 | 2 | 1 | 8 | 4 | 32 | 1 | - | - | - | - | 92648 | OOM |

Decision: stop experiments. The presentation-grade claim should use the confirmed TP2 scaling curve and note that MBS3 is the final improvement, with 1-node, 2-node, 4-node, and 8-node MBS3 confirmed at 150 iterations and MBS4 rejected as OOM. The best confirmed per-GPU result is 4-node MBS3 (`7860.73` tokens/sec/GPU), essentially tied with 2-node MBS3 (`7859.68`) and close to 1-node MBS3 (`7853.44`). The best confirmed aggregate throughput is 8-node MBS3 (`250805.76` tokens/sec). No more jobs are needed.

## Figure generation

Added dependency-free SVG plotting scripts:
- `plot_week7_scaling.py` reads the Week 7 summary CSVs and writes presentation figures.
- `make_week7_figures.sh` refreshes Stage 4 summaries and regenerates figures.

Current generated outputs under `figures/`:
- `wk7_tp2_tokens_per_gpu.svg`
- `wk7_tp2_total_tokens.svg`
- `wk7_tp2_scaling_efficiency.svg`
- `wk7_parallelism_comparison.svg`
- `wk7_plot_source_summary.csv`

The figures were refreshed after job `2347205` completed. To regenerate them again:

```bash
cd tracker/week7/challenge_2
./make_week7_figures.sh
```
