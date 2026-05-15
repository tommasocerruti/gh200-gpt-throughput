# Week 6 Fixed-8B TP4 Throughput Search

- target: maximize `tokens/sec/GPU` while keeping `8b`, 1 node, `TP=4`, `PP=1`, GPT pretraining, `seq_len >= 4096`
- current bar: Week 2 `seq=8192`, `mbs=2`, `fused`, mean `7515.05` tokens/sec/GPU
- status: completed

## Commands

```bash
cd /users/course_00206/lsaie-ss26-gipfelsturm-tommaso/tracker/week6/challenge_2
./launch_tp4_throughput_search.sh fit-ladder
./launch_tp4_throughput_search.sh data-pipeline
python3 summarize_wk6_logs.py "logs/wk6-8b-fit-*.log" --warmup-start-iteration 15 --output wk6_tp4_search_summary.csv
python3 summarize_wk6_logs.py "logs/wk6-8b-data-*.log" --warmup-start-iteration 15 --output wk6_data_pipeline_summary.csv
python3 summarize_wk6_logs.py "logs/wk6-8b-confirm-*.log" --warmup-start-iteration 30 --output wk6_confirm_summary.csv
```

## Notes

- The launcher keeps the fixed 8B architecture and `TP=4`.
- `unfused` is excluded from this search because Week 2 showed it is both slower and less stable.
- Best valid real-data setting found: `seq=8192`, `mbs=2`, `attention_backend=fused`, `dataloader_type=single`, `num_workers=4`, distributed optimizer on, grad/param overlap on.
- The best 100-iteration real-data pilot was `single-w4`: mean `7493.71`, median `7497.0`, p10 `7425.5`, p90 `7551.0` tokens/sec/GPU over iterations `>=15`.
- Two 150-iteration confirmations of the same setting, summarized over iterations `>=30`, gave `7393.08` and `7492.98` tokens/sec/GPU; average `7443.03`.
- This did not cleanly beat the Week 2 short-window best `7515.05`, but it fixed the sustained-run collapse seen with the original `num_workers=1` recipe.

## Fit Ladder

- `4096, mbs=8` and `4096, mbs=12` fit and showed high burst throughput, but the means were unstable (`7214.62` and `6565.71`).
- `4096, mbs=16` OOMed.
- `8192, mbs=3` and `8192, mbs=4` fit but were slower than `8192, mbs=2`.
- `12288, mbs=2` fit but was much slower (`4306.81`).

## Backend And Runtime Checks

- Longer 100-iteration backend comparisons with the original `num_workers=1` setting were dominated by stalls (`8192/mbs2`: auto `4171.01`, fused `3254.28`), so they were not useful as backend winners.
- Runtime ablations on `8192/mbs2/fused` did not help: TE attention CUDA graph `4294.23`, TE layer CUDA graph `4444.41`, overlap off `4367.43`, distopt off `4395.34`, versus baseline `4877.07` in that noisy window.
- CUDA graph variants require `NCCL_GRAPH_REGISTER=0` with the current `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the launcher now sets this for CUDA graph variants.

## Data Pipeline Probe

- The real win was data loader workers:
  - `single-w4`: `7493.71`
  - `single-w3`: `7482.26`
  - `single-w5`: `7448.71`
  - `single-w8`: `7375.14`
  - `cyclic-w4`: `7345.67`
  - `single-w2`: `7342.27` mean, despite median `7516.0`, because one large stall remained.
- `single-w4-cache` failed before training: Megatron asserts that `--dataloader-fast-cache-load` cannot be used with `--data-path`; it requires split-specific data args.
- `mock-w1` was not higher (`7421.37`), so the useful improvement is not simply "avoid real data"; the stable setting is real data with `num_workers=4`.

## Takeaway

Use `seq=8192`, `mbs=2`, `fused`, `dataloader_type=single`, `num_workers=4` as the best fixed-8B TP4 recipe found so far. It is not a confirmed new record over the Week 2 short-window mean, but it is the strongest sustained real-data configuration and avoids the severe stalls from the earlier `num_workers=1` runs.
