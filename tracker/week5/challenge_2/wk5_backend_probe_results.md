# Week 5 Backend Probe Results

- setup: `8b`, 1 node, `TP=4`, `PP=1`, `seq=12288`, `mbs=gbs=1`
- path: GPT pretraining only, `pretrain_gpt.py`, `transformer_impl=transformer_engine`
- profiler: PyTorch profiler enabled for steps `10-12`
- throughput window: iterations `>= 15`
- status: `3/3` completed; fallback `seq=8192, mbs=2` was not needed

## Commands

```bash
cd /users/course_00206/lsaie-ss26-gipfelsturm-tommaso/tracker/week5/challenge_2
MODEL_PRESET=8b ./launch_backend_probe.sh seq12288-profile
MODEL_PRESET=8b ./launch_backend_probe.sh fallback8192-profile
sbatch generated/seq12288-profile/wk5-8b-s12288-mbs1-prof-auto.sbatch
scancel 2224562
sbatch -p debug generated/seq12288-profile/wk5-8b-s12288-mbs1-prof-auto.sbatch
sbatch -p debug generated/seq12288-profile/wk5-8b-s12288-mbs1-prof-fused.sbatch
sbatch -p debug generated/seq12288-profile/wk5-8b-s12288-mbs1-prof-flash.sbatch
python3 ../../week2/challenge_2/summarize_throughput_logs.py "logs/wk5-8b-s12288-mbs1-prof-*.log" --warmup-start-iteration 15 --output wk5_backend_probe_summary.csv
python3 summarize_profiler_traces.py "/iopsstor/scratch/cscs/course_00206/gipfelsturm/week5/wk5-8b-s12288-mbs1-prof-*/tensorboard/**/*.pt.trace.json*" --output wk5_backend_probe_profiler.csv
```

The first normal-partition auto job (`2224562`) stayed pending on priority, so I canceled it and used the idle `debug` partition for the 50-iteration profiler probes.

## Throughput

| backend | job | mean tokens/sec/GPU | median | p10 | p90 |
|---|---:|---:|---:|---:|---:|
| `auto` | `2224792` | `5465.25` | `5702.50` | `3780.00` | `6839.50` |
| `fused` | `2224828` | `4381.53` | `4147.50` | `1865.00` | `6740.00` |
| `flash` | `2224829` | `3831.75` | `3522.50` | `2207.50` | `6045.50` |

All three runs reported the intended config in the logs: `seq_length=12288`, `micro_batch_size=1`, `global_batch_size=1`, `tensor_model_parallel_size=4`, `use_pytorch_profiler=True`, and the requested `attention_backend`.

Memory was not the limiter at this shape: after iteration 2, max allocated memory was about `39833 MB` per GPU for all three backends.

## Profiler Classification

- `auto` selected the TE fused-attention path: the trace contains `FusedAttnFunc` / `FusedAttnFuncBackward` and cuDNN native SDPA SM90 flash kernels. Main attention kernels: `cudnn_generated_fort_native_sdpa_sm90_flash_bprop...` at `126.21 ms` total and `...flash_fprop...` at `37.84 ms`.
- `fused` used the same TE/cuDNN fused-attention family: `FusedAttnFunc` / `FusedAttnFuncBackward`, with `cudnn_generated_fort_native_sdpa_sm90_flash_bprop...` at `128.46 ms` and `...flash_fprop...` at `38.25 ms`.
- `flash` used the separate flash-attn path: `FlashAttnFunc`, `flash_attn::_flash_attn_forward/backward`, and `void flash::flash_*` kernels. Main kernels were slower: flash backward `204.63 ms`, flash forward `74.61 ms`.

The forced `flash` log also printed the TE warning that flash-attn v3 may provide important Hopper support or performance improvements. That is a concrete clue for why explicit `flash` underperforms here.

## Interpretation

This adds a new long-context point beyond the Week 2 matrix. At `seq=12288, mbs=1`, `auto` fits and is the best of the three profiler-enabled runs. The trace answers the main backend question: `auto` behaves like the forced TE `fused` path, not the explicit flash-attn path. The slower forced `flash` result is explained by different kernels plus the flash-attn v3 warning.

Next high-signal step: if we want a clean throughput number rather than a profiler probe, rerun only `auto` and `fused` at `seq=12288, mbs=1` with the profiler disabled and a longer post-warmup window. The backend classification itself does not need another broad sweep.
