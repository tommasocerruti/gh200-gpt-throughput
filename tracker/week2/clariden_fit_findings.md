# Clariden Fit Findings

## 32B-class TP4 candidate

- `1918139`: `seq=4096`, `mbs=1`, `auto`
  - OOM during startup
- `1918297`: `seq=2048`, `mbs=1`, `auto`, distributed optimizer off
  - OOM after DDP setup
  - single full-rank grad bucket over `7.93B` params per TP rank
- `1918354`: `seq=2048`, `mbs=1`, `auto`, distributed optimizer on, overlap off
  - reaches `training ...`
  - OOM on first optimizer step
  - failure in TE `FusedAdam.initialize_state`

Conclusion: the `~32B, TP=4` candidate does not fit on one 4xGH200 node in this recipe.

## 8B fallback

- `1918850`: `seq=4096`, `mbs=1`, `flash`
  - completes `50/50`
  - steady-state around `5.0k-5.1k tokens/sec/GPU`
  - allocated memory about `25.0 GiB` per GPU
  - max reserved about `29.9 GiB` per GPU

Conclusion: `8b, TP=4` is a runnable fallback surface for backend benchmarking.
