# Week 2 8B TP4 Results

- setup: `8b`, `TP=4`, `PP=1`, 1 node
- summary window: iterations `>= 10`
- status: `15/16` completed
- failed point: `seq=8192`, `mbs=2`, `unfused`

## Mean tokens/sec/GPU

### `seq=4096`, `mbs=1`

- `flash`: `5010.54`
- `fused`: `4919.22`
- `auto`: `4442.80`
- `unfused`: `4175.24`

### `seq=4096`, `mbs=2`

- `auto`: `7203.07`
- `fused`: `7012.29`
- `flash`: `6853.61`
- `unfused`: `5407.76`

### `seq=8192`, `mbs=1`

- `fused`: `6822.66`
- `auto`: `6773.46`
- `flash`: `6328.93`
- `unfused`: `3722.54`

### `seq=8192`, `mbs=2`

- `fused`: `7515.05`
- `auto`: `7424.37`
- `flash`: `6583.56`
- `unfused`: failed

## Notes

- `unfused` is the weakest backend and fails at the heaviest point.
- `fused` is best at the heavier `8192` settings.
- `flash` is best only at `4096, mbs=1`.
