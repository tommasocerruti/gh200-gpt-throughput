# Experiment: Model Scaling vs Throughput (30 min Budget)

## Goal

Evaluate the trade-off between model size and training efficiency under a fixed wall-clock budget (30 minutes), aiming to achieve the lowest evaluation loss.

## Models Tested

* 350M (high throughput, lower capacity)
* 760M (balanced baseline)
* 1.5B (lower throughput, higher capacity)

## Methodology

1. **Measure Throughput**

   * Run each model in `throughput` mode for ~50 iterations:

     ```bash
     ./launch.sh throughput <model_size> 50 4
     ```
   * Extract `tokens/sec/GPU` from logs.
   * Ignore early iterations (warmup) and compute a **mean value** from stable iterations (e.g., 20–50).

2. **Compute Training Budget**

   ```
   tokens_budget = tokens/sec/GPU × num_GPUs × time_seconds
   ```

3. **Compute Tokens per Step**

   ```
   tokens_per_step = global_batch_size × sequence_length
   ```

4. **Compute Number of Steps**

   ```
   steps = tokens_budget / tokens_per_step
   ```

---

## Constants Used

From the SLURM script:

* nodes = 4
* GPUs per node = 4
* num_GPUs = 16
* global_batch_size = 256
* sequence_length = 4096
* time = 30 min = 1800 sec

```
tokens_per_step = 256 × 4096 = 1,048,576 tokens
```

---

## Calculation: 350M

From stable log iterations:

* mean tokens/sec/GPU ≈ 44,760

### Global Throughput

```
44,760 × 16 = 716,160 tokens/sec
```

### Total Tokens in 30 min

```
716,160 × 1800 ≈ 1.29 × 10^9 tokens
```

### Number of Steps

```
1.29e9 / 1.048e6 ≈ 1230 steps
```

### Final Estimate

```
≈ 1100–1200 steps (with safety margin)
```

---

## Calculation: 760M

From logs:

* mean tokens/sec/GPU ≈ 46,000

### Global Throughput

```
46,000 × 16 = 736,000 tokens/sec
```

### Total Tokens in 30 min

```
736,000 × 1800 ≈ 1.32 × 10^9 tokens
```

### Number of Steps

```
1.32e9 / 1.048e6 ≈ 1263 steps
```

### Final Estimate

```
≈ 1150–1200 steps (with safety margin)
```

---

## Calculation: 1.5B

From stable log iterations:

* mean tokens/sec/GPU ≈ 34,095

### Global Throughput

```
34,095 × 16 = 545,520 tokens/sec
```

### Total Tokens in 30 min

```
545,520 × 1800 ≈ 9.82 × 10^8 tokens
```

### Number of Steps

```
9.82e8 / 1.048e6 ≈ 936 steps
```

### Final Estimate

```
≈ 850–900 steps (with safety margin)
```

---

## Summary

| Model | Mean tokens/sec/GPU | Estimated Steps | Safe Step Range |
| ----- | ------------------: | --------------: | --------------: |
| 350M  |             ~44,760 |           ~1230 |       1100–1200 |
| 760M  |             ~46,000 |           ~1263 |       1150–1200 |
| 1.5B  |             ~34,095 |            ~936 |         850–900 |

---

## Next Steps

* Run training with the computed step budgets
* Compare final evaluation loss across the three models
* Decide whether lower loss comes mainly from higher throughput or larger model capacity
