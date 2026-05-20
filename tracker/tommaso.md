## Week 0
Wrote the [initial proposal](./week0/challenge2-proposal.pdf) to be submitted.

## Week 1
Got familiar with the Gipfelsturm repository and the official Challenge #2 workflow, including the end-to-end path `launch.sh -> sbatch -> srun -> torchrun -> pretrain_gpt.py`, the shared dataset/tokenizer/storage layout, and the relevant Megatron-LM / Megatron Core / Transformer Engine attention stack. I also debugged the local Clariden setup issues needed for my personal run (EDF `alps3.toml`, SLURM account, repo `WORKDIR`) and ran one official throughput sanity experiment from the `README.md` (`./launch.sh throughput 125m 50 1`, job `1908424`) end to end, confirming dataset loading, distributed initialization, and throughput logging. Relevant Week 1 artifacts are in [tracker/week1](./week1).

## Week 2
Tried the original `~32B, TP=4` target first, but it did not fit on one 4xGH200 node. Switched to an `8b, TP=4` fallback with the same backend-comparison structure. Ran the full fallback matrix on Clariden: `15/16` jobs completed; only `seq=8192, mbs=2, unfused` failed. Results are in [tracker/week2/wk2_8b_summary.csv](./week2/wk2_8b_summary.csv) and [tracker/week2/wk2_8b_results.md](./week2/wk2_8b_results.md). Fit notes are in [tracker/week2/clariden_fit_findings.md](./week2/clariden_fit_findings.md).


## Week 3
Skipped

## Week 4
Skipped

## Week 5
Continued Challenge 2 on the attention-backend path only. Added a Week 5 backend probe in [tracker/week5/challenge_2](./week5/challenge_2), using GPT pretraining with `8b`, 1 node, `TP=4`, `PP=1`, `seq=12288`, `mbs=1`, and PyTorch profiler steps `10-12`. All three primary jobs completed on Clariden debug: `auto` (`2224792`), `fused` (`2224828`), and `flash` (`2224829`); the fallback `8192, mbs=2` mode was not needed. Throughput over iterations `>=15`: `auto` mean/median `5465/5703` tokens/sec/GPU, `fused` `4382/4148`, `flash` `3832/3523`. Profiler traces show `auto` and `fused` both using TE `FusedAttnFunc` with cuDNN native SDPA SM90 flash kernels, while forced `flash` uses `FlashAttnFunc` / `flash::flash_*` kernels and logs the flash-attn v3 performance warning. Results are summarized in [tracker/week5/challenge_2/wk5_backend_probe_results.md](./week5/challenge_2/wk5_backend_probe_results.md).


## Week 6
Ran a fixed-8B, 1-node, `TP=4`, `PP=1` throughput search for Challenge 2 in [tracker/week6/challenge_2](./week6/challenge_2). The fit ladder did not find a better model/shape point than `seq=8192, mbs=2, fused`: higher microbatches either slowed down or OOMed (`4096, mbs=16`), and `12288, mbs=2` was much slower. Runtime knobs also did not help: TE CUDA graph variants, overlap off, and distributed optimizer off were all below the baseline. The useful discovery was the input pipeline: the original `num_workers=1` setting caused severe long-window stalls, while real-data `dataloader_type=single, num_workers=4` stabilized `8192, mbs=2, fused` at `7493.71` tokens/sec/GPU over a 100-iteration pilot (`>=15` window). Two 150-iteration confirmations gave `7393.08` and `7492.98` (`>=30` window), so this is not a clean confirmed beat of the Week 2 short-window best `7515.05`, but it is the best sustained real-data TP4 recipe found so far. Results are in [tracker/week6/challenge_2/wk6_best_throughput_results.md](./week6/challenge_2/wk6_best_throughput_results.md).


## Week 7

Extended Challenge 2 into multi-node scaling in [tracker/week7/challenge_2](./week7/challenge_2). Stage 1 single-node sanity showed `TP=2, PP=1` was the best 4-GPU shape (`7794.49` tokens/sec/GPU), while `TP=1, PP=4` fit but was slower (`6809.52` tokens/sec/GPU with 8 pipeline microbatches). Stage 2 two-node pilots all completed: `TP=2, PP=1` remained best (`7828.07` tokens/sec/GPU, `62624.56` total tokens/sec, scaling efficiency `1.0517`), `TP=1, PP=2` was competitive (`7655.27`, efficiency `1.0285`), and `TP=4, PP=1` underperformed (`7135.49`, efficiency `0.9587`). Submitted the next short-walltime Stage 3 batch with W&B enabled and `TRAIN_ITERS=75`: 4-node TP2 (`2324232`), 8-node TP2 (`2324234`), and 4-node PP2 (`2324235`). Results are in [tracker/week7/challenge_2/wk7_multinode_scaling_results.md](./week7/challenge_2/wk7_multinode_scaling_results.md).
