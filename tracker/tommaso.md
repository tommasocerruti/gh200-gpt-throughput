## Week 0
Wrote the [initial proposal](./week0/challenge2-proposal.pdf) to be submitted.

## Week 1
Got familiar with the Gipfelsturm repository and the official Challenge #2 workflow, including the end-to-end path `launch.sh -> sbatch -> srun -> torchrun -> pretrain_gpt.py`, the shared dataset/tokenizer/storage layout, and the relevant Megatron-LM / Megatron Core / Transformer Engine attention stack. I also debugged the local Clariden setup issues needed for my personal run (EDF `alps3.toml`, SLURM account, repo `WORKDIR`) and ran one official throughput sanity experiment from the `README.md` (`./launch.sh throughput 125m 50 1`, job `1908424`) end to end, confirming dataset loading, distributed initialization, and throughput logging. Relevant Week 1 artifacts are in [tracker/week1](./week1).

## Week 2
Tried the original `~32B, TP=4` target first, but it did not fit on one 4xGH200 node. Switched to an `8b, TP=4` fallback with the same backend-comparison structure. Ran the full fallback matrix on Clariden: `15/16` jobs completed; only `seq=8192, mbs=2, unfused` failed. Results are in [tracker/week2/wk2_8b_summary.csv](./week2/wk2_8b_summary.csv) and [tracker/week2/wk2_8b_results.md](./week2/wk2_8b_results.md). Fit notes are in [tracker/week2/clariden_fit_findings.md](./week2/clariden_fit_findings.md).


## Week 3


## Week 4


## Week 5


## Week 6


## Week 7
