# Challenge 2 Tracker

This directory keeps the Challenge 2 throughput campaign artifacts.

## Kept Artifacts

- `week0/challenge2-proposal.md` and `.pdf`: original proposal.
- `week1/challenge_2/`: first throughput sanity run.
- `week2/challenge_2/`: early 8B fit and memory matrix.
- `week5/challenge_2/`: attention-backend probes.
- `week6/challenge_2/`: single-node throughput search, data-loader stabilization, and TP4 reference confirmations.
- `week7/challenge_2/`: final multi-node scaling launcher, summaries, logs, and figures.

Unrelated course directories and personal diary files were removed to keep this repository focused on Challenge 2.

## Main Entry Point

Use `week7/challenge_2` for final reproduction:

```bash
cd tracker/week7/challenge_2
./make_week7_figures.sh
```

See the repository root [`README.md`](../README.md) for the final recipe and reproduction commands.
