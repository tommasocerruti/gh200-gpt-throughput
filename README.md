# LSAI 2026 Gipfelsturm Project

This repository is our private workspace around the [official course repository](https://github.com/swiss-ai/lsaie-ss26-gipfelsturm).

The original course repository is stored under [`gipfelsturm/`](./gipfelsturm) as a Git subtree.

To pull course updates, run this from the repository root:

```bash
git subtree pull --prefix=gipfelsturm upstream main --squash
git submodule update --init --recursive
```

Do not run `git merge upstream/main` for this purpose: that would merge the professor repository into the root of this repository instead of updating only [`gipfelsturm/`](./gipfelsturm).

Work progress is stored under [`tracker/`](./tracker).
