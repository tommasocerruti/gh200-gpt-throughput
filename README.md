# LSAI 2026 Gipfelsturm Project

This repository is our private working copy of the [official course repository](https://github.com/swiss-ai/lsaie-ss26-gipfelsturm)

The original course repository contents are stored under [`gipfelsturm/`](./gipfelsturm).

Important: [`gipfelsturm/`](./gipfelsturm) is currently just a folder inside this repository, not a separate Git repository. Running `git` from inside that folder still operates on the outer repository.

Because of that, the following commands do **not** update only `gipfelsturm/`:

```bash
git fetch upstream
git merge upstream/main
```

They merge the professor repository into the root of this repository, which is not the layout we want.

To bring in course updates safely, use one of these approaches instead:

1. Keep a separate clone of the official repository and manually copy or cherry-pick the changes you want into [`gipfelsturm/`](./gipfelsturm).
2. Convert [`gipfelsturm/`](./gipfelsturm) into a proper `git subtree` or submodule setup, then pull updates through that mechanism.

Work progress is stored under [`tracker/`](./tracker).
