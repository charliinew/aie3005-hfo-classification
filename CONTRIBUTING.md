# How we work

Board: [AIE3005 HFO classification](https://github.com/users/charliinew/projects/1)

## Picking work
Nobody is pre-assigned. The board columns are:

| Column | Meaning |
|---|---|
| Backlog | dependencies not done yet (the issue shows "Blocked by") |
| Ready | can start now |
| In progress | someone is assigned and working on it |
| In review | PR open |
| Done | merged or closed |

1. Take the **top card in Ready**, assign yourself, move it to In progress.
2. When you merge something, look at the Backlog: move every card that is no longer blocked to Ready.
3. Something new comes up? Open an issue with the Task template; it lands on the board.

## Branches and pull requests
- `main` is protected: no direct push, every change goes through a PR with **one approval** from the other person.
- Branch name: `<issue number>-<short-name>`, for example `9-evaluation-module`.
- Open the PR early (draft is fine), with `Closes #<issue>` in the description, and move the card to In review when it is ready.
- Squash merge only; the branch is deleted after merge.
- Before asking for review: `ruff check .`, `ruff format .` and `pytest` pass (CI checks the same).

## Code and data
- Code lives in `src/hfo/` (importable package), one-off scripts in `scripts/`, exploration in `notebooks/`.
- Install once: `pip install -e ".[dev]"` (on the cluster, keep the preinstalled CUDA torch).
- Never commit data, model weights or large outputs (see `.gitignore`). Figures for the report go in `docs/figures/` and are produced by code in the repo.
- Splits are fixed in `splits/`. Nothing (scaler, threshold, feature selection) is ever fitted on the test set.

## Cluster
See [`docs/cluster.md`](docs/cluster.md). Debug locally on a subset first; use the GPU only for full runs, and **release the environment when the runs are done**: the quota counts while it is running.
