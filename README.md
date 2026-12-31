# Vessel stowage

The simulator fills vessel slots in a fixed order. The goal is to select a matching container for each slot while moving as few blocking containers as possible in the yard.

This project compares heuristics, exact optimisation and reinforcement learning.

## Quick start

With Python 3.12+ and `uv` installed, run these commands from the repository root to compare two heuristics on 50 loading instances.

```bash
uv sync --locked
uv run stow/eval_group.py --config scenario_s2.yaml --methods greedy unblock
```

The `mean` column shows the average number of container shifts per instance. Lower is better.

## Project files

- [Scenarios and settings](stow/configs/)
- [Experiment scripts](stow/experiments/)
- [Results](results/) and [documentation](stow/docs/)

This project was split from [loadmaster-ai/stowage_env](https://github.com/loadmaster-ai/stowage_env) at commit `a24f400` with additional local changes.
