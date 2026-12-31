# Vessel stowage

Simulator, exact optimisation and reinforcement learning for loading containers from a yard onto a vessel in a fixed slot order.

Use Python 3.12 or later and uv. Run commands from the directory containing this README.

```bash
uv sync --locked
```

## Usage

The simulator fixes the order of vessel slots. Each decision selects a yard container that matches the required group. The cost is the number of containers shifted to reach it.

Use `scenario_s2.yaml` for 45 containers in eight groups. Use `scenario_s2_size.yaml` to require one container length per vessel stack. The first container sets the stack length. The action mask also checks that a complete loading remains feasible.

For 200 containers with all S2 cargo rules, use `scenario_200_rules.yaml` (10 bays, 5 rows, 4 tiers, 39 classes). See the [transfer benchmark](stow/docs/RULES_200.md) for the frozen policies, group MILP and full-horizon comparison.

Compare heuristics with the full-horizon MILP on three held-out instances.

```bash
uv run stow/eval_group.py --config scenario_s2_size.yaml --set instances.eval.count=3 --methods greedy unblock rolling_milp:4 milp
```

Train the point-to-point PPO, group DQN (ISQ), or structured RL (SRL) policy on the same scenario. The group size specifies how many consecutive slots the policy fills per decision.

```bash
uv run stow/train_p2p_baseline.py --config scenario_s2_size.yaml algo_p2p_ppo.yaml --out runs/ppo
uv run stow/train_group.py --config scenario_s2_size.yaml algo_group_dqn.yaml --set group_env.group_size=4 --out runs/isq
SCEN=s2_size bash stow/run_srl.sh s2_size_rel rel 4 0
```

Evaluate the saved policies on held-out seeds.

```bash
uv run stow/eval_group.py --config scenario_s2_size.yaml --methods sb3:runs/ppo group:runs/isq --out results/group
uv run stow/eval_srl.py --runs runs/srl/s2_size_rel --split test --out results/srl
```

The scenario files live in `stow/configs/group/`. SRL overlays live in `stow/configs/srl/`. Later configuration files override earlier values. Use `--set key=value` for individual settings.

### Layout

| Path | Contents |
| --- | --- |
| `stow/envs/` | Simulators: the original `StowageEnv`, container lengths (`stowage_size.py`), stack mass, reefer power and the optional cargo rules (`stowage_cargo.py`). |
| `stow/group_assign/` | Instances, heuristics, MILP models, feasibility masks and the group DQN (ISQ). |
| `stow/srl_assign/` | Structured RL: actor, critic, combinatorial layer and evaluation. |
| `stow/diffusion_assign/` | RL-D2 baseline: masked diffusion policy with the forward KL loss (Ma et al., ICML 2026). |
| `stow/algorithms/`, `stow/spge.py` | The original SB3 baselines and their registry. |
| `stow/configs/` | Scenarios and algorithm settings (`group/`), SRL overlays (`srl/`), original baselines (`spge.*.yaml`). |
| `stow/train_*.py`, `stow/eval_*.py` | Training and evaluation entry points. |
| `stow/experiments/` | Scripts that produced the reported comparisons. Each docstring gives its command. |
| `stow/tests/` | Regression tests. Run each file with `uv run stow/tests/<file>`. |
| `stow/docs/` | Write-ups: [cargo simulator](stow/docs/CARGO.md), [SRL group sizes](stow/docs/SRL_CARGO.md), [transfer to larger vessels](stow/docs/SRL_TRANSFER.md), [200 containers with all rules](stow/docs/RULES_200.md). |

Outputs go to `runs/` (checkpoints, not tracked by git) and `results/` (tables and figures, tracked).

### Experiments

| Command | Purpose |
| --- | --- |
| `bash stow/experiments/run_cargo.sh` | Point-to-point PPO, rules and the MILP optimum on S2 with mass and power limits. |
| `bash stow/experiments/run_srl_cargo.sh 0` then `bash stow/experiments/eval_srl_cargo.sh` | SRL with K = 1, 2, 4 on the same scenario. |
| `bash stow/experiments/run_compare_srl_ppo.sh` | Paired SRL against point-to-point PPO on the 200 held-out cases. |
| `bash stow/experiments/run_compare_levels.sh` | SRL K = 1, 2, 4 as rules are added: classes only, container lengths, then mass and power. |
| `bash stow/experiments/run_baselines_rules.sh` then `uv run stow/experiments/compare_baselines.py --runs runs/baselines_rules/*_s?` | RL-D2, ISQ and SRL with K = 1, 4 on S2 with the extra cargo rules, discounted per group. |
| `uv run stow/experiments/group_milp.py` | Rolling-window (group) MILP against the full-horizon MILP. |
| `bash stow/experiments/run_srl_transfer.sh` | Frozen SRL policies on 200-container vessels. |
| `uv run stow/experiments/s1000_groups_run.py 0` | Frozen policies on 1,000 containers with 40, 25 and 20 pre-stow classes. |
| `uv run stow/experiments/s10000_run.py 5000000 K4 0` | One frozen-policy rollout on 10,000 containers. `s10000_optimum.py` gives the exact optimum. |
| `uv run stow/experiments/feature_pilot.py` | Compare synthetic weight limits, reefer power and fixed slot assignments. Writes `results/container_features/pilot.csv`. |

### Original baselines

| Command | Purpose |
| --- | --- |
| `uv run --extra ilp stow/eval_group.py --config scenario_s2.yaml --methods ilp_existing` | Run the PuLP look-ahead heuristic. The full-horizon MILP uses SciPy and needs no extra packages. |
| `uv run stow/train_spge.py --config spge.ppo.yaml` | Train the multi-crane PPO baseline. Set `WANDB_MODE=disabled` to disable online tracking. |
| `uv run --extra hpo stow/hpo_spge.py --config spge.sb3hpo.yaml` | Tune a baseline with Optuna. |

## Tests

Run all test files after a change to the simulator, the masks or the policies.

```bash
for f in stow/tests/test_*.py; do uv run "$f" || break; done
```

## Origin

This repository was split from [loadmaster-ai/stowage_env](https://github.com/loadmaster-ai/stowage_env) at commit `a24f400` plus later uncommitted work. The yard stacking part (`stack/`) was left out.

Files that already existed in that repository, some modified since: `stow/envs/` except `stowage_size.py` and `stowage_cargo.py`, `stow/algorithms/`, `stow/configs/spge.*.yaml`, `stow/main.py`, `stow/train_spge.py`, `stow/hpo_spge.py`, `stow/ilp_solver.py` and `stow/ilp_solver_mc.py`. The other files under `stow/` were added later.
