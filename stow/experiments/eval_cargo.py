"""Paired held-out S2 benchmark. Use final checkpoints only, never choose a model on the test set."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv
import json

import numpy as np
import torch
from envs.stowage_cargo import FEATURES
from envs.stowage_size import make_stowage_env
from feature_pilot import local_greedy, optimum
from group_assign.cargo import synthetic_data
from group_assign.config import check_disjoint, load_config, seed_list
from group_assign.evaluation import summarize
from group_assign.heuristics import execute_plan, yunqi_greedy_action
from sb3_contrib import MaskablePPO

VARIANTS = ("mlp", "shared", "hidden")


def rollout(env, seed, name, model=None):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 10000000)
    forced = 0
    for _ in range(env.inst.horizon):
        mask = env.action_masks()
        legal = np.flatnonzero(mask)
        forced += int(len(legal) == 1)
        if name == "random":
            a = rng.choice(legal)
        elif name == "greedy":
            a = yunqi_greedy_action(env)
        elif name == "window":
            # A stronger rule with access to the same demand-window features as PPO.
            over, under = FEATURES.index("above_overlapping"), FEATURES.index("below_overlapping")
            a = min(legal, key=lambda i: (obs[i, over], -obs[i, under], obs[i, 1], obs[i, 2], i))
        else:
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            a = action.item()
        if not mask[a]:
            raise RuntimeError(f"Illegal action from {name} at seed {seed}")
        obs, _, done, truncated, info = env.step(int(a))
        if done or truncated:
            break
    if env.vessel_slots_filled != env.inst.horizon or env.current_vessel_slot is not None:
        raise RuntimeError(f"Incomplete plan from {name} at seed {seed}")
    return int(info["total_shifters"]), forced


def benchmark(env, hidden_env, seed, models):
    env.reset(seed=seed)
    data = synthetic_data(env.inst, seed)
    rules = dict(cap=env.limit_t, powered=env.n_powered)
    loaded = local_greedy(env.inst, data, **rules)
    plan, cost = optimum(env.inst, data, **rules)
    if execute_plan(env, env.inst, plan)["total_shifters"] != cost:
        raise RuntimeError(f"MILP cost disagrees with simulator for seed {seed}")
    row = dict(seed=seed, optimal=cost, local_loaded=loaded)
    for name in ["random", "greedy", "window", *models]:
        scenario = hidden_env if name.startswith("hidden_") else env
        value, forced = rollout(scenario, seed, name, models.get(name))
        if value < cost:
            raise RuntimeError(f"{name} beat the MILP optimum on seed {seed}")
        row[name] = value
        row[name + "_forced"] = forced
    return row


def report(rows, horizon, seeds):
    def col(k):
        return np.array([r[k] for r in rows])

    result = {
        "test_cases": len(rows),
        "horizon": horizon,
        "training_seeds": seeds,
        "local_greedy_completed": int((col("local_loaded") == horizon).sum()),
        "optimal_mean": col("optimal").mean(),
    }
    # Keep one paired observation per scenario. Repeated PPO runs on the same
    # yard are not independent samples. CI is over scenarios, conditional on the runs.
    for name in ["random", "greedy", "window", *VARIANTS]:
        keys = [f"{name}_{s}" for s in seeds] if name in VARIANTS else [name]
        scores = np.stack([col(k) for k in keys])
        mean = scores.mean(0)
        stats = result[name] = {
            "mean_shifters": mean.mean(),
            "run_means": scores.mean(1).tolist(),
            "completed": int(scores.size),  # incomplete rollouts fail the benchmark
            "optimal_fraction": (scores == col("optimal")).mean(),
            "forced_fraction": np.mean([col(k + "_forced") for k in keys]) / horizon,
            "gap_to_optimal": (mean - col("optimal")).mean(),
        }
        for reference in ["greedy", "window"]:
            delta = summarize((mean - col(reference)).tolist())
            stats["minus_" + reference] = [delta[k] for k in ("mean", "ci95_low", "ci95_high")]
    diff = np.mean([col(f"shared_{s}") - col(f"hidden_{s}") for s in seeds], axis=0)
    delta = summarize(diff.tolist())
    result["shared"]["minus_hidden"] = [delta[k] for k in ("mean", "ci95_low", "ci95_high")]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/s2_cargo"))
    parser.add_argument("--out", type=Path, default=Path("results/s2_cargo"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config("scenario_s2_cargo.yaml")
    split = cfg["instances"]
    cases = seed_list(split["test"])
    models = {}
    for name in VARIANTS:
        expected = json.loads(json.dumps(cfg["environment"]))
        policy = "shared" if name == "hidden" else name
        if name == "hidden":
            expected["cargo_features"] = False
        for s in args.seeds:
            key = f"{name}_{s}"
            path = args.runs / key
            run = json.loads((path / "summary.json").read_text())["config"]
            if run["environment"] != expected:
                raise ValueError(f"{key} used a different environment")
            if run["p2p"]["seed"] != s or run["p2p"]["policy"] != policy:
                raise ValueError(f"{key} has the wrong policy or training seed")
            if check_disjoint(run["instances"]["train"], cases) or check_disjoint(
                run["instances"]["eval"], cases
            ):
                raise ValueError(f"Test seeds overlap training or validation in {key}")
            models[key] = MaskablePPO.load(path / "model.zip", device="cpu")
    env = make_stowage_env(cfg["environment"])
    hidden_env = make_stowage_env(dict(cfg["environment"], cargo_features=False))
    rows = []
    for seed in cases:
        rows.append(benchmark(env, hidden_env, seed, models))
        if len(rows) % 25 == 0:
            print(f"Verified {len(rows)}/{len(cases)} scenarios", flush=True)
    env.close()
    hidden_env.close()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "test.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(report(rows, env.inst.horizon, args.seeds), indent=2)
    (args.out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
