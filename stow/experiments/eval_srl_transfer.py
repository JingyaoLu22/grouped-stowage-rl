"""Evaluate frozen 45-box SRL actors on the S5i or S1000 cargo scenario."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv
from time import perf_counter

import numpy as np
import torch
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan
from group_assign.config import check_disjoint, load_config, seed_list
from group_assign.group_env import GroupEnvConfig
from group_assign.heuristics import yunqi_greedy_action
from srl_assign.agent import load_actor
from srl_assign.evaluation import greedy_action
from srl_assign.group_state import SRLGroupEnv

RUNS = Path("runs/srl_cargo")
OUT = Path("results/srl_200")
SCENARIO = Path(__file__).resolve().parents[1] / "configs/srl/s5i_cargo.yaml"


def checkpoints(config, cases):
    for k in (1, 2, 4):
        for seed in range(3):
            run = RUNS / f"k{k}_s{seed}" / "model.pt"
            actor, meta, _ = load_actor(run)
            splits = meta["config"]["instances"]
            if any(check_disjoint(splits[key], cases) for key in ("train", "val", "eval")):
                raise ValueError(f"{run} overlaps the transfer set")
            cfg = GroupEnvConfig(**meta["group_env"])
            if (
                meta["environment"]["num_containers"],
                cfg.group_size,
                cfg.lookahead_slots,
                meta["srl"]["seed"],
                meta["counters"]["assignments"],
            ) != (45, k, 4 - k, seed, 18000):
                raise ValueError(f"Unexpected checkpoint {run}")
            yield k, seed, SRLGroupEnv(config, cfg), actor


def evaluate(case, k, seed, env, actor):
    plan = []
    base = env.base if actor is not None else env
    calls = 0
    start = perf_counter()
    if actor is None:
        base.reset(seed=case)
        while base.current_vessel_slot is not None:
            action = yunqi_greedy_action(base)
            plan.append(int(base.yard_ids[action]))
            base.step(action)
            calls += 1
    else:
        obs = env.reset(case)
        while obs is not None:
            action = greedy_action(actor, obs, torch.device("cpu"))
            plan.extend(int(c) for c in action if c >= 0)
            obs, _, _, _, _ = env.step_group(action)
            calls += 1
    elapsed = perf_counter() - start
    check_plan(base, plan)
    if calls != (base.inst.horizon + k - 1) // k:
        raise RuntimeError("Incorrect number of decisions")
    return dict(
        case=case,
        method="greedy" if actor is None else f"K{k}",
        training_seed=seed,
        boxes=len(plan),
        decisions=calls,
        shifters=int(base.total_shifters),
        elapsed_s=elapsed,
    )


def run(shard, workers, timing):
    torch.set_num_threads(1)
    cfg = load_config(SCENARIO)
    cases = seed_list(cfg["instances"]["eval"])
    config = cfg["environment"]
    models = list(checkpoints(config, cases))
    models.append((1, -1, make_stowage_env(config), None))
    rng = np.random.default_rng(42)
    if timing:
        cases = rng.choice(cases, 10, replace=False).tolist()
        for model in models:
            evaluate(1000000, *model)
    else:
        cases = cases[shard::workers]
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / ("timing.csv" if timing else f"part_{shard}.csv")
    if not timing and target.exists():
        with target.open(newline="") as file:
            saved = list(csv.DictReader(file))
        counts = {}
        for row in saved:
            key = int(row["case"])
            counts.setdefault(key, set()).add((row["method"], int(row["training_seed"])))
        expected = {(f"K{k}", seed) for k in (1, 2, 4) for seed in range(3)} | {("greedy", -1)}
        if not counts.keys() <= set(cases) or any(keys != expected for keys in counts.values()):
            raise ValueError(f"{target} contains a different shard or incomplete case")
        cases = [case for case in cases if case not in counts]
    with target.open("w" if timing else "a", newline="") as file:
        for i, case in enumerate(cases):
            rows = [evaluate(case, *models[index]) for index in rng.permutation(len(models))]
            writer = csv.DictWriter(file, fieldnames=rows[0])
            if file.tell() == 0:
                writer.writeheader()
            writer.writerows(rows)
            file.flush()
            if (i + 1) % 5 == 0:
                print(f"Shard {shard}: {i + 1}/{len(cases)} cases verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["s5i", "s1000"], default="s5i")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers or (args.timing and args.workers != 1):
        parser.error("Use a valid zero-based shard number or a single worker for timing")
    if args.scenario == "s1000":
        SCENARIO = SCENARIO.with_name("s1000_cargo.yaml")
        OUT = Path("results/srl_1000")
    run(args.shard, args.workers, args.timing)
