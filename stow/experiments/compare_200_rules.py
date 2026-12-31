"""Evaluate S2 Rules policies without retraining on 200-container vessels.

Run from the repository root, with the original 45-box baselines_rules outputs present:
    .venv/bin/python stow/experiments/compare_200_rules.py
    .venv/bin/python stow/experiments/compare_200_rules.py --other-orders

The default order uses the selected final checkpoint at K=1 and 4. Alternative
orders use zero-shot, mixed and specialised policies at K=4. Each MILP plan
is replayed with all rules. Existing complete rows in the output directory
are reused; choose a fresh --out after changing configuration or checkpoints.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from multiprocessing import Pool
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from envs.stowage_size import make_stowage_env
from group_assign.bay_milp import solve_all
from group_assign.cargo import check_plan
from group_assign.cargo_milp import CargoModel
from group_assign.config import load_config, seed_list
from group_assign.heuristics import execute_plan
from group_assign.instance import YardModel

CFG = load_config("scenario_200_rules.yaml")
SEEDS = list(map(int, seed_list(CFG["instances"]["test"])))
ORDERS = ("layer", "layer-side", "column", "column-side")
METHODS = ("isq", "rld2", "srl")


def config(order):
    cfg = deepcopy(CFG["environment"])
    cfg["cargo"]["sequencer"] = order
    return cfg


def one(key):
    order, s = key
    env = make_stowage_env(config(order))
    env.reset(seed=s)
    assert env.inst.n_containers == env.inst.horizon == 200 and env.rules is not None
    windows = (1, 2, 4, 8, 15, 200) if order == "layer" else (4, 200)
    plans = solve_all(env, windows)
    row = {"order": order, "case": s}
    if s in (3000000, 3000023, 3000199):
        # Independent check with the original 200-slot formulation.
        model = CargoModel(env.inst, env.mass_t, env.needs_power, env.powered, env.limit_t, rules=env.rules)
        sol, val, bound = model.solve(time_limit=60)
        assert val == bound
        row["monolithic"] = int(val)
    for i, (w, plan) in enumerate(plans.items()):
        if i:
            env.reset(seed=s)
        row[f"w{w}"] = execute_plan(env, env.inst, plan)["total_shifters"]
        check_plan(env, plan)
    if "monolithic" in row:
        assert row["monolithic"] == row["w200"]
    assert all(row[f"w{w}"] >= row["w200"] for w in windows)
    env.reset(seed=s)
    yard = YardModel(env.inst)
    plan = []
    for t in range(200):
        c = min(env.cargo_mask.allowed(t), key=lambda c: (yard.n_above(c), c))
        plan.append(c)
        action = yard.yard_index(c)
        yard.retrieve(c)
        env.step(action)
    check_plan(env, plan)
    row["greedy"] = int(env.total_shifters)
    assert row["greedy"] >= row["w200"]
    return row


def policy(args):
    from compare_baselines import read_run, evaluate

    m, k, train, order, seeds, lr = args
    folder = Path("runs/baselines_rules") if train == "layer" else Path("runs/sequencers") / train
    info = read_run(str(folder / f"{m}_lr{lr}_k{k}_s0"))
    cf = info["cfg"]
    if (
        info["seed"] != 0
        or cf["environment"]["num_containers"] != 45
        or cf["environment"]["cargo"].get("sequencer", "layer") != train
    ):
        raise ValueError(f"Incorrect policy checkpoint {info['run']}")
    if cf["group_env"]["group_size"] != k or cf["group_env"]["lookahead_slots"] != 4 - k:
        raise ValueError("Unexpected group size or lookahead")
    cf["environment"] = config(order)
    return [dict(row, train=train, order=order) for row in evaluate((info, seeds))]


def write_results(path, fields, tasks, worker, workers):
    if not tasks:
        return
    start = time.monotonic()
    with Pool(workers) as pool, path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        for i, result in enumerate(pool.imap_unordered(worker, tasks, chunksize=1), 1):
            writer.writerows([result] if isinstance(result, dict) else result)
            f.flush()
            if i == 1 or i % 20 == 0 or i == len(tasks):
                print(f"{path.name}: {i}/{len(tasks)} tasks, {time.monotonic() - start:.1f} s", flush=True)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--other-orders", action="store_true")
    parser.add_argument("--part", choices=["all", "policies", "references"], default="all")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("results/rules_200"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    alt = args.other_orders
    orders = ORDERS[1:] if alt else ORDERS[:1]
    suffix = "_other.csv" if alt else ".csv"
    if args.part != "policies":
        path = args.out / ("references" + suffix)
        done = {(r["order"], int(r["case"])) for r in read_csv(path)}
        tasks = [(o, s) for s in SEEDS for o in orders if (o, s) not in done]
        fields = (
            ["order", "case", "greedy"]
            + (["w4", "w200"] if alt else ["w1", "w2", "w4", "w8", "w15", "w200"])
            + ["monolithic"]
        )
        write_results(path, fields, tasks, one, args.workers)
    if args.part != "references":
        base = json.loads(Path("results/baselines_rules/summary.json").read_text())
        models = (
            [(m, 4, tr, o) for o in orders for tr in ("layer", "mixed", o) for m in METHODS]
            if alt
            else [(m, k, "layer", "layer") for k in (1, 4) for m in METHODS]
        )
        path = args.out / ("policies" + suffix)
        done = {(r["method"], int(r["k"]), r["train"], r["order"], int(r["case"])) for r in read_csv(path)}
        tasks = []
        for i in range(0, len(SEEDS), 5):
            for key in models:
                block = [s for s in SEEDS[i : i + 5] if (*key, s) not in done]
                if block:
                    lr = base["methods"][f"{key[0]} K={key[1]}"]["lr"]
                    tasks.append((*key, block, lr))
        fields = (
            "method",
            "k",
            "train",
            "order",
            "case",
            "seed",
            "lr",
            "reshuffles",
            "inversions",
            "policy_s",
            "discounted",
        )
        write_results(path, fields, tasks, policy, args.workers)


if __name__ == "__main__":
    main()
