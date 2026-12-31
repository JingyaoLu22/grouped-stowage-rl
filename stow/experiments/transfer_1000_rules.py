"""Frozen 45-box policies (gamma_B = 0.203, three training seeds) on 1,000-container vessels with all cargo rules.

    .venv/bin/python stow/experiments/transfer_1000_rules.py [vessels] [workers]

Complete rows in results/transfer_1000_rules are reused, so an interrupted run can be restarted.
Every plan is checked against all rules. Group MILP and the optimum come from the exact bay solver.
"""

import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from compare_baselines import evaluate, read_run
from envs.stowage_cargo import FEATURES
from envs.stowage_size import make_stowage_env
from group_assign.bay_milp import solve_all
from group_assign.cargo import check_plan
from group_assign.config import load_config
from group_assign.heuristics import execute_plan
from group_assign.instance import YardModel

CFG = load_config("scenario_1000_rules.yaml")["environment"]
OUT = Path("results/transfer_1000_rules/cases.csv")
LR = {("isq", 1): "0.001", ("rld2", 1): "0.001"}  # chosen on the 45-box validation vessels
OVER, UNDER = FEATURES.index("above_overlapping"), FEATURES.index("below_overlapping")


def references(s):
    env = make_stowage_env(CFG)
    env.reset(seed=s)
    out = {}
    for w, plan in solve_all(env, (1, 2, 4, 1000)).items():
        env.reset(seed=s)
        out["optimum" if w == 1000 else f"milp_k{w}"] = execute_plan(env, env.inst, plan)["total_shifters"]
        check_plan(env, plan)
    env.reset(seed=s)
    yard, plan = YardModel(env.inst), []
    for t in range(1000):
        c = min(env.cargo_mask.allowed(t), key=lambda c: (yard.n_above(c), c))
        plan.append(c)
        action = yard.yard_index(c)
        yard.retrieve(c)
        env.step(action)
    check_plan(env, plan)
    out["greedy"] = env.total_shifters
    obs, _ = env.reset(seed=s)
    plan = []
    for _ in range(1000):
        legal = np.flatnonzero(env.action_masks())
        a = int(min(legal, key=lambda i: (obs[i, OVER], -obs[i, UNDER], obs[i, 1], obs[i, 2], i)))
        plan.append(int(env.yard_ids[a]))
        obs, *_ = env.step(a)
    check_plan(env, plan)
    out["window"] = env.total_shifters
    return [(n, "", s, int(v), "") for n, v in out.items()]


def run(job):
    m, k, seed, s = job
    if m == "ref":
        return references(s)
    lr = LR.get((m, k), "0.001" if m == "srl" else "0.0003")
    info = read_run(f"runs/baselines_rules/{m}_lr{lr}_k{k}_s{seed}")
    g = info["cfg"]["group_env"]
    assert info["cfg"]["environment"]["num_containers"] == 45 and info["cfg"]["environment"]["cargo"].get("rules")
    assert g["gamma"] == 0.203 and g["discount_mode"] == "per_group" and g["group_size"] == k
    info["cfg"]["environment"] = CFG
    r = evaluate((info, [s]))[0]
    return [(f"{m}_k{k}", seed, s, r["reshuffles"], round(r["policy_s"], 2))]


def main():
    n, workers = int(sys.argv[1]) if len(sys.argv) > 1 else 20, int(sys.argv[2]) if len(sys.argv) > 2 else 6
    done = set()
    if OUT.exists():
        with OUT.open(newline="") as f:
            done = {(r["method"], r["seed"], int(r["case"])) for r in csv.DictReader(f)}
    cases = range(6000000, 6000000 + n)
    jobs = [("ref", 0, 0, s) for s in cases if ("window", "", s) not in done]
    jobs += [(m, k, q, s) for s in cases for m in ("isq", "rld2", "srl") for k in (1, 2, 4) for q in (0, 1, 2)
             if (f"{m}_k{k}", str(q), s) not in done]
    t0 = time.monotonic()
    with Pool(workers) as pool, OUT.open("a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["method", "seed", "case", "reshuffles", "policy_s"])
        for i, rows in enumerate(pool.imap_unordered(run, jobs, chunksize=1), 1):
            w.writerows(rows)
            f.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
