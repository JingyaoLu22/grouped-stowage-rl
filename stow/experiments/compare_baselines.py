"""RL-D2, ISQ and SRL against the MILP optimum on S2 with the extra cargo rules.

    .venv/bin/python stow/experiments/compare_baselines.py --runs runs/baselines_rules/*_s? \
        --out results/baselines_rules

For every method and group size the learning rate with the best final validation score (mean over the
training seeds) is kept. Only these runs see the test cases, always with the model of the last step.
Every plan is replayed in the simulator and checked against all rules. `discounted` is the cost under
the training reward: reshuffles of group b times gamma^b. It is comparable for equal K only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from compare_rules import milp_case
from diffusion_assign import agent as diffusion_agent
from diffusion_assign import diffusion
from group_assign.cargo import check_plan
from group_assign.cargo_rules import priority_inversions
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig
from group_assign.nets import GroupNet, to_torch
from srl_assign import agent as srl_agent
from srl_assign.evaluation import greedy_action
from srl_assign.group_state import CargoStageEnv, SRLGroupEnv

NAME = re.compile(r"(?P<method>rld2|srl|isq)_lr(?P<lr>[\d.]+)_k(?P<k>\d+)_s(?P<seed>\d+)$")
CPU = torch.device("cpu")


def read_run(run):
    m = NAME.search(os.path.normpath(run)).groupdict()
    with open(os.path.join(run, "run_config.json")) as f:
        cfg = json.load(f)["config"]
    curve, column = (
        ("eval.csv", "eval_mean_shifters") if m["method"] == "isq" else ("curve.csv", "val_shifters")
    )
    with open(os.path.join(run, curve)) as f:
        val = float(list(csv.DictReader(f))[-1][column])
    return {
        "run": run,
        "method": m["method"],
        "lr": m["lr"],
        "k": int(m["k"]),
        "seed": int(m["seed"]),
        "val": val,
        "cfg": cfg,
    }


def make_policy(info):
    """(environment, function from observation to environment result and picked boxes)."""
    cfg, path = info["cfg"], os.path.join(info["run"], "model.pt")
    genv = GroupEnvConfig(**cfg["group_env"])
    if info["method"] == "isq":
        env = CargoStageEnv(cfg["environment"], genv)
        net = GroupNet(genv.group_size, sizes=env.size_features, cargo=env.cargo_features, **cfg["network"])
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"])
        net.eval()

        def decide(obs):
            q, _ = net(to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, CPU))
            return int(q[0].argmax())

        def step(c):
            res = env.step(c)
            return res.obs, res.reward, res.discount, res.done, [c]
    else:
        env = SRLGroupEnv(cfg["environment"], genv)
        module, act = (
            (diffusion_agent, diffusion.greedy_action)
            if info["method"] == "rld2"
            else (srl_agent, greedy_action)
        )
        actor = module.load_actor(path)[0]

        def decide(obs):
            return act(actor, obs, CPU)

        def step(sel):
            boxes = [int(c) for c in sel[: len(env.group_positions)]]
            obs, reward, discount, done, _ = env.step_group(sel)
            return obs, reward, discount, done, boxes

    return env, decide, step


def evaluate(job):
    info, seeds = job
    torch.set_num_threads(1)
    env, decide, step = make_policy(info)
    rows = []
    for s in seeds:
        obs, plan, done, factor, cost, seconds = env.reset(int(s)), [], False, 1.0, 0.0, 0.0
        while not done:
            t0 = time.perf_counter()
            with torch.no_grad():
                action = decide(obs)
            seconds += time.perf_counter() - t0
            obs, reward, discount, done, boxes = step(action)
            plan += boxes
            cost -= factor * reward
            factor *= discount
        check_plan(env.base, plan)
        rows.append(
            {
                **{k: info[k] for k in ("method", "lr", "k", "seed")},
                "case": int(s),
                "reshuffles": int(env.base.total_shifters),
                "discounted": cost,
                "inversions": priority_inversions(env.inst, plan, env.base.rules.priority),
                "policy_s": seconds,
            }
        )
    return rows


def greedy_rows(env_cfg, seeds):
    """Fewest reshuffles now, among the boxes that still allow a complete loading."""
    env = CargoStageEnv(env_cfg, GroupEnvConfig(group_size=1))
    out = {}
    for s in seeds:
        obs, done = env.reset(int(s)), False
        while not done:
            above = np.where(obs["mask"], env.virtual.n_above_all(), np.inf)
            res = env.step(int(above.argmin()))
            obs, done = res.obs, res.done
        out[s] = int(env.base.total_shifters)
    return out


def interval(table, rng, n=5000):
    """Mean and 95% interval of [seeds, cases], resampling training seeds and test cases."""
    S, C = table.shape
    boot = [table[rng.integers(S, size=S)][:, rng.integers(C, size=C)].mean() for _ in range(n)]
    return float(table.mean()), *(float(q) for q in np.quantile(boot, [0.025, 0.975]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--start", type=int, default=2000000)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("results/baselines_rules"))
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.count))
    env_cfg = load_config("scenario_s2_rules.yaml")["environment"]
    groups = defaultdict(list)
    for run in args.runs:
        info = read_run(run)
        if info["cfg"]["environment"] != json.loads(json.dumps(env_cfg)):
            raise ValueError(f"{run} was trained on another scenario")
        groups[info["method"], info["k"], info["lr"]].append(info)
    validation = {key: float(np.mean([i["val"] for i in v])) for key, v in groups.items()}
    chosen = {}
    for key in sorted(validation):
        best = chosen.get(key[:2])
        if best is None or validation[key] < validation[best]:
            chosen[key[:2]] = key
    print("Final validation reshuffles, mean over seeds (* = used for the test)")
    for key in sorted(validation):
        mark = "*" if key in chosen.values() else " "
        print(
            f" {mark} {key[0]:5s} K={key[1]} lr={key[2]:7s} {validation[key]:6.2f} ({len(groups[key])} seeds)"
        )

    jobs = [(info, seeds) for key in chosen.values() for info in groups[key]]
    with ProcessPoolExecutor(args.jobs) as pool:
        df = pd.DataFrame([r for rows in pool.map(evaluate, jobs) for r in rows])
    milp = {s: milp_case(env_cfg, s) for s in seeds}
    opt = np.array([milp[s][0] for s in seeds])
    greedy = np.array([v for v in greedy_rows(env_cfg, seeds).values()])
    args.out.mkdir(parents=True, exist_ok=True)
    df["optimum"] = df["case"].map({s: milp[s][0] for s in seeds})
    df.to_csv(args.out / "cases.csv", index=False)

    rng = np.random.default_rng(42)
    tables, summary = (
        {},
        {
            "cases": len(seeds),
            "milp": {
                "mean": float(opt.mean()),
                "proven_optimal": float(np.mean([v[1] for v in milp.values()])),
            },
            "greedy": {"mean": float(greedy.mean()), "gap": float((greedy - opt).mean())},
            "validation": {" ".join(map(str, k)): v for k, v in validation.items()},
            "methods": {},
            "paired": {},
        },
    )
    print(
        f"\n{'method':10s} {'reshuffles':>10s} {'gap [95% CI]':>22s} {'optimal':>8s} {'discounted':>10s} {'ms/ship':>8s}"
    )
    print(
        f"{'MILP':10s} {opt.mean():10.2f}\n{'greedy':10s} {greedy.mean():10.2f} {(greedy - opt).mean():7.2f}"
    )
    for method, k in sorted(chosen, key=lambda c: (c[1], c[0])):
        part = df[(df.method == method) & (df.k == k)]
        table = part.pivot(index="seed", columns="case", values="reshuffles")[seeds].to_numpy()
        tables[method, k] = table
        gap, lo, hi = interval(table - opt, rng)
        row = {
            "lr": chosen[method, k][2],
            "mean": float(table.mean()),
            "per_seed": table.mean(1).tolist(),
            "gap": gap,
            "gap_ci95": [lo, hi],
            "optimal_fraction": float((table == opt).mean()),
            "discounted": float(part.discounted.mean()),
            "inversions": float(part.inversions.mean()),
            "policy_ms": float(part.policy_s.mean() * 1000),
        }
        summary["methods"][f"{method} K={k}"] = row
        print(
            f"{method + f' K={k}':10s} {row['mean']:10.2f} {gap:7.2f} [{lo:5.2f}, {hi:5.2f}] "
            f"{row['optimal_fraction']:8.0%} {row['discounted']:10.3f} {row['policy_ms']:8.1f}  "
            f"seeds {np.round(row['per_seed'], 2)}"
        )
    print("\nPaired differences in reshuffles, negative = first method better")
    pairs = [((a, k), (b, k)) for k in (1, 4) for a, b in (("rld2", "srl"), ("rld2", "isq"), ("srl", "isq"))]
    pairs += [((m, 4), (m, 1)) for m in ("rld2", "srl", "isq")]
    for a, b in pairs:
        if a in tables and b in tables:
            mean, lo, hi = interval(tables[a] - tables[b], rng)
            label = f"{a[0]} K={a[1]} - {b[0]} K={b[1]}"
            summary["paired"][label] = {"mean": mean, "ci95": [lo, hi]}
            print(f"{label:22s} {mean:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
