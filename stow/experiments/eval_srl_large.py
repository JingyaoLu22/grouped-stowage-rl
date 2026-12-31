"""Frozen 45-box SRL policies (classes only) on larger vessels: scenario_s5i (200 containers) or
scenario_s1000 (1,000 containers), classes only.

    uv run --locked python stow/experiments/eval_srl_large.py --scenario scenario_s5i.yaml \
        --runs runs/srl_gamma/g0.203_k4_s0 runs/srl_gamma/g0.203_k16_s0 --out results/srl_gamma_s5i

Each policy keeps the group size, discount and features it was trained with; only the vessel, yard
and class count change. Every plan is replayed in the simulator and its pair count must match.
`forced` is the lower bound of `instance.forced_shifters`: reshuffles no plan can avoid. With
`--milp` the full-horizon MILP optimum is added (practical for 200 containers).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json
import os
from multiprocessing import Pool
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from envs.stowage_size import make_stowage_env
from group_assign.config import load_config, seed_list
from group_assign.group_env import GroupEnvConfig, make_sequencer
from group_assign.heuristics import run_env_policy, yunqi_greedy_action
from group_assign.instance import StowageInstance, forced_shifters, plan_shifters
from group_assign.milp import solve_full
from srl_assign.agent import load_actor
from srl_assign.evaluation import greedy_action
from srl_assign.group_state import SRLGroupEnv

def case(job):
    seed, runs, scenario, milp_limit = job
    torch.set_num_threads(1)
    ENV = load_config(scenario)["environment"]
    row = {"seed": seed}
    env = make_stowage_env(dict(ENV, seed=seed))
    env.reset()
    row["greedy"] = run_env_policy(env, yunqi_greedy_action)["total_shifters"]
    if milp_limit:
        env = make_stowage_env(dict(ENV, seed=seed))
        env.reset()
        inst = StowageInstance.from_env(env, make_sequencer("env_default").plan(env))
        start = perf_counter()
        res = solve_full(inst, time_limit=milp_limit)
        row.update(milp=res.objective, milp_bound=res.dual_bound, milp_status=res.status,
                   milp_s=perf_counter() - start)
    for run in runs:
        name = os.path.basename(os.path.normpath(run))
        actor, _, _ = load_actor(os.path.join(run, "model.pt"))
        with open(os.path.join(run, "run_config.json")) as f:
            gcfg = json.load(f)["config"]["group_env"]
        srl_env = SRLGroupEnv(ENV, GroupEnvConfig(**gcfg))
        start = perf_counter()
        obs, plan, done = srl_env.reset(seed), [], False
        while not done:
            sel = greedy_action(actor, obs, torch.device("cpu"))
            plan += [int(c) for c in sel[: len(srl_env.group_positions)]]
            obs, _, _, done, _ = srl_env.step_group(sel)
        inst = srl_env.inst
        if len(plan) != inst.horizon or plan_shifters(inst, plan) != srl_env.base.total_shifters:
            raise RuntimeError(f"{name} on case {seed}: incomplete plan or cost mismatch")
        row[name] = int(srl_env.base.total_shifters)
        row[f"{name}_s"] = perf_counter() - start
        row["forced"] = forced_shifters(inst)
    print(row, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--scenario", default="scenario_s1000.yaml")
    ap.add_argument("--milp", type=float, default=0.0, help="MILP time limit per case in seconds (0: no MILP)")
    ap.add_argument("--cases", type=int, default=10)
    ap.add_argument("--start", type=int, default=4000000, help="first case seed (as in the earlier S1000 studies)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    seeds = seed_list({"mode": "range", "start": args.start, "count": args.cases})
    with Pool(args.workers) as pool:
        rows = pool.map(case, [(s, args.runs, args.scenario, args.milp) for s in seeds], chunksize=1)
    df = pd.DataFrame(rows).sort_values("seed")
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "cases.csv", index=False)
    names = [os.path.basename(os.path.normpath(r)) for r in args.runs]
    rng = np.random.default_rng(42)
    resample = rng.integers(len(df), size=(5000, len(df)))
    summary = {"cases": len(df), "forced_lower_bound": float(df.forced.mean()), "greedy": float(df.greedy.mean())}
    print(f"\n{'method':20s} {'reshuffles':>10s} {'above bound':>12s} {'s/vessel':>9s}")
    print(f"{'lower bound':20s} {df.forced.mean():10.2f}")
    if "milp" in df:
        summary["milp"] = {"mean": float(df.milp.mean()), "optimal": float((df.milp_status == "optimal").mean())}
        print(f"{'MILP':20s} {df.milp.mean():10.2f} {(df.milp - df.forced).mean():12.2f} {df.milp_s.mean():9.1f}"
              f"   ({(df.milp_status == 'optimal').mean():.0%} proven optimal)")
    print(f"{'greedy':20s} {df.greedy.mean():10.2f} {(df.greedy - df.forced).mean():12.2f}")
    for name in names:
        summary[name] = {"mean": float(df[name].mean()), "seconds": float(df[f"{name}_s"].mean())}
        print(f"{name:20s} {df[name].mean():10.2f} {(df[name] - df.forced).mean():12.2f} {df[f'{name}_s'].mean():9.1f}")
    for a, b in zip(names, names[1:]):
        d = (df[b] - df[a]).to_numpy(dtype=float)
        lo, hi = np.quantile(d[resample].mean(axis=1), [0.025, 0.975])
        summary[f"{b}_minus_{a}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)],
                                     "better_tie_worse": [int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())]}
        print(f"\n{b} - {a}: {d.mean():+.2f} (95% CI {lo:+.2f} to {hi:+.2f}), "
              f"better/tie/worse {(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}")
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
