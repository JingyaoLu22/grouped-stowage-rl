"""MILP optimum against trained SRL policies on S2 with the extra cargo rules.

    uv run --locked python stow/experiments/compare_rules.py --runs runs/srl_rules/g0.203_k1_s0 \
        runs/srl_rules/g0.203_k4_s0 --out results/srl_rules

Every plan is replayed in the simulator and checked against all rules. Discharge-priority
inversions are counted separately; neither the MILP nor the policies minimise them.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan
from group_assign.cargo_milp import CargoModel
from group_assign.cargo_rules import priority_inversions
from group_assign.config import load_config, seed_list
from group_assign.group_env import GroupEnvConfig
from group_assign.heuristics import execute_plan
from srl_assign.agent import load_actor
from srl_assign.evaluation import greedy_action
from srl_assign.group_state import SRLGroupEnv


def milp_case(env_cfg, seed):
    env = make_stowage_env(env_cfg)
    env.reset(seed=seed)
    m = CargoModel(
        env.inst,
        mass_t=env.mass_t,
        needs_power=env.needs_power,
        powered=env.powered,
        limit_t=env.limit_t,
        rules=env.rules,
    )
    sol, value, bound = m.solve(time_limit=300)
    plan = [sol[t] for t in range(env.inst.horizon)]
    if execute_plan(env, env.inst, plan)["total_shifters"] != value:
        raise RuntimeError("MILP plan cost disagrees with the simulator")
    check_plan(env, plan)
    return value, value == bound, priority_inversions(env.inst, plan, env.rules.priority)


def policy_case(env, actor, seed):
    obs, plan, done = env.reset(int(seed)), [], False
    while not done:
        sel = greedy_action(actor, obs, torch.device("cpu"))
        plan += [int(c) for c in sel[: len(env.group_positions)]]
        obs, _, _, done, _ = env.step_group(sel)
    check_plan(env.base, plan)
    return env.base.total_shifters, priority_inversions(env.inst, plan, env.base.rules.priority)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--config", default="scenario_s2_rules.yaml", help="scenario the runs must match")
    ap.add_argument("--checkpoint", default="model.pt")
    ap.add_argument("--out", type=Path, default=Path("results/srl_rules"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    with open(os.path.join(args.runs[0], "run_config.json")) as f:
        first = json.load(f)["config"]
    seeds = seed_list(first["instances"]["eval"])
    env_cfg = first["environment"]  # every run must share it; JSON keeps shapes as lists
    if env_cfg != json.loads(json.dumps(load_config(args.config)["environment"])):
        raise ValueError(f"The runs were not trained on {args.config}")

    rows = {s: {"seed": s} for s in seeds}
    for s in seeds:
        value, proven, inv = milp_case(env_cfg, s)
        rows[s].update(milp=value, milp_proven=proven, milp_inversions=inv)
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        actor, _, _ = load_actor(os.path.join(run, args.checkpoint))
        with open(os.path.join(run, "run_config.json")) as f:
            cfg = json.load(f)["config"]
        if cfg["environment"] != env_cfg:
            raise ValueError(f"{run} was trained on another scenario")
        env = SRLGroupEnv(cfg["environment"], GroupEnvConfig(**cfg["group_env"]))
        for s in seeds:
            value, inv = policy_case(env, actor, s)
            rows[s].update({name: value, f"{name}_inversions": inv})

    df = pd.DataFrame(rows.values())
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "cases.csv", index=False)
    rng = np.random.default_rng(42)
    resample = rng.integers(len(df), size=(5000, len(df)))
    opt = df["milp"].to_numpy()
    summary = {
        "cases": len(df),
        "milp": {"mean": float(opt.mean()), "proven_optimal": float(df["milp_proven"].mean())},
        "milp_inversions": float(df["milp_inversions"].mean()),
    }
    names = [os.path.basename(os.path.normpath(r)) for r in args.runs]
    print(f"{'method':22s} {'reshuffles':>10s} {'gap':>6s} {'optimal':>8s} {'inversions':>10s}")
    print(f"{'MILP':22s} {opt.mean():10.2f} {0:6.2f} {'100%':>8s} {df['milp_inversions'].mean():10.2f}")
    for name in names:
        x = df[name].to_numpy()
        gap = x - opt
        summary[name] = {
            "mean": float(x.mean()),
            "gap": float(gap.mean()),
            "gap_ci95": np.quantile(gap[resample].mean(axis=1), [0.025, 0.975]).tolist(),
            "optimal_fraction": float((gap == 0).mean()),
            "inversions": float(df[f"{name}_inversions"].mean()),
        }
        print(
            f"{name:22s} {x.mean():10.2f} {gap.mean():6.2f} {(gap == 0).mean():8.0%} "
            f"{df[f'{name}_inversions'].mean():10.2f}"
        )
    if len(names) == 2:
        d = df[names[1]].to_numpy() - df[names[0]].to_numpy()
        lo, hi = np.quantile(d[resample].mean(axis=1), [0.025, 0.975])
        summary[f"{names[1]}_minus_{names[0]}"] = {
            "mean": float(d.mean()),
            "ci95": [float(lo), float(hi)],
            "better_tie_worse": [int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
        }
        print(
            f"\n{names[1]} - {names[0]}: {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), "
            f"better/tie/worse {(d < 0).sum()}/{(d == 0).sum()}/{(d > 0).sum()}"
        )
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
