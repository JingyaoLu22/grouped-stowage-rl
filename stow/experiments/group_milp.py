"""Group (rolling-window) MILP against the full-horizon MILP on S2, with and without cargo rules.

    uv run --locked python stow/experiments/group_milp.py

A window of W consecutive positions is assigned jointly and committed, then the next window
follows. Each window minimises the reshuffles paid up to its own last position. Later positions
stay in the model as constraints, so each committed group leaves a complete loading possible.
W = 45 is the ordinary full-horizon MILP. "plain" keeps only the class and length rules.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from envs.stowage_size import make_stowage_env
from group_assign.cargo_milp import CargoModel
from group_assign.config import load_config, seed_list
from group_assign.heuristics import execute_plan
from group_assign.instance import plan_shifters

WINDOWS = (1, 2, 4, 8, 15, 45)


def rolling(model, horizon, window):
    plan = []
    for start in range(0, horizon, window):
        end = min(start + window, horizon)
        choice, _, _ = model.solve(charge_before=end)
        for t in range(start, end):
            model.fix(t, choice[t])
            plan.append(choice[t])
    return plan


def case(seed):
    env = make_stowage_env(load_config("scenario_s2_cargo.yaml")["environment"])
    env.reset(seed=seed)
    inst = env.inst
    row = {"seed": seed}
    cargo = dict(mass_t=env.mass_t, needs_power=env.needs_power, powered=env.powered, limit_t=env.limit_t)
    for tag, rules in [("cargo", cargo), ("plain", {})]:
        for w in WINDOWS:
            start = time.perf_counter()
            plan = rolling(CargoModel(inst, **rules), inst.horizon, w)
            row[f"{tag}_w{w}_s"] = time.perf_counter() - start
            value = plan_shifters(inst, plan)
            if sorted(plan) != list(range(inst.horizon)):
                raise RuntimeError("Incomplete plan")
            if tag == "cargo":
                # The simulator's own mask rejects any class, length, mass or power violation.
                env.reset(seed=seed)
                if execute_plan(env, inst, plan)["total_shifters"] != value:
                    raise RuntimeError("Simulator cost disagrees with the plan")
            row[f"{tag}_w{w}"] = value
        if any(row[f"{tag}_w{w}"] < row[f"{tag}_w45"] for w in WINDOWS):
            raise RuntimeError("A window plan beat the full optimum")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/verify_cargo"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    cases = seed_list(load_config("scenario_s2_cargo.yaml")["instances"]["test"])
    with Pool(args.workers) as pool:
        df = pd.DataFrame(pool.map(case, cases, chunksize=4))
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "group_milp_cases.csv", index=False)
    rng = np.random.default_rng(42)
    samples = rng.integers(len(df), size=(5000, len(df)))
    report = {}
    for tag in ("cargo", "plain"):
        full = df[f"{tag}_w45"].to_numpy()
        for w in WINDOWS:
            x = df[f"{tag}_w{w}"].to_numpy()
            gap = x - full
            report[f"{tag}_w{w}"] = {
                "mean_shifters": float(x.mean()),
                "gap_to_full": float(gap.mean()),
                "gap_ci95": np.quantile(gap[samples].mean(axis=1), [0.025, 0.975]).tolist(),
                "optimal_fraction": float((gap == 0).mean()),
                "median_solve_s": float(df[f"{tag}_w{w}_s"].median()),
            }
    text = json.dumps(report, indent=2)
    (args.out / "group_milp.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
