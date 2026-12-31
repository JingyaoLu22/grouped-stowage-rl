"""Summarize the 10,000-container rollouts of s10000_run.py, per case and paired against K = 1.

uv run --locked python stow/experiments/s10000_report.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import numpy as np
import pandas as pd
from envs.stowage_size import make_stowage_env
from group_assign.instance import forced_shifters
from s10000_run import OUT, config


def main():
    df = pd.read_csv(OUT / "rollouts.csv").drop_duplicates(["case", "method", "training_seed"])
    assert (df.boxes == 10000).all()
    full = df.groupby("case").size()
    cases = sorted(full[full == 10].index)  # complete cases only
    df = df[df.case.isin(cases)]
    bounds_file = OUT / "bounds.json"
    bounds = json.loads(bounds_file.read_text()) if bounds_file.exists() else {}
    env = make_stowage_env(config())
    for case in cases:
        if str(case) not in bounds:
            env.reset(seed=case)
            bounds[str(case)] = forced_shifters(env.inst)
            bounds_file.write_text(json.dumps(bounds))
    table = df.pivot_table(index="case", columns="method", values="shifters", aggfunc="mean")
    table["bound"] = [bounds[str(c)] for c in cases]
    assert (df.shifters >= df.case.map(lambda c: bounds[str(c)])).all()
    table["K2_minus_K1"], table["K4_minus_K1"] = table.K2 - table.K1, table.K4 - table.K1
    table.to_csv(OUT / "cases.csv", float_format="%.4f")
    print(table.round(2).to_string())
    seeds = df[df.method != "greedy"].pivot_table(
        index=["case", "training_seed"], columns="method", values="shifters"
    )
    print(seeds.to_string())
    rng = np.random.default_rng(42)
    idx = rng.integers(len(cases), size=(5000, len(cases)))
    report = {"cases": cases, "decisions": {"K1": 10000, "K2": 5000, "K4": 2500}}
    for m in ["greedy", "K1", "K2", "K4"]:
        report[m] = {"mean": float(table[m].mean()), "above_bound": float((table[m] - table.bound).mean())}
    report["bound"] = float(table.bound.mean())
    for k in ("K2", "K4"):
        d = seeds[k] - seeds.K1  # paired by case and training seed
        per_case = table[f"{k}_minus_K1"].to_numpy()
        report[f"{k}_minus_K1"] = {
            "mean": float(per_case.mean()),
            "ci95_cases": np.quantile(per_case[idx].mean(1), [0.025, 0.975]).tolist(),
            "per_case": per_case.tolist(),
            "per_training_seed": d.groupby("training_seed").mean().tolist(),
            "pairs_better_equal_worse": [int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())],
        }
    report["median_rollout_s"] = df.groupby("method").elapsed_s.median().to_dict()
    text = json.dumps(report, indent=2)
    (OUT / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
