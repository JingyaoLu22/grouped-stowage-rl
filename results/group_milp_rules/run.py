"""Reproduce the S2 Rules group MILP test with the same cases as baselines_rules.

From the repository root run .venv/bin/python results/group_milp_rules/run.py
The project rolling-window implementation fixes each group in turn. The solver
checks feasibility against all remaining slots and all S2 Rules constraints.
"""

import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stow"))
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from experiments.group_milp import rolling, WINDOWS
from envs.stowage_size import make_stowage_env
from group_assign.cargo_milp import CargoModel
from group_assign.config import load_config, seed_list
from group_assign.heuristics import execute_plan
from group_assign.cargo import check_plan


OUT = Path(__file__).resolve().parent


class CheckedModel(CargoModel):
    # Validate the optimality certificate at every step, preserving the solver's choices.
    def solve(self, charge_before=None, time_limit=60.0):
        plan, cost, bound = super().solve(charge_before=charge_before, time_limit=time_limit)
        if cost != bound:
            raise RuntimeError(f"Unproven window optimum {charge_before}: {cost} vs {bound}")
        self.last_cost = cost
        return plan, cost, bound


def run_case(item):
    seed, optimum = item
    cfg = load_config("scenario_s2_rules.yaml")["environment"]
    env = make_stowage_env(cfg)
    row = {"case": seed}
    for w in WINDOWS:
        env.reset(seed=seed)
        inst = env.inst
        assert inst.horizon == 45 and env.rules is not None
        model = CheckedModel(
            inst,
            mass_t=env.mass_t,
            needs_power=env.needs_power,
            powered=env.powered,
            limit_t=env.limit_t,
            rules=env.rules,
        )
        plan = rolling(model, inst.horizon, w)
        value = execute_plan(env, inst, plan)["total_shifters"]
        check_plan(env, plan)
        if value != model.last_cost or value < optimum or (w == 45 and value != optimum):
            raise RuntimeError(f"Validation failed on {seed}, W={w}, {value}, {model.last_cost}, {optimum}")
        row[f"w{w}"] = int(value)
    return row


def main():
    start = time.monotonic()
    cfg = load_config("scenario_s2_rules.yaml")
    seeds = list(map(int, seed_list(cfg["instances"]["test"])))
    assert seeds == list(range(2000000, 2000200))
    opt = {}
    with (OUT.parent / "baselines_rules/cases.csv").open() as f:
        for r in csv.DictReader(f):
            s, v = int(r["case"]), int(r["optimum"])
            if opt.setdefault(s, v) != v:
                raise ValueError(f"Inconsistent optimal values for {s}")
    assert sorted(opt) == seeds
    rows = []
    with Pool(5) as pool, (OUT / "progress.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=["case"] + [f"w{x}" for x in WINDOWS])
        w.writeheader()
        for row in pool.imap_unordered(run_case, sorted(opt.items()), chunksize=1):
            rows.append(row)
            w.writerow(row)
            if len(rows) % 20 == 0 or len(rows) == 1:
                f.flush()
                print(
                    f"{len(rows)}/200 completed and replayed in {time.monotonic() - start:.1f}s", flush=True
                )
    rows.sort(key=lambda r: r["case"])
    assert [r["case"] for r in rows] == seeds
    with (OUT / "cases.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    full = np.array([r["w45"] for r in rows])
    ix = np.random.default_rng(42).integers(len(full), size=(5000, len(full)))
    result = {
        "scenario": cfg["name"],
        "sequencer": "layer",
        "test_cases": len(rows),
        "all_window_optima_proven": True,
        "plans_replayed": len(rows) * len(WINDOWS),
        "full_matches_saved_optimum": True,
        "windows": {},
    }
    for w in WINDOWS:
        values = np.array([r[f"w{w}"] for r in rows])
        delta = values - full
        result["windows"][str(w)] = dict(
            mean=float(values.mean()),
            gap=float(delta.mean()),
            optimal_count=int((delta == 0).sum()),
            optimal_fraction=float((delta == 0).mean()),
            gap_ci95=np.quantile(delta[ix].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    print(json.dumps(result, indent=2))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "progress.csv").unlink()


if __name__ == "__main__":
    main()
