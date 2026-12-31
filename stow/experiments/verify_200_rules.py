"""Cross-check the full-horizon optimum in an independent, unsplit 200-slot MILP.

Run .venv/bin/python stow/experiments/verify_200_rules.py from the repository root.
The original matrix is solved without presolve and each plan is replayed.
"""

import argparse
from pathlib import Path
from compare_200_rules import ORDERS, SEEDS, config, read_csv, write_results
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan
from group_assign.cargo_milp import CargoModel
from group_assign.heuristics import execute_plan


def check(key):
    order, s = key
    env = make_stowage_env(config(order))
    env.reset(seed=s)
    m = CargoModel(env.inst, env.mass_t, env.needs_power, env.powered, env.limit_t, rules=env.rules)
    res = milp(
        (np.arange(m.dim) >= m.first_y).astype(float),
        integrality=(np.arange(m.dim) < m.first_y).astype(int),
        bounds=Bounds(m.lb, m.ub),
        constraints=LinearConstraint(m.matrix, m.lower, m.upper),
        options={"presolve": False, "mip_rel_gap": 0.0, "time_limit": 120.0},
    )
    if not res.success:
        raise RuntimeError(f"{order} {s}: {res.message}")
    plan = [next(int(c) for c in m.candidates[t] if res.x[m.x[int(c), t]] > 0.5) for t in m.slots]
    cost = execute_plan(env, env.inst, plan)["total_shifters"]
    check_plan(env, plan)
    if abs(cost - res.fun) > 1e-5 or abs(cost - res.mip_dual_bound) > 1e-5:
        raise RuntimeError(f"{order} {s}: replay {cost}, MILP {res.fun}, dual {res.mip_dual_bound}")
    return {"order": order, "case": s, "reshuffles": cost, "proven_lower_bound": round(res.mip_dual_bound)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/rules_200"))
    parser.add_argument("--other-orders", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    suffix = "_other.csv" if args.other_orders else ".csv"
    path = args.out / ("verified" + suffix)
    done = {(r["order"], int(r["case"])) for r in read_csv(path)}
    orders = ORDERS[1:] if args.other_orders else ORDERS[:1]
    tasks = [(o, s) for s in SEEDS for o in orders if (o, s) not in done]
    write_results(path, ["order", "case", "reshuffles", "proven_lower_bound"], tasks, check, args.workers)
    scores = {(r["order"], int(r["case"])): int(r["reshuffles"]) for r in read_csv(path)}
    refs = read_csv(args.out / ("references" + suffix))
    for row in refs:
        if scores[row["order"], int(row["case"])] != int(row["w200"]):
            raise RuntimeError(f"Optimum mismatch for {row}")
    print(f"Verified {len(scores)} full solves. {len(refs)} existing reference rows agree.")


if __name__ == "__main__":
    main()
