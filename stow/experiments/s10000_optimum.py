"""Exact minimum reshuffles on the 10,000-container cargo cases, by bay decomposition.

    uv run --locked python stow/experiments/s10000_optimum.py CASE

The fixed sequence loads bay after bay and every class lies in one bay, so the set of boxes
gone after each bay is fixed. A pair of boxes from different bays costs one reshuffle exactly
when the lower box belongs to the earlier bay. Only pairs inside one bay depend on decisions,
and class, length, stack mass and power couple positions only inside a bay. Each bay is one MILP.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json
from time import perf_counter

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan
from group_assign.cargo_milp import CargoModel
from group_assign.heuristics import execute_plan
from s10000_run import OUT, config


def main(case):
    start = perf_counter()
    env = make_stowage_env(config())
    env.reset(seed=case)
    inst = env.inst
    bay = inst.slot_coords[:, 0]
    group_bay = np.full(inst.n_groups, -1)
    for t, g in enumerate(inst.slot_group):
        if group_bay[g] not in (-1, bay[t]):
            raise ValueError("A class spans two bays")
        group_bay[g] = bay[t]
    if np.any(np.diff(bay) < 0):
        raise ValueError("The sequence does not load bay after bay")
    box_bay = group_bay[inst.group]
    cross = sum(
        int(box_bay[lower] < box_bay[upper])
        for members in inst.stack_members0
        for a, lower in enumerate(members)
        for upper in members[a + 1 :]
    )
    plan, inside, proven, free_pairs = np.full(inst.horizon, -1), 0, 0, 0
    for b in np.unique(bay):
        model = CargoModel(
            inst, env.mass_t, env.needs_power, env.powered, env.limit_t, np.flatnonzero(bay == b)
        )
        part, cost, bound = model.solve(time_limit=600)
        for t, c in part.items():
            plan[t] = c
        inside, proven, free_pairs = inside + cost, proven + bound, free_pairs + len(model.pairs)
        print(
            f"bay {b}: cost {cost} bound {bound} pairs {len(model.pairs)} ({perf_counter() - start:.0f}s)",
            flush=True,
        )
    total = execute_plan(env, inst, plan.tolist())["total_shifters"]  # replay in the simulator
    check_plan(env, plan.tolist())
    if total != cross + inside:
        raise RuntimeError("The decomposition disagrees with the simulator")
    row = dict(
        case=case,
        best_plan=int(total),
        proven_lower_bound=int(cross + proven),
        cross_bay_forced=int(cross),
        inside_bay=int(inside),
        inside_bay_pairs=int(free_pairs),
        all_pairs=int(sum(len(s) * (len(s) - 1) // 2 for s in inst.stack_members0)),
        seconds=perf_counter() - start,
    )
    with (OUT / "optimum.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(row)


if __name__ == "__main__":
    main(int(sys.argv[1]))
