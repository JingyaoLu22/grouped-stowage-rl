"""Compare synthetic weight, power and slot restrictions on the S2 instances."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.cargo import synthetic_data
from group_assign.config import load_config, seed_list
from group_assign.heuristics import execute_plan, yunqi_greedy_action
from group_assign.instance import SizeState, StowageInstance, YardModel, plan_shifters
from group_assign.milp import solve_full
from group_assign.sequencer import EnvDefaultSequencer
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def greedy(config, seed):
    env = make_stowage_env(dict(config, seed=seed))
    env.reset()
    counts = []
    while env.current_vessel_slot is not None:
        counts.append(len(env._get_valid_yard_actions()))
        _, _, done, _, info = env.step(yunqi_greedy_action(env))
        if done:
            break
    assert len(counts) == 45 and min(counts) >= 1 and env.current_vessel_slot is None
    return sum(counts), counts.count(1), int(info["total_shifters"])


def local_greedy(inst, data, cap=None, powered=None, fixed=False, prefer_live=False):
    """Keep the original size lookahead. Check new rules only for the current placement.

    The tie order follows yunqi_greedy_action. Optionally select a live reefer first
    on a powered slot when possible. Return the number loaded before stopping.
    """
    mass, needs, plug_rank, locks = data
    yard, sizes = YardModel(inst), SizeState(inst)
    remaining = np.full(inst.slot_stack.max() + 1, cap if cap is not None else np.inf)
    for t, g in enumerate(inst.slot_group):
        v = inst.slot_stack[t]
        ok = yard.present & (inst.group == g) & np.isin(inst.size, sizes.allowed(t))
        ok &= mass <= remaining[v]
        if powered is not None and plug_rank[t] >= powered:
            ok &= ~needs
        if fixed:
            for position, c in locks.items():
                if t == position:
                    ok &= np.arange(inst.horizon) == c
                else:
                    ok[c] = False
        if not ok.any():
            return t
        if prefer_live and powered is not None and plug_rank[t] < powered and (ok & needs).any():
            ok &= needs

        def rank(c):
            s = inst.stack[c]
            return yard.n_above(c), yard.level[c], inst.stack_bay[s], inst.stack_row[s]

        chosen = min(np.flatnonzero(ok), key=rank)
        remaining[v] -= mass[chosen]
        yard.retrieve(chosen)
        sizes.place(t, inst.size[chosen])
    return inst.horizon


def optimum(inst, data, cap=None, powered=None, fixed=False):
    """Independent full-horizon MILP using the repo's ordered-pair shifter identity."""
    mass, needs, plug_rank, locks = data
    n = inst.horizon
    stack = inst.slot_stack
    nv = int(stack.max()) + 1
    # Delete forbidden assignment edges before solving.
    candidates = []
    for t, g in enumerate(inst.slot_group):
        ids = np.flatnonzero(inst.group == g)
        if powered is not None and plug_rank[t] >= powered:
            ids = ids[~needs[ids]]
        if fixed and t in locks:
            ids = ids[ids == locks[t]]
        candidates.append(ids)
    x = {(c, t): k for k, (c, t) in enumerate((c, t) for t, ids in enumerate(candidates) for c in ids)}
    times = [[] for _ in range(n)]
    for c, t in x:
        times[c].append(t)
    pairs = [(i, j) for st in inst.stack_members0 for a, j in enumerate(st) for i in st[a + 1 :]]
    first_y = len(x) + nv
    dim = first_y + len(pairs)
    rows, cols, coeffs, lower, upper = [], [], [], [], []

    def add(terms, lo, hi):
        for k, coef in terms:
            rows.append(len(lower))
            cols.append(k)
            coeffs.append(coef)
        lower.append(lo)
        upper.append(hi)

    for t, ids in enumerate(candidates):
        add([(x[c, t], 1) for c in ids], 1, 1)
        # One binary per vessel stack decides its common size.
        add([(x[c, t], 1) for c in ids if inst.size[c]] + [(len(x) + stack[t], -1)], 0, 0)
    for c, ts in enumerate(times):
        add([(x[c, t], 1) for t in ts], 1, 1)
    if cap is not None:
        for v in range(nv):
            add([(x[c, t], mass[c]) for t in np.flatnonzero(stack == v) for c in candidates[t]], 0, cap)
    # A shifter is paid when the lower box j is retrieved before the upper box i.
    for index, (i, j) in enumerate(pairs):
        for t in times[j]:
            terms = [(first_y + index, 1)]
            terms.extend((x[i, u], 1) for u in times[i] if u < t)
            terms.extend((x[j, u], -1) for u in times[j] if u <= t)
            add(terms, 0, np.inf)
    matrix = coo_matrix((coeffs, (rows, cols)), shape=(len(lower), dim)).tocsr()
    res = milp(
        (np.arange(dim) >= first_y).astype(float),
        integrality=(np.arange(dim) < first_y).astype(int),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
        options={"mip_rel_gap": 0.0, "time_limit": 60.0},
    )
    if not res.success or res.mip_gap > 1e-8:
        raise RuntimeError(res.message)
    plan = np.array([next(int(c) for c in ids if res.x[x[c, t]] > 0.5) for t, ids in enumerate(candidates)])
    assert sorted(plan) == list(range(n))
    if cap is not None:
        assert np.bincount(stack, weights=mass[plan]).max() <= cap
    if powered is not None:
        assert np.all(plug_rank[needs[plan]] < powered)
    if fixed:
        assert all(plan[t] == c for t, c in locks.items())
    assert abs(plan_shifters(inst, plan) - res.fun) < 1e-6
    return plan, round(res.fun)


CASES = {
    "base": {},
    "weight_63": {"cap": 63},
    "weight_54": {"cap": 54},
    "power_15": {"powered": 15},
    "power_8": {"powered": 8},
    "lock_2": {"fixed": True},
    "weight_54_power_8": {"cap": 54, "powered": 8},
}


def evaluate(config, plain, seed):
    result = {"seed": seed}
    for tag, cfg in [("group", plain), ("size", config)]:
        counts, forced, cost = greedy(cfg, seed)
        result.update({f"{tag}_candidates_sum": counts, f"{tag}_forced": forced, f"{tag}_greedy": cost})
    env = make_stowage_env(dict(config, seed=seed))
    env.reset()
    inst = StowageInstance.from_env(env, EnvDefaultSequencer().plan(env))
    data = synthetic_data(inst, seed)
    check = solve_full(inst, time_limit=60)
    assert check.status == "optimal"
    for name, options in CASES.items():
        plan, cost = optimum(inst, data, **options)
        env.reset()
        replay = execute_plan(env, inst, plan)
        assert replay["total_shifters"] == cost and env.current_vessel_slot is None
        result[name] = cost
        result[name + "_greedy_loaded"] = local_greedy(inst, data, **options)
    assert result["base_greedy_loaded"] == inst.horizon
    result["power_8_prefer_live_loaded"] = local_greedy(inst, data, powered=8, prefer_live=True)
    assert result["base"] == check.objective <= result["size_greedy"]
    assert result["base"] <= result["weight_63"] <= result["weight_54"] <= result["weight_54_power_8"]
    assert result["base"] <= result["power_15"] <= result["power_8"] <= result["weight_54_power_8"]
    assert result["base"] <= result["lock_2"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/container_features/pilot.csv"))
    args = parser.parse_args()
    sized = load_config("scenario_s2_size.yaml")
    plain = load_config("scenario_s2.yaml")
    seeds = seed_list(sized["instances"]["eval"])
    assert seeds == seed_list(plain["instances"]["eval"])
    rows = []
    for seed in seeds:
        rows.append(evaluate(sized["environment"], plain["environment"], seed))
        if len(rows) % 10 == 0:
            print(f"Verified {len(rows)}/{len(seeds)} seeds", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for tag in ("group", "size"):
        print(
            tag,
            "mean candidates, forced share, greedy cost",
            np.mean([r[f"{tag}_candidates_sum"] for r in rows]) / 45,
            np.mean([r[f"{tag}_forced"] for r in rows]) / 45,
            np.mean([r[f"{tag}_greedy"] for r in rows]),
        )
    for key in CASES:
        values = np.array([r[key] for r in rows])
        delta = values - np.array([r["base"] for r in rows])
        complete = sum(r[key + "_greedy_loaded"] == 45 for r in rows)
        print(
            key,
            "mean, paired change, number worse, max change, greedy complete",
            values.mean(),
            delta.mean(),
            (delta > 0).sum(),
            delta.max(),
            complete,
        )
    print("power_8 reefer-first complete", sum(r["power_8_prefer_live_loaded"] == 45 for r in rows))


if __name__ == "__main__":
    main()
