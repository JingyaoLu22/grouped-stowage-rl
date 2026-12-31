"""Exact full and rolling MILP for bay-local classes in a bay-by-bay loading order.

The set of boxes removed by each complete bay is fixed. For a partial bay,
each box removed now also pays for every box above it destined for a later
bay. Those costs must be in the window objective, even though their sum over
the whole bay is constant. Earlier bays' boxes have already left the yard.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from group_assign.cargo_milp import CargoModel
from group_assign.instance import YardModel


def _later_above(inst, bay):
    dest = np.full(inst.n_groups, -1, dtype=int)
    for t, g in enumerate(inst.slot_group):
        if dest[g] not in (-1, bay[t]):
            raise ValueError(f"Class {g} spans bays")
        dest[g] = bay[t]
    if np.any(np.diff(bay) < 0) or np.any(dest[inst.group] < 0):
        raise ValueError("Expected complete, bay-by-bay loading")
    box_bay = dest[inst.group]
    count = np.zeros(inst.n_containers, dtype=int)
    for stack in inst.stack_members0:
        for i, c in enumerate(stack):
            count[c] = sum(box_bay[upper] > box_bay[c] for upper in stack[i + 1 :])
    return count


def _bay_solver(env, slots, later):
    """Reuse the matrix and identical committed-prefix subproblems across widths."""
    m = CargoModel(
        env.inst, env.mass_t, env.needs_power, env.powered, env.limit_t, slots=slots, rules=env.rules
    )
    integrality = (np.arange(m.dim) < m.first_y).astype(int)
    matrix = m.matrix.tocsc()
    # CargoModel.x is in slot order. Use the actual variable indices for all coefficients.
    cross = np.zeros(m.dim)
    for (c, t), idx in m.x.items():
        cross[idx] = later[c]

    @lru_cache(None)
    def problem(end):
        obj = (np.arange(m.dim) >= m.first_y).astype(float)
        for (c, t), idx in m.x.items():
            if t < end:
                obj[idx] = cross[idx]
        lower = np.where(m.due >= end, -np.inf, m.lower)
        return obj, LinearConstraint(matrix, lower, m.upper)

    @lru_cache(None)
    def solve(prefix, end):
        obj, constraints = problem(end)
        # A fixed x=1 suffices because every slot has its own assignment equality.
        lb = m.lb.copy()
        for t, c in zip(slots, prefix):
            lb[m.x[c, t]] = 1
        # Some HiGHS versions can retain a spurious pair charge after presolve.
        # Independently recompute the prefix cost and retry the original matrix if needed.
        for presolve in (True, False):
            res = milp(
                obj,
                integrality=integrality,
                bounds=Bounds(lb, m.ub),
                constraints=constraints,
                options={"mip_rel_gap": 0.0, "time_limit": 60.0, "presolve": presolve},
            )
            if not res.success or res.x is None:
                continue
            cost = round(res.fun)
            if abs(cost - res.fun) > 1e-5 or abs(cost - res.mip_dual_bound) > 1e-5:
                continue
            picks = tuple(
                next(int(c) for c in m.candidates[t] if res.x[m.x[c, t]] > 0.5)
                for t in range(slots.start + len(prefix), end)
            )
            rank = {c: t for t, c in enumerate(prefix + picks)}
            actual = sum(later[c] for c in rank) + sum(
                j in rank and rank.get(i, len(rank)) > rank[j] for i, j in m.pairs
            )
            if actual == cost:
                return picks, cost
        raise RuntimeError(f"Unverified MILP solution for bay at {slots.start}, through position {end}")

    return solve


def solve_all(env, windows=(1, 2, 4, 8, 15, 200)) -> dict[int, list[int]]:
    """Return one complete plan per window, leaving the reset cargo environment untouched."""
    inst = env.inst
    bay = inst.slot_coords[:, 0]
    later = _later_above(inst, bay)
    plans = {w: [] for w in windows}
    if any(w < 1 for w in plans):
        raise ValueError("Window sizes must be positive")
    yards = {w: YardModel(inst) for w in plans}
    edges = [0, *(np.flatnonzero(np.diff(bay)) + 1).tolist(), inst.horizon]
    for start, stop in zip(edges, edges[1:]):
        solve = _bay_solver(env, range(start, stop), later)
        for w, plan in plans.items():
            paid = 0
            while len(plan) < stop:
                # Intersect a global window with this bay. Splitting at a bay boundary
                # is exact because a completed bay leaves a fixed set of boxes.
                end = min(stop, (len(plan) // w + 1) * w)
                picks, cost = solve(tuple(plan[start:]), end)
                paid += sum(yards[w].retrieve(c) for c in picks)
                if paid != cost:
                    raise RuntimeError(
                        f"Window {w}, bay start {start}, end {end}: yard {paid} vs MILP {cost}"
                    )
                plan.extend(picks)
    return plans
