"""Exact MILP for container assignment under a fixed slot sequence (HiGHS via SciPy).

Formulation (positions t of the fixed sequence, container c of group g_c):

    x[c,t] in {0,1}            for g_c == g_t        (container c fills position t)
    sum_c x[c,t] = 1           every position is filled
    sum_t x[c,t] <= 1          a container is used at most once
    X_c(<t) = sum_{t'<t} x[c,t'],  X_c(<=t) = X_c(<t) + x[c,t]

    For every pair (i above j) in the same current stack, y[i,j] >= 0 and
    y[i,j] >= X_j(<=t) - X_i(<t)    for every position t demanding g_j

    minimise sum y[i,j]

y[i,j] = 1 exactly when j is retrieved and i was not retrieved earlier, which
is the shifter identity documented in `instance.py`. The objective therefore
equals the shifters counted by `StowageEnv` (cross-checked in tests and in
`solve_*` when `verify=True`).

With container sizes (`inst.size`), z[v] in {0,1} is the size of vessel stack v and every
position t in v gets sum_{c is 40ft} x[c,t] = z[v]. In a window, z also covers the vessel stacks of later
positions, and every group must keep exactly the 40ft containers that its later slots need:
sum_{t in window, c is 40ft of g} x[c,t] + sum_v (later slots of g in v) z[v] = 40ft containers of g left.

`window` restricts the positions to the next W positions from the current
yard state (rolling-horizon "grouped" optimisation, myopic beyond W).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from envs.stowage_size import OPEN
from scipy.optimize import Bounds, LinearConstraint, milp

from .instance import SizeState, StowageInstance, YardModel

_STATUS = {0: "optimal", 1: "time_or_iteration_limit", 2: "infeasible", 3: "unbounded", 4: "other"}


@dataclass
class MilpResult:
    status: str
    objective: Optional[float]  # value of the returned feasible solution (shifters)
    dual_bound: Optional[float]  # proven lower bound on shifters
    gap: Optional[float]  # relative gap reported by HiGHS
    solve_time: float
    build_time: float
    n_binary: int
    n_constraints: int
    assignment: Dict[int, int] = field(default_factory=dict)  # sequence position -> container id

    @property
    def has_solution(self) -> bool:
        return self.objective is not None


def solve_window(
    inst: StowageInstance,
    yard: YardModel,
    positions: Sequence[int],
    time_limit: float = 60.0,
    mip_rel_gap: float = 0.0,
    sizes: Optional[SizeState] = None,
) -> MilpResult:
    """Minimise shifters incurred while filling `positions` (in order) from the current `yard`.

    `sizes` is the current state of the vessel stacks; needed iff the instance has container sizes.
    """
    if (sizes is None) != (inst.size is None):
        raise ValueError("`sizes` must be given exactly for instances with container sizes")
    t0 = time.perf_counter()
    positions = list(positions)
    W = len(positions)
    present = np.where(yard.present)[0]
    pos_group = [int(inst.slot_group[p]) for p in positions]

    var_index: Dict[tuple, int] = {}
    by_cont: Dict[int, List[int]] = {}
    by_pos: List[List[int]] = [[] for _ in range(W)]
    for w, g in enumerate(pos_group):
        for c in present[inst.group[present] == g]:
            k = len(var_index)
            var_index[(int(c), w)] = k
            by_cont.setdefault(int(c), []).append(w)
            by_pos[w].append(k)
    n_x = len(var_index)

    pairs = []
    for st in yard.stacks:
        for a, j in enumerate(st):
            for i in st[a + 1 :]:
                if j in by_cont:  # j can be retrieved inside the window
                    pairs.append((i, j))
    n_y = len(pairs)
    n_z = 0 if sizes is None else len(sizes.stack_size)
    n_var = n_x + n_y + n_z

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for w in range(W):  # each position exactly once
        for k in by_pos[w]:
            rows.append(r), cols.append(k), vals.append(1.0)
        lo.append(1.0), hi.append(1.0)
        r += 1
    for c, ws in by_cont.items():  # each container at most once
        for w in ws:
            rows.append(r), cols.append(var_index[(c, w)]), vals.append(1.0)
        lo.append(-np.inf), hi.append(1.0)
        r += 1
    for p_idx, (i, j) in enumerate(pairs):
        y = n_x + p_idx
        wj = by_cont[j]
        wi = by_cont.get(i, [])
        for w in wj:  # y - X_j(<=w) + X_i(<w) >= 0
            rows.append(r), cols.append(y), vals.append(1.0)
            for w2 in wj:
                if w2 <= w:
                    rows.append(r), cols.append(var_index[(j, w2)]), vals.append(-1.0)
            for w2 in wi:
                if w2 < w:
                    rows.append(r), cols.append(var_index[(i, w2)]), vals.append(1.0)
            lo.append(0.0), hi.append(np.inf)
            r += 1

    if sizes is not None:  # one container size per vessel stack
        for w, p in enumerate(positions):
            for c in present[(inst.group[present] == pos_group[w]) & (inst.size[present] == 1)]:
                rows.append(r), cols.append(var_index[(int(c), w)]), vals.append(1.0)
            rows.append(r), cols.append(n_x + n_y + int(inst.slot_stack[p])), vals.append(-1.0)
            lo.append(0.0), hi.append(0.0)
            r += 1
        later = sizes.need.copy()
        np.add.at(later, (inst.slot_stack[positions], inst.slot_group[positions]), -1)
        for g in np.flatnonzero(later.sum(0)):
            for c in present[(inst.group[present] == g) & (inst.size[present] == 1)]:
                for w in by_cont.get(int(c), []):
                    rows.append(r), cols.append(var_index[(int(c), w)]), vals.append(1.0)
            for v in np.flatnonzero(later[:, g]):
                rows.append(r), cols.append(n_x + n_y + int(v)), vals.append(float(later[v, g]))
            lo.append(float(sizes.left40[g])), hi.append(float(sizes.left40[g]))
            r += 1

    c_obj = np.zeros(n_var)
    c_obj[n_x : n_x + n_y] = 1.0
    integrality = np.zeros(n_var)
    integrality[:n_x] = 1
    integrality[n_x + n_y :] = 1
    lb, ub = np.zeros(n_var), np.ones(n_var)
    if sizes is not None:
        decided = np.flatnonzero(sizes.stack_size != OPEN)
        lb[n_x + n_y + decided] = ub[n_x + n_y + decided] = sizes.stack_size[decided]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n_var))
    build_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    res = milp(
        c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, np.array(lo), np.array(hi)),
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap), "disp": False},
    )
    solve_time = time.perf_counter() - t1

    status = _STATUS.get(res.status, f"code_{res.status}")
    out = MilpResult(
        status=status,
        objective=None,
        dual_bound=getattr(res, "mip_dual_bound", None),
        gap=getattr(res, "mip_gap", None),
        solve_time=solve_time,
        build_time=build_time,
        n_binary=n_x,
        n_constraints=r,
    )
    if res.x is not None:
        x = res.x[:n_x]
        for (c, w), k in var_index.items():
            if x[k] > 0.5:
                out.assignment[positions[w]] = c
        out.objective = float(round(res.fun))
    return out


def solve_full(inst: StowageInstance, time_limit: float = 300.0, mip_rel_gap: float = 0.0) -> MilpResult:
    """Full-horizon exact MILP from the reset state (offline, complete information)."""
    sizes = SizeState(inst) if inst.size is not None else None
    return solve_window(inst, YardModel(inst), list(range(inst.horizon)), time_limit, mip_rel_gap, sizes)


def rolling_window_plan(
    inst: StowageInstance, window: int, time_limit: float = 30.0, mip_rel_gap: float = 0.0
) -> tuple[List[int], Dict]:
    """Grouped optimisation: solve the next `window` positions exactly, commit them all, repeat."""
    yard = YardModel(inst)
    sizes = SizeState(inst) if inst.size is not None else None
    plan: List[int] = []
    stats = {"windows": 0, "solve_time": 0.0, "build_time": 0.0, "non_optimal_windows": 0}
    t = 0
    while t < inst.horizon:
        positions = list(range(t, min(t + window, inst.horizon)))
        res = solve_window(inst, yard, positions, time_limit, mip_rel_gap, sizes)
        stats["windows"] += 1
        stats["solve_time"] += res.solve_time
        stats["build_time"] += res.build_time
        if res.status != "optimal":
            stats["non_optimal_windows"] += 1
        if not res.has_solution:
            raise RuntimeError(f"window starting at {t} has no solution (status {res.status})")
        for p in positions:
            c = res.assignment[p]
            yard.retrieve(c)
            if sizes is not None:
                sizes.place(p, int(inst.size[c]))
            plan.append(c)
        t = positions[-1] + 1
    return plan, stats
