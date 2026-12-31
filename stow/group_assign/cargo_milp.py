"""MILP for fixed-sequence loading with class, length, stack-mass and reefer-power rules.

Variables and the reshuffle identity follow `milp.py`: x[c, t] assigns box c to position t and
y[i, j] is paid when the lower box j leaves a yard stack before the upper box i. One binary per
vessel stack fixes its container length. The model can cover a subset of positions (for
instances that decompose) and can charge only the reshuffles paid before a given position
(for rolling windows that still keep the whole remaining load feasible).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class CargoModel:
    def __init__(
        self, inst, mass_t=None, needs_power=None, powered=None, limit_t=None, slots=None, rules=None
    ):
        """`powered` marks positions with a plug and `limit_t` caps each vessel stack. Either may be None.

        `rules` (cargo_rules.CargoRules) removes edges that break a slot-level rule and adds the
        vertical weight and high-cube clearance rows of each vessel stack.
        """
        self.slots = list(range(inst.horizon)) if slots is None else [int(t) for t in slots]
        self.candidates = {}
        edge_ok = rules.pair_ok() if rules is not None else None
        for t in self.slots:
            ids = np.flatnonzero(inst.group == inst.slot_group[t])
            if powered is not None and not powered[t]:
                ids = ids[~needs_power[ids]]
            if edge_ok is not None:
                ids = ids[edge_ok[ids, t]]
            self.candidates[t] = ids
        x = self.x = {
            (int(c), t): k for k, (c, t) in enumerate((c, t) for t in self.slots for c in self.candidates[t])
        }
        times = {}
        for c, t in x:
            times.setdefault(c, []).append(t)
        stacks = sorted({int(inst.slot_stack[t]) for t in self.slots})
        z = {v: len(x) + i for i, v in enumerate(stacks)}
        # Only pairs of modelled boxes depend on the decisions.
        self.pairs = [
            (i, j)
            for members in inst.stack_members0
            for a, j in enumerate(members)
            for i in members[a + 1 :]
            if i in times and j in times
        ]
        self.first_y = len(x) + len(z)
        self.dim = self.first_y + len(self.pairs)
        rows, cols, coeffs, lower, upper, due = [], [], [], [], [], []

        def add(terms, lo, hi, t=-1):
            for k, coef in terms:
                rows.append(len(lower))
                cols.append(k)
                coeffs.append(coef)
            lower.append(lo)
            upper.append(hi)
            due.append(t)

        for t in self.slots:
            ids = self.candidates[t]
            add([(x[c, t], 1) for c in ids], 1, 1)
            add([(x[c, t], 1) for c in ids if inst.size[c]] + [(z[int(inst.slot_stack[t])], -1)], 0, 0)
        for c in sorted(times):  # box order keeps the row order, and so the solver's tie-breaks, stable
            add([(x[c, t], 1) for t in times[c]], 1, 1)
        if limit_t is not None:
            for v in stacks:
                members = [t for t in self.slots if inst.slot_stack[t] == v]
                add([(x[c, t], mass_t[c]) for t in members for c in self.candidates[t]], 0, limit_t)
        if rules is not None:
            in_model = set(self.slots)
            for v in stacks:
                members = np.flatnonzero(inst.slot_stack == v).tolist()  # bottom to top
                if rules.tolerance_t is not None:
                    for low, up in zip(members, members[1:]):
                        if low in in_model and up in in_model:
                            terms = [(x[c, up], mass_t[c]) for c in self.candidates[up]]
                            terms += [(x[c, low], -mass_t[c]) for c in self.candidates[low]]
                            add(terms, -np.inf, rules.tolerance_t)
                if rules.hc_cap is not None:
                    hold = [t for t in members if t in in_model and not rules.deck[t]]
                    terms = [(x[c, t], 1) for t in hold for c in self.candidates[t] if rules.high_cube[c]]
                    if terms:
                        add(terms, 0, rules.hc_cap[v])
        # Row t of pair (i above j) charges a reshuffle once j has left by position t and i has not.
        for index, (i, j) in enumerate(self.pairs):
            for t in times[j]:
                terms = [(self.first_y + index, 1)]
                terms.extend((x[i, u], 1) for u in times[i] if u < t)
                terms.extend((x[j, u], -1) for u in times[j] if u <= t)
                add(terms, 0, np.inf, t)
        self.matrix = coo_matrix((coeffs, (rows, cols)), shape=(len(lower), self.dim)).tocsr()
        self.lower, self.upper, self.due = np.array(lower, float), np.array(upper, float), np.array(due)
        self.lb, self.ub = np.zeros(self.dim), np.ones(self.dim)

    def fix(self, t, c):
        """Commit box c to position t for all later solves."""
        for other in self.candidates[t]:
            self.lb[self.x[other, t]] = self.ub[self.x[other, t]] = float(other == c)

    def solve(self, charge_before=None, time_limit=60.0):
        """Return ({position: box}, reshuffles, proven lower bound).

        With `charge_before`, reshuffles paid at that position or later are free. The later
        positions still constrain the solution.
        """
        lower = (
            self.lower if charge_before is None else np.where(self.due >= charge_before, -np.inf, self.lower)
        )
        res = milp(
            (np.arange(self.dim) >= self.first_y).astype(float),
            integrality=(np.arange(self.dim) < self.first_y).astype(int),
            bounds=Bounds(self.lb, self.ub),
            constraints=LinearConstraint(self.matrix, lower, self.upper),
            options={"mip_rel_gap": 0.0, "time_limit": float(time_limit)},
        )
        if res.x is None:
            raise RuntimeError(res.message)
        plan = {
            t: next(int(c) for c in ids if res.x[self.x[int(c), t]] > 0.5)
            for t, ids in self.candidates.items()
        }
        return plan, round(res.fun), int(np.ceil(res.mip_dual_bound - 1e-6))
