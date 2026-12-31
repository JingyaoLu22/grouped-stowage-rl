"""Exact completion mask for arbitrary stack heights and classes that span bays.

Classes and vessel stacks form a bipartite graph. Its connected components
are independent for feasibility, even if a yard stack holds boxes from more
than one component. The mask uses no yard costs or hidden generating plan.
"""

from copy import copy
from dataclasses import replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .cargo_milp import CargoModel


def _components(inst):
    groups = inst.slot_group
    stacks = inst.slot_stack + inst.n_groups
    n = int(stacks.max()) + 1
    graph = coo_matrix((np.ones(inst.horizon), (groups, stacks)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    by_slot = labels[groups]
    for label in np.unique(by_slot):
        yield np.flatnonzero(by_slot == label).tolist()


class _Component:
    """A fixed sparse feasibility problem shared by all branches of a mask."""

    def __init__(self, inst, slots, mass_t, needs_power, powered, limit_t, rules):
        # Empty yard stacks omit CargoModel's pair variables and reshuffle rows.
        self.model = m = CargoModel(
            replace(inst, stack_members0=[]), mass_t, needs_power, powered, limit_t, slots, rules
        )
        self.constraints = LinearConstraint(m.matrix.tocsc(), m.lower, m.upper)
        self.objective = np.zeros(m.dim)
        self.integrality = np.ones(m.dim, dtype=np.uint8)
        self.edges = {t: {int(c): m.x[c, t] for c in m.candidates[t]} for t in slots}

    def _valid(self, x):
        m = self.model
        lhs = m.matrix @ x
        return (lhs >= m.lower - 1e-7).all() and (lhs <= m.upper + 1e-7).all()

    def _solve(self, fixed, excluded=()):
        m = self.model
        lb, ub = m.lb.copy(), m.ub.copy()
        for t in m.slots:
            if t in fixed:
                lb[m.x[fixed[t], t]] = 1
        for k in excluded:
            ub[k] = 0
        result = milp(
            self.objective,
            integrality=self.integrality,
            bounds=Bounds(lb, ub),
            constraints=self.constraints,
        )
        if result.status == 2:  # HiGHS proved infeasibility
            return None
        if not result.success or result.x is None:
            raise RuntimeError(f"Undecided cargo feasibility: {result.message}")
        x = np.rint(result.x)
        if np.any(x < lb) or np.any(x > ub) or not self._valid(x):
            raise RuntimeError("MILP returned an invalid cargo completion")
        return x

    def choices(self, t, fixed, witness):
        """Find a full completion for every legal box at t, without fixing t's predecessors."""
        edges = self.edges[t]
        remaining = set(edges).difference(fixed.values())
        found = {}
        while witness is not None:
            current = next(c for c, k in edges.items() if witness[k])
            found[current] = witness
            remaining.remove(current)
            # A legal exchange with another free position is a cheap certificate.
            # A failed exchange says nothing about feasibility. Leave it for the solver.
            for u, other in self.edges.items():
                if u in fixed or u == t or current not in other:
                    continue
                c = next(box for box, k in other.items() if witness[k])
                if c not in remaining:
                    continue
                trial = witness.copy()
                trial[edges[current]] = trial[other[c]] = 0
                trial[edges[c]] = trial[other[current]] = 1
                if self._valid(trial):
                    found[c] = trial
                    remaining.remove(c)
            if not remaining:
                break
            # One infeasibility proof excludes all remaining candidates together.
            witness = self._solve(fixed, (edges[c] for c in found))
        return found


class GeneralCargoMask:
    """Persistent branches for individual position queries and small joint actions."""

    def __init__(self, inst, mass_t, needs_power, powered, limit_t, rules=None):
        self._fixed = {}
        self._cache = {}
        self._part = [None] * inst.horizon
        self._witness = {}
        self._feasible = np.array_equal(
            np.bincount(inst.group, minlength=inst.n_groups),
            np.bincount(inst.slot_group, minlength=inst.n_groups),
        )
        if not self._feasible:
            return
        for slots in _components(inst):
            part = _Component(inst, slots, mass_t, needs_power, powered, limit_t, rules)
            solution = part._solve(self._fixed)
            if solution is None:
                self._feasible = False
                return
            self._witness[part] = solution
            for t in slots:
                self._part[t] = part

    def allowed(self, t):
        """Return all unused boxes admitting a complete load with the box fixed at t."""
        if not 0 <= t < len(self._part):
            raise IndexError(t)
        if t in self._fixed or not self._feasible:
            return []
        if t not in self._cache:
            part = self._part[t]
            self._cache[t] = part.choices(t, self._fixed, self._witness[part])
        return sorted(self._cache[t])

    def place(self, t, c):
        """Commit a legal assignment, retaining certificates for unrelated components."""
        if c not in self.allowed(t):
            raise ValueError(f"No feasible continuation with box {c} at position {t}")
        part = self._part[t]
        self._fixed = {**self._fixed, t: int(c)}
        self._witness = {**self._witness, part: self._cache[t][c]}
        self._cache = {u: choices for u, choices in self._cache.items() if self._part[u] is not part}

    def branch(self, t, c):
        """Commit an assignment on a copy without changing the parent's decisions."""
        child = copy(self)
        child.place(t, c)
        return child

    def joint_actions(self, start, width):
        """Enumerate exact small groups, with -1 for padding after the last slot."""
        if width < 1 or not 0 <= start < len(self._part):
            raise ValueError("Invalid group start or width")
        end = min(start + width, len(self._part))
        plans = []

        def visit(state, t, prefix):
            for c in state.allowed(t):
                if t + 1 == end:
                    plans.append(prefix + (c,) + (-1,) * (start + width - end))
                else:
                    visit(state.branch(t, c), t + 1, prefix + (c,))

        visit(self, start, ())
        if not plans:
            raise RuntimeError(f"No feasible group at position {start}")
        return np.asarray(plans, dtype=np.int32)
