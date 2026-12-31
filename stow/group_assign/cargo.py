"""Synthetic cargo from feature_pilot and an exact completion check for bay-local classes."""

from collections import defaultdict
from copy import copy

import numpy as np

from .heuristics import random_plan
from .instance import plan_shifters


def synthetic_data(inst, seed, active_reefers=5, return_plan=False):
    # A hidden random feasible plan avoids infeasible instances. It does not optimise shifters.
    # `return_plan` also returns that plan, for generating further attributes (cargo_rules.py).
    tiers = inst.vessel_dims[2]
    if inst.size is None or not 0 <= active_reefers <= inst.horizon:
        raise ValueError("The cargo generator needs container sizes and a valid active reefer count")
    rng = np.random.default_rng(seed + 5000000)
    ref = np.asarray(random_plan(inst, rng))
    masses = np.zeros(inst.horizon, dtype=int)
    for v in np.unique(inst.slot_stack):
        ids = ref[inst.slot_stack == v]
        assert len(ids) == tiers
        while True:
            weights = rng.integers(8, 27, size=tiers)
            if weights.sum() <= 18 * tiers:
                masses[ids] = weights
                break
    order = rng.permutation(inst.horizon)
    needs = np.zeros(inst.horizon, dtype=bool)
    needs[ref[order[:active_reefers]]] = True
    plugs = np.zeros(inst.horizon, dtype=int)
    plugs[order] = np.arange(inst.horizon)
    locks = {int(t): int(ref[t]) for t in rng.choice(inst.horizon, 2, replace=False)}
    if return_plan:
        return masses, needs, plugs, locks, ref
    return masses, needs, plugs, locks


def check_plan(env, plan):
    """Check a finished load against every rule, independently of the completion masks."""
    inst = env.inst
    ids = np.asarray(plan)
    if env.current_vessel_slot is not None or sorted(plan) != list(range(inst.horizon)):
        raise RuntimeError("Incomplete load or duplicate box")
    if not np.array_equal(inst.group[ids], inst.slot_group):
        raise RuntimeError("Wrong discharge class")
    if np.any(env.needs_power[ids] & ~env.powered):
        raise RuntimeError("Unpowered reefer")
    counts = np.bincount(inst.slot_stack, weights=inst.size[ids])
    if not np.all((counts == 0) | (counts == np.bincount(inst.slot_stack))):
        raise RuntimeError("Mixed lengths")
    if np.any(np.bincount(inst.slot_stack, weights=env.mass_t[ids]) > env.limit_t):
        raise RuntimeError("Overloaded stack")
    if getattr(env, "rules", None) is not None:
        env.rules.check(inst, plan, env.mass_t)
    if plan_shifters(inst, plan) != env.total_shifters:
        raise RuntimeError("Pair count does not match simulator cost")


def _can_fill(options, used, i=0):
    """Select one disjoint set per stack. Equal supply and demand imply all boxes are used."""
    if i == len(options):
        return True
    for boxes in options[i]:
        if not boxes & used and _can_fill(options, used | boxes, i + 1):
            return True
    return False


class CargoMask:
    """Keep only actions with a full continuation, without consulting costs or the generation plan.

    Enumerate valid bottom-to-top stack fillings once. For each fixed prefix of a stack, store
    the possible *sets* of remaining IDs as Python integer bitsets. The order inside a
    suffix is immaterial for feasibility once we know a valid ordering exists.
    """

    def __init__(self, inst, mass_t, needs_power, powered, limit_t, rules=None):
        """`rules` (cargo_rules.CargoRules) adds slot-level and whole-stack rules to the same search."""
        self.stacks = inst.slot_stack.tolist()
        self.height = inst.vessel_dims[2]
        self.used = 0
        self.prefix = [()] * (max(self.stacks) + 1)
        self.suffix = []
        self.children = []
        self.by_bay = defaultdict(list)
        self.bays = inst.slot_coords[:, 0].tolist()
        supply = {}
        for g, times in inst.demand_positions().items():
            if len(set(inst.slot_coords[times, 0])) > 1:
                raise ValueError("CargoMask requires each group's slots to lie in one bay")
            supply[g] = np.flatnonzero(inst.group == g).tolist()
        edge_ok = rules.pair_ok() if rules is not None else None

        sizes = inst.size.tolist()
        weights = np.asarray(mass_t).tolist()

        def fillings(choices, prefix=(), bits=0, mass=0):
            # Reject repeated boxes, mixed lengths and excess mass as early as possible.
            depth = len(prefix)
            if depth == len(choices):
                yield prefix, bits
                return
            for c in choices[depth]:
                if bits & (1 << c) or (depth and sizes[c] != sizes[prefix[0]]):
                    continue
                total = mass + weights[c]
                if total <= limit_t:
                    yield from fillings(choices, prefix + (c,), bits | (1 << c), total)

        for v in range(len(self.prefix)):
            times = np.flatnonzero(inst.slot_stack == v)
            self.by_bay[self.bays[times[0]]].append(v)
            candidates = [
                [
                    c
                    for c in supply[inst.slot_group[t]]
                    if (powered[t] or not needs_power[c]) and (edge_ok is None or edge_ok[c, t])
                ]
                for t in times
            ]
            suffix, children = defaultdict(set), defaultdict(set)
            positions = times.tolist()
            for stack, bits in fillings(candidates):
                if rules is not None and not rules.stack_ok(positions, stack, mass_t):
                    continue
                for k, box in enumerate(stack):
                    suffix[stack[:k]].add(bits)
                    children[stack[:k]].add(box)
                    bits ^= 1 << box
                suffix[stack].add(0)
            self.suffix.append(dict(suffix))
            self.children.append(dict(children))

    def allowed(self, t):
        """Feasibility decomposes by bay because groups never cross bays in this scenario."""
        v = self.stacks[t]
        others = [
            [m for m in self.suffix[w][self.prefix[w]] if not m & self.used]
            for w in self.by_bay[self.bays[t]]
            if w != v and len(self.prefix[w]) < self.height
        ]
        prefix = self.prefix[v]
        valid = []
        for c in self.children[v].get(prefix, ()):
            if self.used & (1 << c):
                continue
            remaining = [m for m in self.suffix[v][prefix + (c,)] if not m & self.used]
            options = sorted([remaining, *others], key=len)
            if _can_fill(options, 1 << c):
                valid.append(c)
        return valid

    def place(self, t, c):
        self.prefix[self.stacks[t]] += (c,)
        self.used |= 1 << c

    def joint_actions(self, start, width):
        """Enumerate feasible decisions for consecutive slots, padded for the final group.

        Branch on the same continuation check used by the physical simulator.
        The suffix tables can be shared, but never mutate the simulator's prefixes.
        """
        state = copy(self)
        state.prefix = self.prefix.copy()
        plans = []
        end = min(start + width, len(self.stacks))

        def visit(t, choices):
            v = state.stacks[t]
            for c in state.allowed(t):
                if t + 1 == end:
                    plans.append(choices + (c,) + (-1,) * (start + width - end))
                else:
                    used, prefix = state.used, state.prefix[v]
                    state.place(t, c)
                    visit(t + 1, choices + (c,))
                    state.used, state.prefix[v] = used, prefix

        visit(start, ())
        if not plans:
            raise RuntimeError(f"No feasible group at position {start}")
        return np.asarray(plans, dtype=np.int32)
