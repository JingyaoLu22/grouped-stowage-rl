"""Exact completion for contiguous groups spanning bays and sharing boundary stacks."""

from copy import copy
from functools import lru_cache
from itertools import combinations

from .cargo_bins import can_fill_bins


@lru_cache(maxsize=16384)
def _fits(boxes, bins):
    """Select lengths for empty single-group stacks, then pack each length separately."""
    fixed = ([], [])
    open_bins = []
    for size, n, plugs, cap in bins:
        if cap < 0:
            return False
        if n:
            (open_bins if size == -1 else fixed[size]).append((n, plugs, cap))
    left = len(boxes[1]) - sum(n for n, _, _ in fixed[1])
    if not open_bins:
        return left == 0 and all(can_fill_bins(boxes[s], fixed[s]) for s in (0, 1))
    # Every empty stack contains one group and has the full number of tiers.
    count, remainder = divmod(left, open_bins[0][0])
    if remainder or not 0 <= count <= len(open_bins):
        return False
    for forty in combinations(range(len(open_bins)), count):
        parts = (fixed[0].copy(), fixed[1].copy())
        for i, stack in enumerate(open_bins):
            parts[i in forty].append(stack)
        if all(can_fill_bins(boxes[s], parts[s]) for s in (0, 1)):
            return True
    return False


@lru_cache(maxsize=8192)
def _minimum(boxes, boundary, other_bins):
    """Least remaining mass a neighboring group must put on a shared stack."""
    size, n, plugs, cap = boundary
    lo = sum(sorted(m for m, _ in boxes[size])[:n])
    hi = cap
    if not _fits(boxes, (boundary,) + other_bins):
        return cap + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _fits(boxes, ((size, n, plugs, mid),) + other_bins):
            hi = mid
        else:
            lo = mid + 1
    return lo


class ChainCargoMask:
    """Each class occupies consecutive stack-major slots. Two neighbors share at most one stack.

    At a group boundary, all preceding stacks consume a multiple of H forty-foot boxes.
    The cumulative forty-foot demand modulo H therefore fixes the length of the split
    stack. Its two sides interact only through remaining mass. A side can reserve its
    minimum feasible mass without eliminating any feasible solution on the other side.
    """

    def __init__(self, inst, mass_t, needs_power, powered, limit_t):
        self.stacks = inst.slot_stack.tolist()
        self.groups = inst.slot_group.tolist()
        self.power = powered.tolist()
        self.attr = list(zip(inst.size.tolist(), mass_t.tolist(), needs_power.tolist()))
        self.supply = [[] for _ in range(inst.n_groups)]
        for c, g in enumerate(inst.group):
            self.supply[g].append(c)
        self.supply = list(map(tuple, self.supply))
        self.rooms = [int(limit_t)] * (1 + max(self.stacks))
        self.sizes = [-1] * len(self.rooms)
        self.demand = [{} for _ in self.supply]
        self.shared = {}
        for v, g, plug in zip(self.stacks, self.groups, self.power):
            n, p = self.demand[g].get(v, (0, 0))
            self.demand[g][v] = (n + 1, p + plug)
        height = inst.vessel_dims[2]
        order = sorted(range(inst.horizon), key=lambda t: self.stacks[t])
        if [self.groups[t] for t in order] != sorted(self.groups):
            raise ValueError("Chain solver requires contiguous classes in stack-major order")
        n40 = 0
        for g, members in enumerate(self.supply[:-1]):
            n40 += sum(self.attr[c][0] for c in members)
            for v in self.demand[g].keys() & self.demand[g + 1].keys():
                if self.sizes[v] != -1:
                    raise ValueError("At most two classes can share a vessel stack")
                self.shared[g, g + 1] = self.shared[g + 1, g] = v
                self.sizes[v] = int(n40 % height != 0)

    def branch(self, t, c):
        """Copy only the changed group and small stack vectors. Caller checks local eligibility."""
        child = copy(self)
        g, v = self.groups[t], self.stacks[t]
        size, mass, _ = self.attr[c]
        child.supply = self.supply.copy()
        child.supply[g] = tuple(x for x in self.supply[g] if x != c)
        child.demand = self.demand.copy()
        child.demand[g] = self.demand[g].copy()
        n, p = self.demand[g][v]
        child.demand[g][v] = (n - 1, p - self.power[t])
        child.rooms = self.rooms.copy()
        child.rooms[v] -= mass
        child.sizes = self.sizes.copy()
        child.sizes[v] = size
        return child

    def place(self, t, c):
        child = self.branch(t, c)
        self.supply, self.demand = child.supply, child.demand
        self.rooms, self.sizes = child.rooms, child.sizes

    def _boxes(self, g):
        parts = ([], [])
        for c in self.supply[g]:
            size, m, live = self.attr[c]
            parts[size].append((m, live))
        return tuple(tuple(sorted(part)) for part in parts)

    def _reserve(self, g, direction):
        neighbor = g + direction
        v = self.shared.get((g, neighbor))
        if v is None or not self.demand[neighbor][v][0]:
            return 0
        further = self.shared.get((neighbor, neighbor + direction))
        reserve = self._reserve(neighbor, direction)
        other = tuple(
            (self.sizes[w], n, p, self.rooms[w] - (reserve if w == further else 0))
            for w, (n, p) in self.demand[neighbor].items()
            if w != v
        )
        return _minimum(
            self._boxes(neighbor), (self.sizes[v], *self.demand[neighbor][v], self.rooms[v]), other
        )

    def allowed(self, t):
        """Exactly the boxes that can be fixed at t while retaining a full completion."""
        g, v = self.groups[t], self.stacks[t]
        caps = {w: self.rooms[w] for w in self.demand[g]}
        for d in (-1, 1):
            w = self.shared.get((g, g + d))
            if w is not None:
                caps[w] -= self._reserve(g, d)
        other = tuple((self.sizes[w], n, p, caps[w]) for w, (n, p) in self.demand[g].items() if w != v)
        n, plugs = self.demand[g][v]
        boxes = self._boxes(g)
        valid = []
        for c in self.supply[g]:
            size, m, live = self.attr[c]
            if self.sizes[v] not in (-1, size) or (live and not self.power[t]) or m > caps[v]:
                continue
            left = list(boxes)
            a = boxes[size]
            i = a.index((m, live))
            left[size] = a[:i] + a[i + 1 :]
            current = (size, n - 1, plugs - self.power[t], caps[v] - m)
            if _fits(tuple(left), (current,) + other):
                valid.append(c)
        return valid
