"""Static instance data and an exact, lightweight yard model for `StowageEnv`.

Shifter semantics of the original environment (`StowageEnv._process_shifters`):
retrieving the container at yard position (bay, row, tier) costs one shifter
for every container currently above it in the same (bay, row) stack. Those
containers then slide down one tier inside the same stack, keeping their
relative order. No container ever changes stack and none is added.

Consequence used throughout this package (verified in tests):

    total shifters = #{(i, j) : i initially above j in the same stack,
                               j is retrieved, and i is not retrieved before j}

The `YardModel` below reproduces exactly that transition so that a group of
assignments can be constructed in a *virtual* state before it is committed to
the real environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from envs.stowage_gym import StateIds, StowageEnv
from envs.stowage_size import OPEN, SIZE, completable

BAY = StateIds.BAY.value
ROW = StateIds.ROW.value
TIER = StateIds.TIER.value
OCC = StateIds.IS_OCCUPIED.value
GRP = StateIds.GROUP.value


@dataclass
class StowageInstance:
    """Everything a planner needs about one reset `StowageEnv`.

    Container ids are the yard-state row indices of the containers at reset
    time. A container's *current* yard index changes when containers below it
    are retrieved (gravity), so actions sent to `StowageEnv.step` are always
    recomputed from the container id via `YardModel.yard_index`.
    """

    n_containers: int
    group: np.ndarray  # [N] container group
    stack: np.ndarray  # [N] stack id
    tier0: np.ndarray  # [N] initial tier, 1-based
    stack_bay: np.ndarray  # [S] physical bay coordinate of each stack
    stack_row: np.ndarray  # [S]
    stack_members0: List[List[int]]  # bottom -> top container ids
    coord_to_yard_index: Dict[Tuple[int, int, int], int]
    slot_sequence: List[int]  # vessel slot indices in fill order
    slot_group: np.ndarray  # [T]
    slot_coords: np.ndarray  # [T, 3] (bay, row, tier) of vessel slots
    yard_dims: Tuple[int, int, int]  # (#odd bays, rows, tiers) of the yard
    vessel_dims: Tuple[int, int, int]
    yard_bay_values: np.ndarray  # sorted odd yard bay coordinates
    vessel_bay_values: np.ndarray
    n_groups: int
    size: Optional[np.ndarray] = None  # [N] 0 = 20ft, 1 = 40ft; None without container sizes
    slot_stack: Optional[np.ndarray] = None  # [T] vessel stack of each position (with sizes only)

    @property
    def horizon(self) -> int:
        return len(self.slot_sequence)

    @classmethod
    def from_env(cls, env: StowageEnv, slot_sequence: Sequence[int]) -> "StowageInstance":
        ys = env.yard_state
        occupied = np.where(ys[:, OCC] == 1)[0]
        if np.any(ys[occupied, BAY] % 2 == 0):
            raise NotImplementedError(
                "40ft (even-bay) containers are not used by StowageEnv and not supported here"
            )
        coord_to_idx = {(int(b), int(r), int(t)): i for i, (b, r, t) in enumerate(ys[:, :3])}

        stack_keys = sorted({(int(ys[i, BAY]), int(ys[i, ROW])) for i in occupied})
        stack_of_key = {k: s for s, k in enumerate(stack_keys)}
        n = len(occupied)
        group = np.asarray(ys[occupied, GRP], dtype=np.int64)
        stack = np.array([stack_of_key[(int(ys[i, BAY]), int(ys[i, ROW]))] for i in occupied], dtype=np.int64)
        tier0 = np.asarray(ys[occupied, TIER], dtype=np.int64)
        members: List[List[int]] = [[] for _ in stack_keys]
        for c in np.argsort(tier0, kind="stable"):
            members[stack[c]].append(int(c))
        for s, m in enumerate(members):
            tiers = [int(tier0[c]) for c in m]
            if tiers != list(range(1, len(m) + 1)):
                raise ValueError(f"stack {stack_keys[s]} is not gravity-consistent: tiers {tiers}")

        seq = [int(x) for x in slot_sequence]
        vs = env.vessel_state
        yard_bays = np.unique(ys[:, BAY])
        vessel_bays = np.unique(vs[:, BAY])
        inst = cls(
            n_containers=n,
            group=group,
            stack=stack,
            tier0=tier0,
            stack_bay=np.array([k[0] for k in stack_keys], dtype=np.int64),
            stack_row=np.array([k[1] for k in stack_keys], dtype=np.int64),
            stack_members0=members,
            coord_to_yard_index=coord_to_idx,
            slot_sequence=seq,
            slot_group=np.asarray(vs[seq, GRP], dtype=np.int64) if seq else np.zeros(0, dtype=np.int64),
            slot_coords=np.asarray(vs[seq, :3], dtype=np.int64) if seq else np.zeros((0, 3), dtype=np.int64),
            yard_dims=(int(env.yard_shape[0]), int(env.yard_shape[1]), int(env.yard_shape[2])),
            vessel_dims=(int(env.vessel_shape[0]), int(env.vessel_shape[1]), int(env.vessel_shape[2])),
            yard_bay_values=yard_bays[yard_bays % 2 == 1],
            vessel_bay_values=vessel_bays[vessel_bays % 2 == 1],
            n_groups=int(env.group_num),
            size=ys[occupied, SIZE].copy() if getattr(env, "stack_size", None) is not None else None,
        )
        if inst.size is not None:
            inst.slot_stack = env._stack_of_slot[seq].copy()
        # container id -> yard index at reset must be the identity mapping onto `occupied`
        inst._occupied_at_reset = occupied  # type: ignore[attr-defined]
        return inst

    def demand_positions(self) -> Dict[int, np.ndarray]:
        """Sequence positions at which each group is demanded."""
        return {g: np.where(self.slot_group == g)[0] for g in range(self.n_groups)}


class YardModel:
    """Exact replica of the yard transition of `StowageEnv` (stacks of container ids)."""

    __slots__ = ("inst", "stacks", "present", "level")

    def __init__(self, inst: StowageInstance):
        self.inst = inst
        self.stacks: List[List[int]] = [list(m) for m in inst.stack_members0]
        self.present = np.ones(inst.n_containers, dtype=bool)
        self.level = np.asarray(inst.tier0, dtype=np.int64) - 1  # 0-based position in its stack

    def copy(self) -> "YardModel":
        other = YardModel.__new__(YardModel)
        other.inst = self.inst
        other.stacks = [list(s) for s in self.stacks]
        other.present = self.present.copy()
        other.level = self.level.copy()
        return other

    def n_above(self, c: int) -> int:
        st = self.stacks[self.inst.stack[c]]
        return len(st) - int(self.level[c]) - 1

    def n_above_all(self) -> np.ndarray:
        heights = np.array([len(s) for s in self.stacks], dtype=np.int64)
        return heights[self.inst.stack] - self.level - 1

    def heights(self) -> np.ndarray:
        return np.array([len(s) for s in self.stacks], dtype=np.int64)

    def retrieve(self, c: int) -> int:
        if not self.present[c]:
            raise ValueError(f"container {c} already retrieved")
        s = self.inst.stack[c]
        st = self.stacks[s]
        k = int(self.level[c])
        shifters = len(st) - k - 1
        del st[k]
        for above in st[k:]:
            self.level[above] -= 1
        self.present[c] = False
        self.level[c] = -1
        return shifters

    def yard_index(self, c: int) -> int:
        s = self.inst.stack[c]
        key = (int(self.inst.stack_bay[s]), int(self.inst.stack_row[s]), int(self.level[c]) + 1)
        return self.inst.coord_to_yard_index[key]

    def matches_env(self, env: StowageEnv) -> bool:
        """True iff occupancy, group and size of every yard position equal the env's."""
        ys = env.yard_state
        expected_occ = np.zeros(len(ys), dtype=bool)
        expected_grp = {}
        for c in np.where(self.present)[0]:
            idx = self.yard_index(int(c))
            expected_occ[idx] = True
            expected_grp[idx] = int(self.inst.group[c])
        if not np.array_equal(expected_occ, ys[:, OCC] == 1):
            return False
        if self.inst.size is not None:
            ids = np.where(self.present)[0]
            if not np.array_equal(ys[[self.yard_index(int(c)) for c in ids], SIZE], self.inst.size[ids]):
                return False
        return all(int(ys[i, GRP]) == g for i, g in expected_grp.items())


class SizeState:
    """Vessel-stack sizes during planning; applies the rule of `SizedStowageEnv` with its exact look-ahead."""

    def __init__(self, inst: StowageInstance):
        self.inst = inst
        self.stack_size = np.full(int(inst.slot_stack.max()) + 1, OPEN)
        self.left40 = np.bincount(inst.group[inst.size == 1], minlength=inst.n_groups)
        self.need = np.zeros(
            (len(self.stack_size), inst.n_groups), dtype=int
        )  # free slots per stack and group
        np.add.at(self.need, (inst.slot_stack, inst.slot_group), 1)

    def copy(self) -> "SizeState":
        other = SizeState.__new__(SizeState)
        other.inst = self.inst
        other.stack_size, other.left40, other.need = (
            self.stack_size.copy(),
            self.left40.copy(),
            self.need.copy(),
        )
        return other

    def place(self, position: int, size: int) -> None:
        v, g = self.inst.slot_stack[position], self.inst.slot_group[position]
        self.stack_size[v] = size
        self.left40[g] -= size
        self.need[v, g] -= 1

    def allowed(self, position: int) -> List[int]:
        """Sizes that may go into `position` when all earlier positions are filled."""
        v, g = self.inst.slot_stack[position], self.inst.slot_group[position]
        if self.stack_size[v] != OPEN:
            return [int(self.stack_size[v])]
        n40, n = int(self.left40[g]), int(self.need[:, g].sum())
        if n40 in (0, n):
            return [int(n40 > 0)]
        out = []
        for s in (0, 1):
            after = self.copy()
            after.place(position, s)
            if completable(after.stack_size, after.left40, after.need):
                out.append(s)
        return out

    def patterns(self, positions: Sequence[int]) -> List[Tuple[int, ...]]:
        """All joint sizes of consecutive `positions` that leave the rest of the vessel completable."""
        out: List[Tuple[int, ...]] = [()]
        states = [self]
        for p in positions:
            nxt = [(pat + (s,), st) for pat, st in zip(out, states) for s in st.allowed(p)]
            out, states = [pat for pat, _ in nxt], []
            for pat, st in nxt:
                after = st.copy()
                after.place(p, pat[-1])
                states.append(after)
        return out

    def slot_size(self, positions) -> np.ndarray:
        """Size of the vessel stack of each position (`OPEN` if undecided)."""
        return self.stack_size[self.inst.slot_stack[positions]]


def plan_shifters(inst: StowageInstance, plan: Sequence[int]) -> int:
    """Total shifters of a complete plan (container id per sequence position) via the pair identity."""
    pos = np.full(inst.n_containers, np.iinfo(np.int64).max, dtype=np.int64)
    for t, c in enumerate(plan):
        pos[c] = t
    total = 0
    for members in inst.stack_members0:
        for a, j in enumerate(members):  # j lower
            if pos[j] == np.iinfo(np.int64).max:
                continue
            for i in members[a + 1 :]:  # i above j
                if pos[i] > pos[j]:
                    total += 1
    return total


def forced_shifters(inst: StowageInstance) -> int:
    """Reshuffles no plan can avoid: the lower box's last compatible position precedes the upper box's first."""
    demand = inst.demand_positions()
    first = {g: positions[0] for g, positions in demand.items()}
    last = {g: positions[-1] for g, positions in demand.items()}
    return sum(
        int(last[inst.group[lower]] < first[inst.group[upper]])
        for members in inst.stack_members0
        for a, lower in enumerate(members)
        for upper in members[a + 1 :]
    )
