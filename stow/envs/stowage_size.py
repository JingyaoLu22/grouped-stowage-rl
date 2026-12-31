"""`StowageEnv` with 20ft/40ft containers.

Mirrors the size rule of the separate yard stacking simulator (`stack`, not part of this repository). There, every yard stack (the destination) holds one
size only. Here the destination is the vessel, so every vessel stack (bay, row) holds one size only and the
first container loaded into it decides which. As in `stack`, a 40ft container takes one slot, about 30% of
the containers are 40ft, the size seed is `seed + 7919`, and incompatible actions are masked.

Differences from `stack`, needed because every container must be loaded and there are no spare slots:
  * Sizes are drawn so that a complete loading exists: some vessel stacks are drawn as 40ft, and each group
    gets as many 40ft containers as it has slots in them. The draw is not revealed to the agent.
  * `size_lookahead=True` (default) also masks a size that would make it impossible to load the rest.
    With False only the immediate rule is masked, as in `stack`; a dead end then costs 1000 and ends the episode.

Yard layout, vessel demand, slot order and shifter counting are those of `StowageEnv` for the same seed.

Observation: two extra attributes per slot.
  SIZE        0 = 20ft, 1 = 40ft; in the last row (current target) the size of its vessel stack, 2 = still open
  SIZE_MATCH  yard containers only: 1 if the size fits the current vessel stack
`size_features=False` keeps the rule and the mask but hides both attributes (ablation).
"""

from typing import Dict, Optional

import gymnasium as gym
import numpy as np

from .stowage_gym import StateIds, StowageEnv

BAY, ROW, OCC, GRP = (StateIds[k].value for k in ("BAY", "ROW", "IS_OCCUPIED", "GROUP"))
SIZE, SIZE_MATCH = 5, 6
OPEN = 2  # size of a vessel stack that is still empty
DEAD_END_PENALTY = 1000.0


def completable(stack_size: np.ndarray, left40: np.ndarray, need: np.ndarray) -> bool:
    """Can all free vessel slots be filled when `left40[g]` containers of group g in the yard are 40ft?

    `need[v, g]` counts the free slots of group g in vessel stack v. Each open stack becomes 20ft or 40ft;
    every group must then have exactly `left40[g]` free slots in 40ft stacks (the 20ft count follows,
    because containers and free slots are equally many per group).
    """
    left = left40 - need[stack_size == 1].sum(0)
    rows = need[(stack_size == OPEN) & (need.sum(1) > 0)]
    rest = np.cumsum(rows[::-1], axis=0)[::-1]  # demand of this stack and all later ones
    states = {tuple(left)}
    for i, row in enumerate(rows):
        nxt = set()
        for st in states:
            if min(st) < 0 or np.any(np.array(st) > rest[i]):
                continue
            nxt.add(st)
            nxt.add(tuple(np.array(st) - row))
        states = nxt
    return tuple([0] * len(left)) in states


def uses_size_features(config: Dict) -> bool:
    return bool(config.get("container_sizes") and config.get("size_features", True))


class SizedStowageEnv(StowageEnv):
    def __init__(self, config: Dict = None, render_mode: Optional[str] = None):
        config = config or {}
        super().__init__(config, render_mode)
        self.forty_fraction = config.get("forty_fraction", 0.3)
        self.size_lookahead = config.get("size_lookahead", True)
        self.num_slot_attrs = 7
        self._shown_attrs = 7 if config.get("size_features", True) else 5
        box = (
            self.observation_space if self.action_mask == "default" else self.observation_space["observation"]
        )
        box = gym.spaces.Box(
            0, max(int(box.high.max()), OPEN), (self.obs_coords * self._shown_attrs,), np.int64
        )
        if self.action_mask == "default":
            self.observation_space = box
        else:
            self.observation_space = gym.spaces.Dict(
                {"observation": box, "mask": self.observation_space["mask"]}
            )

    # ------------------------------------------------------------------ instance
    def _reset(self):
        super()._reset()
        vs, ys = self.vessel_state, self.yard_state
        slots = np.where(vs[:, BAY] % 2 == 1)[0]
        self._stack_of_slot = np.full(len(vs), -1)
        _, stack = np.unique(vs[slots][:, [BAY, ROW]], axis=0, return_inverse=True)
        self._stack_of_slot[slots] = stack.reshape(-1)
        self.n_vessel_stacks = int(stack.max()) + 1
        self.stack_size = np.full(self.n_vessel_stacks, OPEN)

        present = np.where(ys[:, OCC] == 1)[0]
        demand = np.bincount(vs[slots, GRP], minlength=self.group_num)
        if not np.array_equal(demand, np.bincount(ys[present, GRP], minlength=self.group_num)):
            raise ValueError("container_sizes needs exactly one container per vessel slot in every group")

        rng = np.random.RandomState(self.seed + 7919)
        n_forty = int(round(self.forty_fraction * self.n_vessel_stacks))
        forty = rng.permutation(self.n_vessel_stacks)[:n_forty]
        in_forty = slots[np.isin(self._stack_of_slot[slots], forty)]
        for g in range(self.group_num):
            members = present[ys[present, GRP] == g]
            ys[rng.permutation(members)[: int((vs[in_forty, GRP] == g).sum())], SIZE] = 1

    # ------------------------------------------------------------------ size rule
    def allowed_sizes(self) -> set:
        """Sizes that may go into the current vessel slot."""
        slot = self.current_vessel_slot
        size = int(self.stack_size[self._stack_of_slot[slot]])
        if size != OPEN:
            return {size}
        ys, g = self.yard_state, self.vessel_state[slot, GRP]
        present = ys[:, OCC] == 1
        sizes = {int(s) for s in np.unique(ys[present & (ys[:, GRP] == g), SIZE])}
        if not self.size_lookahead or len(sizes) < 2:
            return sizes
        left40 = np.bincount(ys[present & (ys[:, SIZE] == 1), GRP], minlength=self.group_num)
        free = np.where((self._stack_of_slot >= 0) & (self.vessel_state[:, OCC] == 0))[0]
        need = np.zeros((self.n_vessel_stacks, self.group_num), dtype=int)
        np.add.at(need, (self._stack_of_slot[free], self.vessel_state[free, GRP]), 1)
        need[self._stack_of_slot[slot], g] -= 1
        out = set()
        for s in sizes:
            stack_size, left = self.stack_size.copy(), left40.copy()
            stack_size[self._stack_of_slot[slot]] = s
            left[g] -= s
            if completable(stack_size, left, need):
                out.add(s)
        return out

    def _get_valid_yard_actions(self) -> np.ndarray:
        valid = super()._get_valid_yard_actions()
        if self.current_vessel_slot is None or len(valid) == 0:
            return valid
        return valid[np.isin(self.yard_state[valid, SIZE], list(self.allowed_sizes()))] 

    # ------------------------------------------------------------------ transition
    def _process_shifters(self, action, vessel_slot):
        # the base class slides occupancy and group down by one tier; do the same with the size
        column = [action] + sorted(
            self._get_shifters(action), key=lambda i: self.yard_state[i, StateIds.TIER.value]
        )
        sizes = self.yard_state[column, SIZE].copy()
        shifters = super()._process_shifters(action, vessel_slot)
        self.yard_state[column, SIZE] = np.append(sizes[1:], 0)
        self.vessel_state[vessel_slot, SIZE] = sizes[0]
        self.stack_size[self._stack_of_slot[vessel_slot]] = sizes[0]
        return shifters

    def step(self, action):
        before = self.vessel_slots_filled
        obs, reward, terminated, truncated, info = super().step(action)
        moved = self.vessel_slots_filled > before
        if moved and not terminated and len(info["yard_mask"]) == 0:  # only without look-ahead
            reward, terminated = reward - DEAD_END_PENALTY, True
            info["size_dead_end"] = True
        return obs, reward, terminated, truncated, info

    def _create_observation(self):
        yard, target = self.yard_state.copy(), np.zeros(self.num_slot_attrs, dtype=int)
        if self.current_vessel_slot is not None:
            size = self.stack_size[self._stack_of_slot[self.current_vessel_slot]]
            target = self.vessel_state[self.current_vessel_slot].copy()
            target[SIZE] = size
            yard[:, SIZE_MATCH] = (yard[:, OCC] == 1) & ((size == OPEN) | (yard[:, SIZE] == size))
        state = np.concatenate((self.vessel_state, yard, target[None]))[:, : self._shown_attrs].flatten()
        if self.action_mask == "default":
            return state
        return {"observation": state, "mask": np.array(self.action_masks())}


def make_stowage_env(config: Dict) -> StowageEnv:
    """Select the opt-in cargo or size rules, keeping the original environment by default."""
    if config.get("cargo") is not None:
        from .stowage_cargo import CargoStowageEnv

        return CargoStowageEnv(config)
    return (SizedStowageEnv if config.get("container_sizes") else StowageEnv)(config)
