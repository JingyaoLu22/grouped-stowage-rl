"""Group-level view of `GroupAssignmentEnv`: one state = one group, one action = all K slots.

`GroupAssignmentEnv` is reused unchanged. A group action is executed as K ordinary
`env.step(container)` calls in slot order, so the legality check of every pick, the virtual
yard, the commit to `StowageEnv` and the relocation count are exactly those of the existing
method. Only the observation at the first stage of a group is built in full; at the later
stages of a group nothing is decided, so just the legality mask is computed.

Group observation = the existing stage-0 observation plus
    compat      [N, K] bool  container c may fill slot i (present, same class, optional hook)
    slot_valid  [K]    bool  False for padded slots of a smaller final group
With cargo the solver receives joint [A, K] (all A feasible assignments). A row
must leave a complete vessel loading possible. The compatibility matrix alone
does not encode this constraint. The neural networks never read the joint array.
Without cargo, with container sizes
    cont_size   [N]    int8  0 = 20ft, 1 = 40ft
    size_ok     [2^K]  bool  size_ok[b]: the slots may jointly take the sizes given by the bits of b
                             (bit i = slot i is 40ft) and the rest of the vessel can still be loaded;
                             compat is then True if some allowed b lets container c fill slot i
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from group_assign.group_env import GroupAssignmentEnv, GroupEnvConfig

from .co_layer import JointActions

OBS_KEYS = ("cont", "cont_meta", "slot", "slot_meta", "glob", "compat", "slot_valid")
SIZE_KEYS = ("cont_size", "size_ok")


class SRLGroupEnv(GroupAssignmentEnv):
    supports_cargo = True

    def __init__(self, env_config: Dict, cfg: GroupEnvConfig, pair_allowed=None):
        if cfg.token_scope != "all" or cfg.max_candidates is not None:
            raise ValueError("SRL needs token_scope='all' and no candidate pruning")
        super().__init__(env_config, cfg, pair_allowed)
        if self.sized and cfg.group_size > 12:
            raise ValueError("SRL with container sizes enumerates joint slot sizes; use group_size <= 12")
        self.chain = self.cargo and env_config["cargo"].get("mask") == "chain"
        self._inside_group = False

    def _start_group(self):
        super()._start_group()
        if self.cargo and not self.chain:
            self._plans = self.base.cargo_mask.joint_actions(self.pos, self.cfg.group_size)

    def _compute_mask(self):
        if not self.cargo:
            return super()._compute_mask()
        # A legal continuation must agree with the entire prefix, even if the
        # next box passes every single-slot constraint on its own.
        mask = np.zeros(self.n_containers, dtype=bool)
        if self.chain:
            state = self.base.cargo_mask
            for i, c in enumerate(self.selected):
                state = state.branch(self.pos + i, c)
            mask[state.allowed(self.current_position)] = True
        else:
            plans = self._plans
            if self.stage:
                plans = plans[(plans[:, : self.stage] == self.selected).all(axis=1)]
            mask[plans[:, self.stage]] = True
        self.stats["feasible_candidates"] += int(mask.sum())
        return mask

    def observe(self):
        if self._inside_group and self.stage > 0:
            return {"mask": self.legal_mask()}
        return self._group_obs(super().observe())

    def _group_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        N, K = self.inst.n_containers, self.cfg.group_size
        compat = np.zeros((N, K), dtype=bool)
        if not self.cargo:
            for i, p in enumerate(self.group_positions):
                compat[:, i] = self._base_mask(p, self.virtual)
        valid = np.zeros(K, dtype=bool)
        valid[: len(self.group_positions)] = True
        out = {k: v for k, v in obs.items() if k not in ("stage", "cont_ids")}
        if self.chain:
            # Inference only. Every edge individually admits a continuation,
            # while the solver must still check simultaneous choices.
            out["chain"] = (self.base.cargo_mask, self.pos)
            for i, p in enumerate(self.group_positions):
                compat[self.base.cargo_mask.allowed(p), i] = True
        elif self.cargo:
            # compat is only the projection used by the actor. The optimization
            # layer must still choose a complete tuple from this exact set.
            out["joint"] = self._plans
            for i in range(len(self.group_positions)):
                compat[self._plans[:, i], i] = True
        elif self.sized:
            patterns = np.array(self.virtual_sizes.patterns(self.group_positions))
            size_ok = np.zeros(2**K, dtype=bool)
            size_ok[patterns @ (1 << np.arange(patterns.shape[1]))] = True
            out["cont_size"], out["size_ok"] = self.inst.size.astype(np.int8), size_ok
            for i in range(patterns.shape[1]):
                compat[:, i] &= np.isin(self.inst.size, patterns[:, i])
        out["compat"], out["slot_valid"] = compat, valid
        return out

    def step_group(self, sel: np.ndarray) -> Tuple[Optional[Dict], float, float, bool, Dict]:
        """Execute a whole group in slot order. Raises ValueError if any pick is illegal."""
        n = len(self.group_positions)
        picks = [int(c) for c in sel[:n]]
        if len(picks) != n or min(picks) < 0 or np.any(np.asarray(sel[n:]) != -1):
            raise ValueError(f"group action {sel} does not match a group of {n} slots")
        if self.stage != 0:
            raise RuntimeError("step_group must start at the first slot of a group")
        if self.chain:
            state = self.base.cargo_mask
            for t, c in zip(self.group_positions, picks):
                if c not in state.allowed(t):
                    raise ValueError("Joint cargo assignment leaves no feasible continuation")
                state = state.branch(t, c)
        elif self.cargo and not np.any((self._plans[:, :n] == picks).all(axis=1)):
            raise ValueError("Joint cargo assignment leaves no feasible continuation")
        reward, discount = 0.0, 1.0
        self._inside_group = True
        try:
            for c in picks:
                res = self.step(c)  # checks legality against the env mask of this stage
                reward += discount * res.reward
                discount *= res.discount
                if res.done and not res.info.get("committed"):
                    break
        finally:
            self._inside_group = False
        info = dict(res.info, n_assignments=n)
        return res.obs, float(reward), float(discount), bool(res.done), info


class CargoStageEnv(SRLGroupEnv):
    """The same cargo simulator decided slot by slot, for the group DQN (ISQ).

    Every stage gets a full observation. Its mask keeps the boxes that agree with the prefix chosen so
    far and leave a complete loading possible, so ISQ and SRL choose from the same group actions.
    """

    def observe(self):
        return GroupAssignmentEnv.observe(self)


def stack_group_obs(obs_list: List[Dict]) -> Dict[str, np.ndarray]:
    batch = {}
    for k in obs_keys(obs_list[0]):
        if k == "joint":
            batch[k] = [o[k] for o in obs_list]  # variable number of feasible tuples per state
        else:
            batch[k] = np.stack([o[k] for o in obs_list])
    return batch


def obs_keys(obs: Dict) -> Tuple[str, ...]:
    if "joint" in obs:
        return OBS_KEYS + ("joint",)
    return OBS_KEYS + (SIZE_KEYS if "size_ok" in obs else ())


def size_rule(obs: Dict) -> Optional[Tuple[np.ndarray, np.ndarray] | JointActions]:
    """Joint cargo actions subsume the size rule and encode coupled constraints."""
    if "joint" in obs:
        return JointActions(obs["joint"])
    return (obs["cont_size"], obs["size_ok"]) if "size_ok" in obs else None


def group_relocations(cont_meta: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Relocations caused by executing actions in slot order, without stepping the simulator.

    cont_meta [B, N, 3], sel [B, M, K] -> [B, M]. For every picked container this counts the
    containers above it in its stack that were not picked for an earlier slot of the same group.
    Used by tests and diagnostics and by the optional critic setting `known_reward`; never by
    the CO-layer.
    """
    B, N, _ = cont_meta.shape
    K = sel.shape[-1]
    stack, level = cont_meta[..., 0].astype(int), cont_meta[..., 1].astype(int)
    height = np.zeros((B, int(stack.max()) + 1), dtype=int)
    b, c = np.nonzero(level >= 0)
    np.add.at(height, (b, stack[b, c]), 1)
    above_all = np.take_along_axis(height, stack, axis=1) - level - 1
    valid = sel >= 0
    s = np.where(valid, sel, 0)
    bi = np.arange(B)[:, None, None]
    st, lv, above = stack[bi, s], level[bi, s], above_all[bi, s]
    earlier = np.tril(np.ones((K, K), dtype=bool), -1)  # [i, j]: slot j is filled before slot i
    freed = (st[..., :, None] == st[..., None, :]) & (lv[..., None, :] > lv[..., :, None])
    freed &= earlier & valid[..., None, :] & valid[..., :, None]
    return np.where(valid, above - freed.sum(-1), 0).sum(-1)
