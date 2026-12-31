"""Heuristic baselines and an executor that scores any plan with `StowageEnv` itself.

* `yunqi_greedy_action` is a verbatim port of `StowageEnv.heuristic_best_action`
  from commit a414b95 ("Add heuristic best choice function", branch
  `origin/heuristic`, author Yunqi). That branch was never merged into `main`,
  so the logic is reproduced here as a function instead of editing the env.
* `greedy_unblock_plan` is a NEW heuristic added for this study (not in the
  original repository): minimum immediate shifters, ties broken towards
  unblocking the most urgently demanded container below.

Every reported shifter count comes from `info["total_shifters"]` of the real
environment (see `execute_plan`), never from the internal yard model.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from envs.stowage_gym import StowageEnv
from envs.stowage_size import OPEN

from .instance import BAY, GRP, OCC, ROW, TIER, SizeState, StowageInstance, YardModel


# --------------------------------------------------------------------------- existing heuristic (port)
def _count_remaining_group_by_tier(
    env: StowageEnv, group: int, exclude_idx: Optional[int] = None
) -> Dict[int, int]:
    occupied_mask = env.yard_state[:, OCC] == 1
    group_mask = env.yard_state[:, GRP] == group
    indices = np.where(occupied_mask & group_mask)[0]
    if exclude_idx is not None:
        indices = indices[indices != exclude_idx]
    tier_counts: Dict[int, int] = {}
    for idx in indices:
        tier = int(env.yard_state[idx, TIER])
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    return tier_counts


def yunqi_greedy_action(env: StowageEnv, lookahead: int = 0) -> Optional[int]:
    """Port of `heuristic_best_action` (a414b95). Returns a yard index or None."""
    if env.current_vessel_slot is None:
        return None
    valid_actions = env._get_valid_yard_actions()
    if len(valid_actions) == 0:
        return None
    best_action, best_score = None, None
    target_group = env.vessel_state[env.current_vessel_slot, GRP]
    for action in valid_actions:
        shifters = len(env._get_shifters(action))
        tier = env.yard_state[action, TIER]
        bay = env.yard_state[action, BAY]
        row = env.yard_state[action, ROW]
        penalty = 0
        if lookahead > 0:
            remaining_same_group = _count_remaining_group_by_tier(env, target_group, exclude_idx=action)
            shallow_supply = sum(1 for t in range(1, tier + 1) for _ in range(remaining_same_group.get(t, 0)))
            penalty = max(0, lookahead - shallow_supply)
        score_tuple = (shifters + penalty, shifters, tier, bay, row)
        if best_score is None or score_tuple < best_score:
            best_score, best_action = score_tuple, action
    return int(best_action)


def run_env_policy(env: StowageEnv, policy: Callable[[StowageEnv], Optional[int]]) -> Dict:
    """Run a yard-index policy on an already reset env until termination."""
    steps, total_reward, latency = 0, 0.0, 0.0
    info: Dict = {"total_shifters": 0}
    terminated = env.current_vessel_slot is None
    while not terminated:
        t0 = time.perf_counter()
        a = policy(env)
        latency += time.perf_counter() - t0
        if a is None:
            break
        _, r, terminated, _, info = env.step(a)
        total_reward += r
        steps += 1
    return {
        "total_shifters": int(info.get("total_shifters", 0)),
        "total_reward": float(total_reward),
        "steps": steps,
        "completed": env.current_vessel_slot is None,
        "decision_time_s": latency,
    }


# --------------------------------------------------------------------------- plan execution
def execute_plan(
    env: StowageEnv, inst: StowageInstance, plan: Sequence[int], override_slots: bool = False
) -> Dict:
    """Execute a container-id plan through `StowageEnv.step` and return env-counted shifters.

    `override_slots=True` sets `env.current_vessel_slot` from `inst.slot_sequence`
    before each step (needed for sequencers other than the env's own). With
    `False` the env's internal sequencer must agree with the planned sequence.
    """
    if len(plan) != inst.horizon:
        raise ValueError(f"plan length {len(plan)} != horizon {inst.horizon}")
    yard = YardModel(inst)
    info: Dict = {"total_shifters": 0}
    for t, c in enumerate(plan):
        slot = inst.slot_sequence[t]
        if override_slots:
            env.current_vessel_slot = slot
        elif env.current_vessel_slot != slot:
            raise RuntimeError(f"env sequencer chose slot {env.current_vessel_slot}, plan expects {slot}")
        a = yard.yard_index(int(c))
        valid = env._get_valid_yard_actions()
        if a not in set(int(v) for v in valid):
            raise RuntimeError(f"plan step {t}: container {c} (yard idx {a}) infeasible for slot {slot}")
        predicted = yard.retrieve(int(c))
        _, _, _, _, info = env.step(a)
        if info["shifters"] != predicted:
            raise RuntimeError(f"yard model predicted {predicted} shifters, env counted {info['shifters']}")
    return {"total_shifters": int(info["total_shifters"]), "steps": len(plan), "completed": True}


# --------------------------------------------------------------------------- plan-level heuristics
def _candidates(inst: StowageInstance, yard: YardModel, sizes: Optional[SizeState], t: int) -> np.ndarray:
    ok = yard.present & (inst.group == inst.slot_group[t])
    if sizes is not None:
        ok &= np.isin(inst.size, sizes.allowed(t))
    return np.where(ok)[0]


def random_plan(inst: StowageInstance, rng: np.random.Generator) -> List[int]:
    yard = YardModel(inst)
    sizes = SizeState(inst) if inst.size is not None else None
    plan = []
    for t in range(inst.horizon):
        c = int(rng.choice(_candidates(inst, yard, sizes, t)))
        yard.retrieve(c)
        if sizes is not None:
            sizes.place(t, int(inst.size[c]))
        plan.append(c)
    return plan


def greedy_unblock_plan(inst: StowageInstance) -> List[int]:
    """NEW heuristic: min immediate shifters; tie-break by urgency of what lies below."""
    yard = YardModel(inst)
    sizes = SizeState(inst) if inst.size is not None else None
    dem = inst.demand_positions()
    plan = []
    for t in range(inst.horizon):
        cand = _candidates(inst, yard, sizes, t)

        def next_demand(b: int) -> int:
            d = dem.get(int(inst.group[b]), np.zeros(0, dtype=np.int64))
            if sizes is not None:  # only slots whose vessel stack can still take this size
                d = d[np.isin(sizes.slot_size(d), (OPEN, inst.size[b]))]
            k = np.searchsorted(d, t + 1)
            return int(d[k]) if k < len(d) else 10**9

        best = None
        for c in cand:
            st = yard.stacks[inst.stack[c]]
            below = st[: yard.level[c]]
            urgency = min((next_demand(b) for b in below), default=10**9)
            key = (yard.n_above(int(c)), urgency, int(yard.level[c]), int(c))
            if best is None or key < best[0]:
                best = (key, int(c))
        yard.retrieve(best[1])
        if sizes is not None:
            sizes.place(t, int(inst.size[best[1]]))
        plan.append(best[1])
    return plan
