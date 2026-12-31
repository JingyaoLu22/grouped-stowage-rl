"""Deterministic evaluation: a = f(phi_w(s), s), no perturbation. Relocations are counted by `StowageEnv`."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from group_assign.evaluation import summarize
from group_assign.nets import to_torch

from .co_layer import SolverStats, check_action, solve_batch, solve_chain
from .group_state import SRLGroupEnv, size_rule, stack_group_obs


@torch.no_grad()
def greedy_action(
    actor: nn.Module, obs: Dict[str, np.ndarray], device, stats: Optional[SolverStats] = None
) -> np.ndarray:
    batch = stack_group_obs([obs])
    theta = actor(to_torch(batch, device)).cpu().numpy()
    if "chain" in obs:
        t0 = time.perf_counter()
        k = int(obs["slot_valid"].sum())
        action = np.full(len(obs["slot_valid"]), -1, dtype=np.int64)
        action[:k] = solve_chain(theta[0, :, :k], obs["compat"][:, :k], *obs["chain"])
        if stats is not None:
            stats.calls += 1
            stats.seconds += time.perf_counter() - t0
        return action
    return solve_batch(theta[:, None], batch["compat"], batch["slot_valid"], stats, size_rule(batch))[0, 0]


def run_srl_policy(
    env: SRLGroupEnv, actor: nn.Module, seeds: List[int], device=torch.device("cpu"), act=greedy_action
) -> Dict:
    rows = []
    for s in seeds:
        t_start = time.perf_counter()
        obs = env.reset(int(s))
        stats, t_policy, groups, feasible, done = SolverStats(), 0.0, 0, 0, obs is None
        t_ep = time.perf_counter()
        while not done:
            t0 = time.perf_counter()
            sel = act(actor, obs, device, stats)
            t_policy += time.perf_counter() - t0
            feasible += check_action(sel, obs["compat"], obs["slot_valid"], size_rule(obs))
            obs, _, _, done, _ = env.step_group(sel)  # raises on any illegal pick
            groups += 1
        rows.append(
            {
                "seed": int(s),
                "shifters": int(env.base.total_shifters),
                "completed": int(env.pos == env.inst.horizon and not env.dead_end),
                "feasible_actions": feasible / max(groups, 1),
                "groups": groups,
                "assignments": int(env.pos),
                "horizon": int(env.inst.horizon),
                "end_to_end_s": time.perf_counter() - t_ep,
                "with_reset_s": time.perf_counter() - t_start,
                "policy_time_s": t_policy,
                "mean_group_decision_s": t_policy / max(groups, 1),
                "co_time_s": stats.seconds,
            }
        )
    return {
        "rows": rows,
        "shifters": summarize([r["shifters"] for r in rows]),
        "completion_rate": float(np.mean([r["completed"] for r in rows])),
        "feasible_action_rate": float(np.mean([r["feasible_actions"] for r in rows])),
        "policy_time_s": float(np.mean([r["policy_time_s"] for r in rows])),
    }
