"""Shared evaluation: per-instance results, distribution summaries, latency breakdown."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .group_env import GroupAssignmentEnv


def summarize(values: List[float], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean, std, quantiles and a bootstrap 95% CI of the mean."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boots = (
        rng.choice(v, size=(n_boot, v.size), replace=True).mean(axis=1) if v.size > 1 else np.array([v[0]])
    )
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "min": float(v.min()),
        "q25": float(np.quantile(v, 0.25)),
        "median": float(np.median(v)),
        "q75": float(np.quantile(v, 0.75)),
        "max": float(v.max()),
        "ci95_low": float(np.quantile(boots, 0.025)),
        "ci95_high": float(np.quantile(boots, 0.975)),
    }


def run_group_policy(
    env: GroupAssignmentEnv,
    act: Callable[[Dict[str, np.ndarray]], int],
    seeds: List[int],
    reference: Optional[Dict[int, float]] = None,
) -> Dict:
    """Greedy rollouts of `act` on each instance seed; shifters are counted by StowageEnv."""
    rows = []
    for s in seeds:
        before = dict(env.stats)
        obs = env.reset(s)
        t_dec, n_dec, group_times, t_group = 0.0, 0, [], 0.0
        t_ep = time.perf_counter()
        done = obs is None
        while not done:
            t0 = time.perf_counter()
            a = act(obs)
            dt = time.perf_counter() - t0
            t_dec += dt
            t_group += dt
            n_dec += 1
            res = env.step(a)
            if res.info.get("committed"):
                group_times.append(t_group)
                t_group = 0.0
            done = res.done
            obs = res.obs
        wall = time.perf_counter() - t_ep
        delta = {k: env.stats[k] - before.get(k, 0.0) for k in env.stats}
        row = {
            "seed": int(s),
            "shifters": int(env.base.total_shifters),
            "completed": int(env.pos == env.inst.horizon and not env.dead_end),
            "dead_end": int(env.dead_end),
            "assignments": int(env.pos),
            "horizon": int(env.inst.horizon),
            "end_to_end_s": wall,
            "policy_time_s": t_dec,
            "mean_group_decision_s": float(np.mean(group_times)) if group_times else 0.0,
            "feature_time_s": delta["feature_time"],
            "mask_time_s": delta["mask_time"],
            "feasibility_time_s": delta["feasibility_time"],
            "commit_time_s": delta["commit_time"],
            "verify_time_s": delta["verify_time"],
            "sequence_time_s": delta["sequence_time"],
            "pruned_candidates": int(delta["pruned_candidates"]),
            "feasible_candidates": int(delta["feasible_candidates"]),
        }
        if reference is not None and s in reference:
            row["reference"] = reference[s]
            row["gap"] = row["shifters"] - reference[s]
        rows.append(row)
    return {
        "rows": rows,
        "shifters": summarize([r["shifters"] for r in rows]),
        "completion_rate": float(np.mean([r["completed"] for r in rows])) if rows else 0.0,
        "end_to_end_s": summarize([r["end_to_end_s"] for r in rows]),
    }
