"""Point-to-point policies with per-episode reseeding and held-out evaluation."""

from __future__ import annotations

import time
from typing import Callable, Dict, List

import gymnasium as gym
import numpy as np
from envs.stowage_gym import StowageEnv
from envs.stowage_size import make_stowage_env
from stable_baselines3.common.callbacks import BaseCallback

from .evaluation import summarize


def algo_registry() -> Dict[str, type]:
    from spge import NAME_TO_ALGO

    return NAME_TO_ALGO.copy()


class ReseedOnReset(gym.Wrapper):
    def __init__(self, env: StowageEnv, sampler: Callable[[], int]):
        super().__init__(env)
        self.sampler = sampler

    def reset(self, **kwargs):
        # SB3 supplies the algorithm seed on the first reset. Use the same
        # sampled instance seed for legacy envs and those honoring Gym's seed.
        self.env.unwrapped.seed = kwargs["seed"] = int(self.sampler())
        return self.env.reset(**kwargs)

    def action_masks(self):
        return self.env.unwrapped.action_masks()


def evaluate_sb3(model, env_config: Dict, seeds: List[int]) -> Dict:
    rows = []
    for s in seeds:
        env = make_stowage_env(dict(env_config, seed=int(s)))
        obs, _ = env.reset()
        t0, steps, info, terminated = time.perf_counter(), 0, {"total_shifters": 0}, False
        while not terminated:
            mask = np.asarray(env.action_masks(), dtype=bool)
            if not mask.any():
                break
            a, _ = model.predict(obs, deterministic=True, action_masks=mask[None])
            obs, _, terminated, truncated, info = env.step(int(np.asarray(a).reshape(-1)[0]))
            steps += 1
            if (
                truncated or steps > 10 * env.total_vessel_slots
            ):  # invalid actions would loop forever (-100 penalty, no progress)
                break
        rows.append(
            {
                "seed": int(s),
                "shifters": int(info.get("total_shifters", 0)),
                "completed": int(env.current_vessel_slot is None),
                "steps": steps,
                "end_to_end_s": time.perf_counter() - t0,
            }
        )
        env.close()
    return {
        "rows": rows,
        "shifters": summarize([r["shifters"] for r in rows]),
        "completion_rate": float(np.mean([r["completed"] for r in rows])),
    }


class EvalOnSeeds(BaseCallback):
    def __init__(self, env_config: Dict, seeds: List[int], eval_every: int, log: List[Dict]):
        super().__init__()
        self.env_config, self.seeds, self.eval_every, self.log = env_config, seeds, eval_every, log
        self.t_start = time.perf_counter()
        self.next_eval = 0
        self.eval_time = 0.0

    def _do_eval(self):
        t0 = time.perf_counter()
        ev = evaluate_sb3(self.model, self.env_config, self.seeds)
        self.eval_time += time.perf_counter() - t0
        s = ev["shifters"]
        row = {
            "physical_assignments": int(self.num_timesteps),
            "decision_steps": int(self.num_timesteps),
            "wall_time_s": round(time.perf_counter() - self.t_start - self.eval_time, 3),
            "eval_mean_shifters": s["mean"],
            "eval_std_shifters": s["std"],
            "eval_median_shifters": s["median"],
            "eval_ci95_low": s["ci95_low"],
            "eval_ci95_high": s["ci95_high"],
            "eval_completion": ev["completion_rate"],
        }
        self.log.append(row)
        print(
            f"[sb3] steps={row['physical_assignments']:>7} eval_shifters={s['mean']:.2f} "
            f"(ci {s['ci95_low']:.2f}-{s['ci95_high']:.2f}) done={ev['completion_rate']:.2f}",
            flush=True,
        )
        return ev

    def _on_training_start(self):
        self._do_eval()
        self.next_eval = self.eval_every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._do_eval()
            self.next_eval += self.eval_every
        return True
