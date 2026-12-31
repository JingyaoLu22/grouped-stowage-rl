"""Masked (double) DQN on the iterative group-assignment MDP ("ISQ"-style).

Bellman target for a stored decision step (s, a, r, d, done, s'):

    y = r + d * (1 - done) * Q_target(s', argmax_{a' in M(s')} Q_online(s', a'))

* s' is the next *stage* of the same group for internal steps (head j+1),
  the first stage of the next group after a commit (head 0), or terminal.
  The head is selected from `s'["stage"]`, so cascading is automatic.
* M(s') is the mask stored with s' (never the mask of s).
* d is supplied by the environment: 1 inside a group and gamma**n at a commit
  for discount_mode="per_assignment" (see `group_env.py`).

Paper correspondence (Song et al., IJCAI 2019): Q_k for stage k bootstraps to
Q_{k+1}; the last stage bootstraps to Q_0 of the next real state with the real
discount, and intermediate stages use discount 1 (authors' code,
selectmdp/agents/q_network/q_network.py; the paper's footnote says gamma=0,
which would make every intermediate target zero).
"""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import make_seed_sampler, seed_list
from .evaluation import run_group_policy
from .group_env import GroupAssignmentEnv
from .nets import GroupNet, psharing_levels, to_torch
from .replay import StageReplay


@torch.no_grad()
def td_target(
    online: GroupNet,
    target: GroupNet,
    next_obs: Dict[str, torch.Tensor],
    reward: torch.Tensor,
    discount: torch.Tensor,
    done: torch.Tensor,
    double: bool = True,
) -> torch.Tensor:
    """y = r + d (1-done) Q_target(s', a*), a* = argmax over the mask stored with s' (stage head from s')."""
    q_next_t, _ = target(next_obs)
    a_star = (online(next_obs)[0] if double else q_next_t).argmax(dim=1, keepdim=True)
    q_next = q_next_t.gather(1, a_star).squeeze(1)
    not_done = 1.0 - done
    q_next = torch.where(not_done > 0, q_next, torch.zeros_like(q_next))  # terminal s' has an empty mask
    return reward + discount * not_done * q_next


@dataclass
class DQNConfig:
    total_assignments: int = 50_000  # internal selections == container assignments constructed
    buffer_size: int = 50_000
    batch_size: int = 64
    lr: float = 3e-4
    learning_starts: int = 1_000
    train_freq: int = 4  # SB3 DQN default
    gradient_steps: int = 1
    target_update_interval: int = 1_000  # gradient steps
    tau: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.3
    double_dqn: bool = True
    reward_scale: float = 0.1  # positive scaling, policy invariant
    max_grad_norm: float = 10.0
    psharing_ratio: float = 0.5  # fraction of training after which every stage has its own head
    psharing_copy_optimizer_state: bool = True
    eval_every: int = 5_000
    seed: int = 0
    device: str = "cpu"


class GroupDQN:
    def __init__(
        self,
        env: GroupAssignmentEnv,
        net_kwargs: Dict,
        cfg: DQNConfig,
        instances: Dict,
        out_dir: Optional[str],
    ):
        self.env, self.cfg, self.out_dir = env, cfg, out_dir
        if env.cfg.token_scope == "group" and env.cfg.max_tokens is None:
            raise ValueError(
                "token_scope=group needs group_env.max_tokens for batched training "
                "(fixed padded token count, e.g. 64 for S2 or 1024 for 10k containers with K=16)"
            )
        # separate env for evaluation: never disturbs the training episode, keeps latency stats apart
        self.eval_env = type(env)(env.env_config, env.cfg, env.pair_allowed)
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.net = GroupNet(
            env.cfg.group_size, sizes=env.size_features, cargo=env.cargo_features, **net_kwargs
        ).to(self.device)
        self.target = copy.deepcopy(self.net)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.train_seed = make_seed_sampler(instances["train"], self.rng)
        self.eval_seeds = seed_list(instances["eval"])
        self.counters = {"decision_steps": 0, "physical_assignments": 0, "episodes": 0, "gradient_steps": 0}
        self.timers = {"act": 0.0, "env": 0.0, "train": 0.0, "eval": 0.0}
        self.psharing_events: List[Dict] = []
        self.buffer: Optional[StageReplay] = None

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def _greedy_token(self, obs: Dict[str, np.ndarray]) -> int:
        batch = {k: np.asarray(v)[None] for k, v in obs.items()}
        q, _ = self.net(to_torch(batch, self.device))
        return int(q[0].argmax().item())

    def greedy_action(self, obs: Dict[str, np.ndarray]) -> int:
        """Container id chosen greedily (token index mapped through obs['cont_ids'])."""
        return int(obs["cont_ids"][self._greedy_token(obs)])

    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.counters["decision_steps"] / max(1.0, c.eps_fraction * c.total_assignments))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def _act(self, obs) -> int:
        """Token index (epsilon-greedy); the replay buffer stores token indices."""
        if self.rng.random() < self.epsilon():
            return int(self.rng.choice(np.flatnonzero(obs["mask"])))
        return self._greedy_token(obs)

    # ------------------------------------------------------------------ progressive sharing
    def _update_psharing(self):
        if self.net.stage_conditioning != "psharing":
            return
        L = psharing_levels(self.env.cfg.group_size)
        if L == 0:
            return
        progress = self.counters["decision_steps"] / max(1, self.cfg.total_assignments)
        level = min(int(np.floor(L * progress / self.cfg.psharing_ratio)), L)
        if level <= self.net.psharing_level:
            return
        copies = self.net.set_psharing_level(level)
        self.target.set_psharing_level(level)
        if self.cfg.psharing_copy_optimizer_state:
            for new, parent in copies:
                for p_new, p_par in zip(
                    self.net.heads[new].parameters(), self.net.heads[parent].parameters()
                ):
                    st = self.opt.state.get(p_par)
                    if st:
                        self.opt.state[p_new] = {
                            k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()
                        }
        self.psharing_events.append(
            {
                "decision_steps": self.counters["decision_steps"],
                "level": level,
                "copies": copies,
                "parameter_sets": self.net.n_parameter_sets(),
            }
        )

    # ------------------------------------------------------------------ learning
    def _train_step(self) -> float:
        obs, act, rew, disc, done, nobs = self.buffer.sample(self.cfg.batch_size, self.rng)
        o, no = to_torch(obs, self.device), to_torch(nobs, self.device)
        a = torch.as_tensor(act, device=self.device)
        r = torch.as_tensor(rew, device=self.device)
        d = torch.as_tensor(disc, device=self.device)
        dn = torch.as_tensor(done, device=self.device, dtype=torch.float32)
        y = td_target(self.net, self.target, no, r, d, dn, self.cfg.double_dqn)
        q, _ = self.net(o)
        q_a = q.gather(1, a[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q_a, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        self.opt.step()
        self.counters["gradient_steps"] += 1
        if self.counters["gradient_steps"] % self.cfg.target_update_interval == 0 or self.cfg.tau < 1.0:
            with torch.no_grad():
                for p_t, p in zip(self.target.parameters(), self.net.parameters()):
                    p_t.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)
                self.target.stage_to_head.copy_(self.net.stage_to_head)
        return float(loss.item())

    # ------------------------------------------------------------------ main loop
    def evaluate(self) -> Dict:
        t0 = time.perf_counter()
        self.net.eval()
        res = run_group_policy(self.eval_env, self.greedy_action, self.eval_seeds)
        self.net.train()
        self.timers["eval"] += time.perf_counter() - t0
        return res

    def learn(self) -> Dict:
        c = self.cfg
        log_eval, log_ep = [], []
        obs = self.env.reset(self.train_seed())
        self.buffer = StageReplay(c.buffer_size, obs)
        t_start = time.perf_counter()
        losses: List[float] = []
        next_eval = 0
        while self.counters["decision_steps"] < c.total_assignments:
            if self.counters["decision_steps"] >= next_eval:
                ev = self.evaluate()
                row = self._eval_row(ev, time.perf_counter() - t_start, losses)
                log_eval.append(row)
                self._log_print(row)
                next_eval += c.eval_every
            t0 = time.perf_counter()
            a = self._act(obs)
            self.timers["act"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            res = self.env.step(int(obs["cont_ids"][a]))
            self.timers["env"] += time.perf_counter() - t0
            self.buffer.add(obs, a, res.reward * c.reward_scale, res.discount, res.done)
            self.counters["decision_steps"] += 1
            if res.info.get("committed"):
                self.counters["physical_assignments"] += res.info["group_size"]
            if (
                self.counters["decision_steps"] >= c.learning_starts
                and self.counters["decision_steps"] % c.train_freq == 0
            ):
                t0 = time.perf_counter()
                for _ in range(c.gradient_steps):
                    losses.append(self._train_step())
                self.timers["train"] += time.perf_counter() - t0
            self._update_psharing()
            if res.done:
                self.counters["episodes"] += 1
                log_ep.append(
                    {
                        **self.counters,
                        "shifters": int(self.env.base.total_shifters),
                        "completed": int(not self.env.dead_end),
                        "epsilon": self.epsilon(),
                    }
                )
                obs = self.env.reset(self.train_seed())
            else:
                obs = res.obs
        ev = self.evaluate()
        row = self._eval_row(ev, time.perf_counter() - t_start, losses)
        log_eval.append(row)
        self._log_print(row)
        summary = {
            "counters": dict(self.counters),
            "timers_s": dict(self.timers),
            "wall_time_s": time.perf_counter() - t_start,
            "parameters": self.net.parameter_counts(),
            "psharing_events": self.psharing_events,
            "env_stats": dict(self.env.stats),
            "eval_env_stats": dict(self.eval_env.stats),
            "final_eval": {k: v for k, v in ev.items() if k != "rows"},
            "final_eval_rows": ev["rows"],
            "replay_bytes": int(sum(v.nbytes for v in self.buffer.obs.values())),
        }
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            _write_csv(os.path.join(self.out_dir, "eval.csv"), log_eval)
            _write_csv(os.path.join(self.out_dir, "train_episodes.csv"), log_ep)
            with open(os.path.join(self.out_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2, default=str)
            self.save(os.path.join(self.out_dir, "model.pt"))
        return summary

    def _eval_row(self, ev: Dict, wall: float, losses: List[float]) -> Dict:
        s = ev["shifters"]
        return {
            **self.counters,
            "wall_time_s": round(wall, 3),
            "epsilon": round(self.epsilon(), 4),
            "loss": float(np.mean(losses[-200:])) if losses else float("nan"),
            "eval_mean_shifters": s.get("mean"),
            "eval_std_shifters": s.get("std"),
            "eval_median_shifters": s.get("median"),
            "eval_ci95_low": s.get("ci95_low"),
            "eval_ci95_high": s.get("ci95_high"),
            "eval_completion": ev["completion_rate"],
            "parameter_sets": self.net.n_parameter_sets(),
        }

    @staticmethod
    def _log_print(row: Dict):
        print(
            f"[dqn] steps={row['decision_steps']:>7} phys={row['physical_assignments']:>7} ep={row['episodes']:>5} "
            f"eps={row['epsilon']:.3f} loss={row['loss']:.4f} eval_shifters={row['eval_mean_shifters']:.2f} "
            f"(ci {row['eval_ci95_low']:.2f}-{row['eval_ci95_high']:.2f}) done={row['eval_completion']:.2f} "
            f"wall={row['wall_time_s']:.0f}s",
            flush=True,
        )

    def save(self, path: str):
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "psharing_level": self.net.psharing_level,
                "dqn_config": asdict(self.cfg),
            },
            path,
        )


def _write_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
