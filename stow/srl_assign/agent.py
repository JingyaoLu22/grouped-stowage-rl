"""SRL training loop for group assignment (Algorithm 1 of the paper, adapted).

Per update, on one replay batch of group transitions (s, a, r, disc, s'):
    critic  y = r + disc * Q_target(s', f(phi_w(s'), s'))   next action unperturbed, current actor
            one gradient step on the Huber loss of every critic against its own target
    actor   theta = phi_w(s); candidates a_0 = f(theta), a_j = f(theta + sigma_b Z_j)
            a_hat = sum_j softmax(Q(s, a_j) / tau) a_j
            gradient E_Z[f(theta + eps Z)] - a_hat with a fresh, independent perturbation
Interaction: a = f(theta + sigma_f Z). Order critic -> actor follows the reference DVSP script.

Differences to the paper's setup are listed in the research report (batch size, gradient-norm
clipping instead of element-wise clipping at 1e-3, update interval of the target critic).
The budget is counted in primitive container assignments, as for the existing algorithms, so
runs with different K consume the same number of simulator steps.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from envs.stowage_size import uses_size_features
from group_assign.config import make_seed_sampler, seed_list
from group_assign.group_env import cargo_level
from group_assign.nets import to_torch

from . import fenchel_young as fy
from .co_layer import SolverStats, solve_batch
from .evaluation import greedy_action, run_srl_policy
from .group_state import SRLGroupEnv, group_relocations, size_rule, stack_group_obs
from .nets import make_actor, make_critics, n_params
from .replay import GroupReplay


@dataclass
class SRLConfig:
    total_assignments: int = 100_000
    buffer_size: int = 50_000  # group transitions
    batch_size: int = 32
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_final_factor: float = 1.0  # linear decay of both learning rates to this fraction
    learning_starts: int = 1_000  # primitive assignments collected before the first update
    critic_only: int = 1_000  # further assignments during which only the critic is trained
    updates_per_assignment: float = 0.25  # same update-to-data ratio as the existing group DQN
    # the three perturbations (std), linearly annealed where a pair is given
    sigma_f: List[float] = field(default_factory=lambda: [1.0, 0.25])
    sigma_b: List[float] = field(default_factory=lambda: [1.0, 0.5])
    eps: float = 1.0
    tau: List[float] = field(default_factory=lambda: [0.5, 0.5])  # softmax temperature in relocations
    n_candidates: int = 16  # including the unperturbed action
    n_fy: int = 16
    include_unperturbed: bool = True
    target_update_interval: int = 200  # updates between hard copies
    reward_scale: float = 0.1
    known_reward: bool = False  # critic learns only the continuation; the group's relocations are computed
    max_grad_norm_actor: float = 10.0
    max_grad_norm_critic: float = 10.0
    clip_value: Optional[float] = None  # element-wise clipping as in the reference code (1e-3)
    eval_every: int = 10_000
    log_every: int = 2_000
    resume_every: int = 20_000
    seed: int = 0
    device: str = "cpu"


def _opt(params, lr):
    return torch.optim.Adam(params, lr=lr)


class SRLAgent:
    def __init__(
        self,
        env: SRLGroupEnv,
        nets_cfg: Dict,
        cfg: SRLConfig,
        instances: Dict,
        out_dir: Optional[str],
        full_config: Optional[Dict] = None,
    ):
        if env.chain:
            raise ValueError("The chain solver is for evaluation of frozen SRL models only")
        self.env, self.cfg, self.out = env, cfg, out_dir
        self.device = torch.device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.seed_rng = np.random.default_rng(cfg.seed + 10_000)
        self.next_seed = make_seed_sampler(instances["train"], self.seed_rng)
        self.val_seeds = seed_list(instances["val"]) if "val" in instances else []
        K = env.cfg.group_size
        sizes, cargo = env.size_features, env.cargo_features
        self.actor = self.build_actor(K, nets_cfg["actor"], sizes, cargo).to(self.device)
        self.critic = make_critics(K, nets_cfg["critic"], sizes, cargo).to(self.device)
        self.target = make_critics(K, nets_cfg["critic"], sizes, cargo).to(self.device)
        self.target.load_state_dict(self.critic.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt_a = _opt(self.actor.parameters(), cfg.lr_actor)
        self.opt_c = _opt(self.critic.parameters(), cfg.lr_critic)
        self.buffer = GroupReplay(cfg.buffer_size)
        self.nets_cfg, self.full_config = nets_cfg, full_config or {}
        self.n_assign = self.n_groups = self.n_episodes = self.n_updates = 0
        self.update_credit = 0.0
        self.solver = {k: SolverStats() for k in ("rollout", "td", "candidates", "fy")}
        self.timers: Dict[str, float] = defaultdict(float)
        self.train_time = 0.0  # wall clock, evaluation excluded
        self.cpu_time = 0.0  # process CPU time, evaluation excluded (unaffected by laptop sleep / other load)
        self.curve: List[Dict] = []
        self.diag_rows: List[Dict] = []
        self.diag: Dict[str, List[float]] = defaultdict(list)
        self.best_val = np.inf
        self.next_eval, self.next_log, self.next_resume = cfg.eval_every, cfg.log_every, cfg.resume_every

    # ------------------------------------------------------------------ schedules
    def _sched(self, pair) -> float:
        lo_hi = pair if isinstance(pair, (list, tuple)) else [pair, pair]
        f = min(self.n_assign / self.cfg.total_assignments, 1.0)
        return float(lo_hi[0] + f * (lo_hi[1] - lo_hi[0]))

    # ------------------------------------------------------------------ replaced by diffusion_assign
    build_actor = staticmethod(make_actor)
    greedy_action = staticmethod(greedy_action)

    def next_action(self, nxt: Dict[str, np.ndarray], next_t: Dict[str, torch.Tensor]) -> np.ndarray:
        """Actions [B, 1, K] that the critic target evaluates in the next states."""
        theta = self._theta(next_t)
        return solve_batch(
            theta[:, None], nxt["compat"], nxt["slot_valid"], self.solver["td"], size_rule(nxt)
        )

    # ------------------------------------------------------------------ forward pieces
    @torch.no_grad()
    def _theta(self, obs: Dict[str, torch.Tensor]) -> np.ndarray:
        return self.actor(obs).cpu().numpy()

    def explore(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        batch = stack_group_obs([obs])
        theta = self._theta(to_torch(batch, self.device))
        eta = fy.perturb(theta, self._sched(self.cfg.sigma_f), 1, self.rng)
        return solve_batch(
            eta, batch["compat"], batch["slot_valid"], self.solver["rollout"], size_rule(batch)
        )[0, 0]

    def _known(self, obs_np, sel) -> np.ndarray:
        return -group_relocations(obs_np["cont_meta"], sel).astype(np.float32) * self.cfg.reward_scale

    def critic_step(self, batch, obs_t, next_t) -> None:
        cfg = self.cfg
        nxt = batch["next_obs"]
        sel2 = self.next_action(nxt, next_t)
        with torch.no_grad():
            q2 = self.target.q_all(
                self.target.encode(next_t), next_t, torch.as_tensor(sel2, device=self.device)
            )[..., 0]
            if cfg.known_reward:
                q2 = q2 + torch.as_tensor(self._known(nxt, sel2)[:, 0], device=self.device)
            r = torch.as_tensor(batch["reward"] * cfg.reward_scale, device=self.device)
            cont = torch.as_tensor(
                batch["discount"] * (1.0 - batch["done"]), dtype=torch.float32, device=self.device
            )
            y = cont * q2 if cfg.known_reward else r + cont * q2  # [n_critics, B], each with its own target
        q = self.critic.q_all(
            self.critic.encode(obs_t), obs_t, torch.as_tensor(batch["sel"][:, None], device=self.device)
        )[..., 0]
        loss = F.smooth_l1_loss(q, y, reduction="none").mean(1).sum()
        self.opt_c.zero_grad(set_to_none=True)
        loss.backward()
        gn = self._clip(self.critic, cfg.max_grad_norm_critic)
        self.opt_c.step()
        with torch.no_grad():
            self.diag["critic_loss"].append(float(loss))
            self.diag["td_abs_error"].append(float((q - y).abs().mean()) / cfg.reward_scale)
            self.diag["critic_grad_norm"].append(gn)
            self.diag["q_mean"].append(float(q.mean()) / cfg.reward_scale)

    def _clip(self, net, max_norm) -> float:
        gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm))
        if not np.isfinite(gn):
            raise FloatingPointError("non-finite gradient")
        if self.cfg.clip_value is not None:
            torch.nn.utils.clip_grad_value_(net.parameters(), self.cfg.clip_value)
        return gn

    def actor_targets(self, obs_np, obs_t, theta: np.ndarray) -> Dict[str, np.ndarray]:
        """Everything outside autograd: candidates, their Q-values, target action and FY gradient."""
        cfg = self.cfg
        compat, valid = obs_np["compat"], obs_np["slot_valid"]
        cand = fy.sample_candidates(
            theta,
            compat,
            valid,
            self._sched(cfg.sigma_b),
            cfg.n_candidates,
            self.rng,
            cfg.include_unperturbed,
            self.solver["candidates"],
            size_rule(obs_np),
        )
        with torch.no_grad():
            q = self.critic.q(obs_t, torch.as_tensor(cand, device=self.device)).cpu().numpy()
        if cfg.known_reward:
            q = q + self._known(obs_np, cand)
        q = q / cfg.reward_scale  # in relocations, so tau is in relocations too
        a_hat, w = fy.target_action(cand, q, self._sched(cfg.tau), theta.shape[1])
        out = fy.fenchel_young(
            theta, a_hat, compat, valid, cfg.eps, cfg.n_fy, self.rng, self.solver["fy"], size_rule(obs_np)
        )
        out.update(candidates=cand, q=q, weights=w, a_hat=a_hat)
        return out

    def actor_step(self, batch, obs_t) -> None:
        cfg, obs_np = self.cfg, batch["obs"]
        theta = self.actor(obs_t)
        theta_np = theta.detach().cpu().numpy()
        tgt = self.actor_targets(obs_np, obs_t, theta_np)
        grad = torch.as_tensor(tgt["grad"], device=self.device, dtype=theta.dtype)
        surrogate = (theta * grad).sum() / theta.shape[0]  # d(surrogate)/d(theta) = FY gradient / batch size
        self.opt_a.zero_grad(set_to_none=True)
        surrogate.backward()
        gn = self._clip(self.actor, cfg.max_grad_norm_actor)
        self.opt_a.step()
        d, q, w = self.diag, tgt["q"], tgt["weights"]
        K = cfg.n_candidates
        uniq = fy.candidate_diversity(tgt["candidates"])
        d["fy_loss"].append(float(tgt["loss"].mean()))
        d["actor_grad_norm"].append(gn)
        d["fy_grad_abs"].append(float(np.abs(tgt["grad"]).sum((1, 2)).mean()))
        d["unique_candidates"].append(float(uniq.mean()))
        d["frac_states_one_candidate"].append(float(np.mean(uniq == 1)))
        d["ess_weights"].append(float(fy.effective_sample_size(w).mean()) / K)
        d["q_spread"].append(float(q.std(1).mean()))
        d["best_minus_greedy_q"].append(float((q.max(1) - q[:, 0]).mean()))
        nc = obs_np["compat"].sum(1)  # candidates per slot
        s1 = (theta_np * obs_np["compat"]).sum(1) / np.maximum(nc, 1)
        var = (np.square(theta_np - s1[:, None]) * obs_np["compat"]).sum(1) / np.maximum(nc, 1)
        d["theta_std_within_slot"].append(float(np.sqrt(var)[nc > 1].mean()) if np.any(nc > 1) else 0.0)

    def update(self) -> None:
        cfg = self.cfg
        f = 1.0 + (cfg.lr_final_factor - 1.0) * min(self.n_assign / cfg.total_assignments, 1.0)
        self.opt_a.param_groups[0]["lr"], self.opt_c.param_groups[0]["lr"] = (
            cfg.lr_actor * f,
            cfg.lr_critic * f,
        )
        batch = self.buffer.sample(self.rng, cfg.batch_size)
        obs_t, next_t = to_torch(batch["obs"], self.device), to_torch(batch["next_obs"], self.device)
        t0 = time.perf_counter()
        self.critic_step(batch, obs_t, next_t)
        t1 = time.perf_counter()
        if self.n_assign > cfg.learning_starts + cfg.critic_only:
            self.actor_step(batch, obs_t)
        self.timers["critic"] += t1 - t0
        self.timers["actor"] += time.perf_counter() - t1
        self.n_updates += 1
        if self.n_updates % cfg.target_update_interval == 0:
            self.target.load_state_dict(self.critic.state_dict())

    # ------------------------------------------------------------------ training
    def train(self) -> Dict:
        cfg = self.cfg
        if self.out:
            os.makedirs(self.out, exist_ok=True)
        if not self.curve:
            self._evaluate()
        t_last, c_last = time.perf_counter(), time.process_time()
        while self.n_assign < cfg.total_assignments:
            obs = self.env.reset(self.next_seed())
            self.n_episodes += 1
            done = obs is None
            while not done:
                t0 = time.perf_counter()
                sel = self.explore(obs)
                t1 = time.perf_counter()
                nxt, r, disc, done, info = self.env.step_group(sel)
                self.timers["rollout_policy"] += t1 - t0
                self.timers["env"] += time.perf_counter() - t1
                if info.get("dead_end"):
                    raise RuntimeError("dead end in an environment where every matching is executable")
                self.buffer.add(obs, sel, r, disc, done)
                obs = nxt
                self.n_assign += info["n_assignments"]
                self.n_groups += 1
                if self.n_assign > cfg.learning_starts and len(self.buffer) > cfg.batch_size:
                    self.update_credit += info["n_assignments"] * cfg.updates_per_assignment
                    while self.update_credit >= 1.0:
                        self.update()
                        self.update_credit -= 1.0
            # bookkeeping between episodes so that a resumed run continues at an episode start
            now = time.perf_counter()
            self.train_time += now - t_last
            self.cpu_time += time.process_time() - c_last
            if self.n_assign >= self.next_log:
                self._log_diagnostics()
                self.next_log += cfg.log_every
            if self.n_assign >= self.next_eval or self.n_assign >= cfg.total_assignments:
                self._evaluate()
                while self.next_eval <= self.n_assign:
                    self.next_eval += cfg.eval_every
            if self.out and self.n_assign >= self.next_resume and self.n_assign < cfg.total_assignments:
                self.save_resume()
                while self.next_resume <= self.n_assign:
                    self.next_resume += cfg.resume_every
            t_last, c_last = time.perf_counter(), time.process_time()
        return self._finish()

    def _counters(self) -> Dict:
        return {
            "assignments": self.n_assign,
            "groups": self.n_groups,
            "episodes": self.n_episodes,
            "updates": self.n_updates,
            "train_time_s": self.train_time,
            "cpu_time_s": self.cpu_time,
            "solver_calls": sum(s.calls for s in self.solver.values()),
            "solver_time_s": sum(s.seconds for s in self.solver.values()),
        }

    def _log_diagnostics(self):
        row = {
            **self._counters(),
            "sigma_f": self._sched(self.cfg.sigma_f),
            "sigma_b": self._sched(self.cfg.sigma_b),
            "tau": self._sched(self.cfg.tau),
            **{k: float(np.mean(v)) for k, v in self.diag.items() if v},
        }
        self.diag.clear()
        self.diag_rows.append(row)
        self._write_csv("diagnostics.csv", self.diag_rows)

    def _evaluate(self):
        row = self._counters()
        if self.val_seeds:
            self.actor.eval()
            res = run_srl_policy(self.env, self.actor, self.val_seeds, self.device, self.greedy_action)
            self.actor.train()
            row.update(
                val_shifters=res["shifters"]["mean"],
                val_std=res["shifters"]["std"],
                val_completion=res["completion_rate"],
                val_feasible=res["feasible_action_rate"],
            )
            if self.out:
                self._save_actor(f"checkpoints/actor_{self.n_assign:07d}.pt")
                if row["val_shifters"] < self.best_val:
                    self._save_actor("best_val.pt")
            self.best_val = min(self.best_val, row["val_shifters"])
        self.curve.append(row)
        self._write_csv("curve.csv", self.curve)
        print(
            f"assign={self.n_assign:7d} groups={self.n_groups:6d} updates={self.n_updates:6d} "
            f"val={row.get('val_shifters', float('nan')):6.2f} time={self.train_time:7.1f}s "
            f"co={row['solver_time_s']:6.1f}s",
            flush=True,
        )

    def _write_csv(self, name: str, rows: List[Dict]):
        if not self.out:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        tmp = os.path.join(self.out, name + ".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, os.path.join(self.out, name))

    # ------------------------------------------------------------------ checkpoints
    def _meta(self) -> Dict:
        return {
            "nets": self.nets_cfg,
            "srl": asdict(self.cfg),
            "group_env": asdict(self.env.cfg),
            "environment": dict(self.env.env_config),
            "counters": self._counters(),
            "config": self.full_config,
        }

    def _save_actor(self, name: str):
        path = os.path.join(self.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "meta": self._meta()}, path
        )

    def save_resume(self):
        path = os.path.join(self.out, "resume.pt")
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target": self.target.state_dict(),
                "opt_a": self.opt_a.state_dict(),
                "opt_c": self.opt_c.state_dict(),
                "buffer": self.buffer.state_dict(),
                "rng": self.rng.bit_generator.state,
                "seed_rng": self.seed_rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "update_credit": self.update_credit,
                "best_val": self.best_val,
                "cpu_time": self.cpu_time,
                "counters": (self.n_assign, self.n_groups, self.n_episodes, self.n_updates, self.train_time),
                "next": (self.next_eval, self.next_log, self.next_resume),
                "curve": self.curve,
                "diag_rows": self.diag_rows,
                "solver": {k: asdict(v) for k, v in self.solver.items()},
                "timers": dict(self.timers),
                "diag": dict(self.diag),
            },
            path + ".tmp",
        )
        os.replace(path + ".tmp", path)

    def load_resume(self, path: Optional[str] = None):
        st = torch.load(
            path or os.path.join(self.out, "resume.pt"), map_location=self.device, weights_only=False
        )
        for k, m in (
            ("actor", self.actor),
            ("critic", self.critic),
            ("target", self.target),
            ("opt_a", self.opt_a),
            ("opt_c", self.opt_c),
            ("buffer", self.buffer),
        ):
            m.load_state_dict(st[k])
        self.rng.bit_generator.state = st["rng"]
        self.seed_rng.bit_generator.state = st["seed_rng"]
        torch.set_rng_state(st["torch_rng"].cpu())  # map_location moved it to the training device (MPS)
        self.update_credit, self.best_val = st["update_credit"], st["best_val"]
        self.n_assign, self.n_groups, self.n_episodes, self.n_updates, self.train_time = st["counters"]
        self.cpu_time = st.get("cpu_time", 0.0)
        self.next_eval, self.next_log, self.next_resume = st["next"]
        self.curve, self.diag_rows = st["curve"], st["diag_rows"]
        self.solver = {k: SolverStats(**v) for k, v in st["solver"].items()}
        self.timers = defaultdict(float, st["timers"])
        self.diag = defaultdict(list, st["diag"])

    def _finish(self) -> Dict:
        if self.diag:
            self._log_diagnostics()
        summary = {
            **self._counters(),
            "time_per_part_s": dict(self.timers),
            "solver": {k: asdict(v) for k, v in self.solver.items()},
            "parameters": {"actor": n_params(self.actor), "critic": n_params(self.critic)},
            "final_val_shifters": self.curve[-1].get("val_shifters"),
            "best_val_shifters": float(self.best_val),
        }
        if self.out:
            self._save_actor("model.pt")
            with open(os.path.join(self.out, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2, default=str)
            r = os.path.join(self.out, "resume.pt")
            if os.path.exists(r):
                os.remove(r)
        return summary


def load_actor(path: str):
    """(actor, group_env config dict, environment dict) from model.pt / best_val.pt / a checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    env_config = ck["meta"]["environment"]
    actor = make_actor(
        ck["meta"]["group_env"]["group_size"],
        ck["meta"]["nets"]["actor"],
        uses_size_features(env_config),
        cargo=cargo_level(env_config) if env_config.get("cargo_features", True) else 0,
    )
    actor.load_state_dict(ck["actor"])
    return actor.eval(), ck["meta"], ck
