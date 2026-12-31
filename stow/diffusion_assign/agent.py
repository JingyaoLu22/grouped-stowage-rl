"""RL-D2 with the forward KL projection (Ma et al., ICML 2026) for group assignment.

Per update, on one replay batch of group transitions (s, a, r, disc, s'):
    critic       y = r + disc * Q_target(s', a'),  a' ~ pi_old(.|s')
    actor        a_1..a_M ~ pi_old(.|s),  A_i = Q(s, a_i) - mean_j Q(s, a_j)
                 loss = -sum_i softmax(A / lambda)_i ELBO(a_i | s)                      (FKL loss)
    temperature  min over lambda of lambda * eps + lambda * log mean_i exp(A_i / lambda)   (App. C.2)
    old policy   moving average of the actor
Interaction samples the reverse process. Evaluation decodes greedily.

`SRLAgent` provides the critic update, replay, training loop and evaluation, so a comparison with SRL
changes only the actor and its update. The settings `sigma_*`, `eps`, `tau` and `n_fy` are not used.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
from envs.stowage_size import uses_size_features
from group_assign.group_env import cargo_level
from group_assign.nets import to_torch
from srl_assign.agent import SRLAgent, SRLConfig
from srl_assign.fenchel_young import candidate_diversity
from srl_assign.group_state import stack_group_obs

from .denoiser import DiffusionActor
from .diffusion import elbo, greedy_action, sample


@dataclass
class DiffusionConfig(SRLConfig):
    on_policy_diffusion: bool = True  # (paper) Sec. 4.2
    polyak: float = 0.005  # (paper) Table 3, old policy
    temp_init: float = 1.0  # lambda, in relocations
    temp_min: float = 0.001
    lr_temp: float = 0.01  # (paper) Table 3
    kl_eps: List[float] = field(default_factory=lambda: [1.0, 0.1])  # (paper) App. E.3.2
    kl_decay: float = 0.1  # (paper) share of the training over which kl_eps decays


def build_actor(group_size: int, spec: Dict, sizes: bool = False, cargo: int = 0) -> DiffusionActor:
    spec = {k: v for k, v in spec.items() if k != "type"}
    return DiffusionActor(group_size, sizes=sizes, cargo=cargo, **spec)


class DiffusionAgent(SRLAgent):
    build_actor = staticmethod(build_actor)
    greedy_action = staticmethod(greedy_action)

    def __init__(self, env, nets_cfg: Dict, cfg: DiffusionConfig, instances: Dict, out_dir, full_config=None):
        if not env.cargo:
            raise ValueError("The diffusion policy needs the joint feasible actions of a cargo scenario")
        super().__init__(env, nets_cfg, cfg, instances, out_dir, full_config)
        self.steps = env.cfg.group_size
        self.old = copy.deepcopy(self.actor).requires_grad_(False)
        self.log_temp = torch.tensor(float(np.log(cfg.temp_init)), requires_grad=True)
        self.opt_t = torch.optim.Adam([self.log_temp], lr=cfg.lr_temp)

    def _sample(self, actor, batch, obs_t, M):
        with torch.no_grad():
            ctx = actor.context(obs_t)
        return sample(actor, ctx, batch["joint"], batch["slot_valid"], M, self.steps, self.rng)

    def explore(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        batch = stack_group_obs([obs])
        return self._sample(self.actor, batch, to_torch(batch, self.device), 1)[0][0, 0]

    def next_action(self, nxt, next_t) -> np.ndarray:
        # The stored successor of a terminal state is the start of another episode. Its value is ignored.
        return self._sample(self.old, nxt, next_t, 1)[0]

    def _kl_eps(self) -> float:
        first, last = self.cfg.kl_eps
        f = min(self.n_assign / (self.cfg.kl_decay * self.cfg.total_assignments), 1.0)
        return first + f * (last - first)

    def _update_temperature(self, adv: torch.Tensor) -> float:
        lam = self.log_temp.exp()
        dual = lam * self._kl_eps() + lam * (torch.logsumexp(adv / lam, 1) - np.log(adv.shape[1])).mean()
        self.opt_t.zero_grad(set_to_none=True)
        dual.backward()
        self.opt_t.step()
        with torch.no_grad():
            self.log_temp.clamp_(min=float(np.log(self.cfg.temp_min)))
        return float(self.log_temp.detach().exp())

    def actor_step(self, batch, obs_t) -> None:
        cfg, obs_np = self.cfg, batch["obs"]
        cand, step = self._sample(self.old, obs_np, obs_t, cfg.n_candidates)
        with torch.no_grad():
            q = self.critic.q(obs_t, torch.as_tensor(cand, device=self.device)).cpu()
        if cfg.known_reward:
            q = q + torch.as_tensor(self._known(obs_np, cand))
        adv = (q - q.mean(1, keepdim=True)) / cfg.reward_scale  # in relocations, so lambda is as well
        temp = self._update_temperature(adv)
        w = torch.softmax(adv / temp, 1)
        bound = elbo(
            self.actor,
            self.actor.context(obs_t),
            obs_np["joint"],
            cand,
            step if cfg.on_policy_diffusion else None,
            self.steps,
            self.rng,
        )
        loss = -(w.to(self.device) * bound).sum(1).mean()
        self.opt_a.zero_grad(set_to_none=True)
        loss.backward()
        gn = self._clip(self.actor, cfg.max_grad_norm_actor)
        self.opt_a.step()
        with torch.no_grad():
            for p_old, p in zip(self.old.parameters(), self.actor.parameters()):
                p_old.lerp_(p, cfg.polyak)
        d = self.diag
        d["actor_loss"].append(float(loss.detach()))
        d["actor_grad_norm"].append(gn)
        d["temperature"].append(temp)
        d["unique_candidates"].append(float(candidate_diversity(cand).mean()))
        d["ess_weights"].append(float((1 / w.square().sum(1)).mean()) / cfg.n_candidates)
        d["q_spread"].append(float(adv.std(1).mean()))

    def save_resume(self):
        pass  # runs are short; a stopped run starts again

    def load_resume(self, path=None):
        raise NotImplementedError("Diffusion runs cannot be resumed")


def load_actor(path: str):
    """(actor, meta, checkpoint) like `srl_assign.agent.load_actor`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    env_config = meta["environment"]
    actor = build_actor(
        meta["group_env"]["group_size"],
        meta["nets"]["actor"],
        uses_size_features(env_config),
        cargo_level(env_config) if env_config.get("cargo_features", True) else 0,
    )
    actor.load_state_dict(ck["actor"])
    return actor.eval(), meta, ck
