"""Diffusion policy (RL-D2) and the slot-by-slot cargo environment of the group DQN."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import unittest

import numpy as np
import torch
from diffusion_assign.agent import DiffusionAgent, DiffusionConfig, build_actor
from diffusion_assign.diffusion import elbo, greedy_action, sample
from group_assign.cargo import check_plan
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig
from group_assign.nets import to_torch
from srl_assign.group_state import CargoStageEnv, SRLGroupEnv, stack_group_obs

NET = {"d_model": 16, "n_heads": 2, "n_layers": 1, "ff": 32}


def make_env(k, cls=SRLGroupEnv, **kwargs):
    env_cfg = load_config("scenario_s2_rules.yaml")["environment"]
    return cls(env_cfg, GroupEnvConfig(group_size=k, lookahead_slots=4 - k, **kwargs))


def make_actor(env, seed=0):
    torch.manual_seed(seed)
    return build_actor(env.cfg.group_size, NET, env.size_features, env.cargo_features)


def state_with(env, lo, hi, seed=3000000):
    """First state whose number of feasible group actions lies in [lo, hi]."""
    for s in range(seed, seed + 50):
        obs, done = env.reset(s), False
        while not done:
            if lo <= len(obs["joint"]) <= hi and obs["slot_valid"].all():
                return obs
            obs, _, _, done, _ = env.step_group(obs["joint"][0])
    raise RuntimeError("no such state")


class DiffusionTest(unittest.TestCase):
    def test_rollouts_are_feasible(self):
        rng = np.random.default_rng(0)
        for k in (1, 4):
            env = make_env(k)
            actor = make_actor(env)
            for seed in (2000000, 2000001):
                for greedy in (True, False):
                    obs, done, plan = env.reset(seed), False, []
                    while not done:
                        if greedy:
                            sel = greedy_action(actor, obs, torch.device("cpu"))
                        else:
                            batch = stack_group_obs([obs])
                            ctx = actor.context(to_torch(batch, torch.device("cpu")))
                            args = (actor, ctx, batch["joint"], batch["slot_valid"], 5, k, rng)
                            many, step = sample(*args)
                            rows = {tuple(p) for p in obs["joint"].tolist()}
                            self.assertTrue(all(tuple(a) in rows for a in many[0].tolist()))
                            self.assertTrue(((step[0] > 0) == obs["slot_valid"]).all())
                            sel = many[0, 0]
                        plan += [int(c) for c in sel[: len(env.group_positions)]]
                        obs, _, _, done, _ = env.step_group(sel)
                    check_plan(env.base, plan)

    def test_elbo_with_one_slot_is_the_log_probability(self):
        env = make_env(1)
        actor = make_actor(env)
        batch = stack_group_obs([state_with(env, 3, 6)])
        rng = np.random.default_rng(1)
        with torch.no_grad():
            ctx = actor.context(to_torch(batch, torch.device("cpu")))
            sel = batch["joint"][0][None].astype(np.int64)
            logp = elbo(actor, ctx, batch["joint"], sel, None, 1, rng)[0].numpy()
        self.assertAlmostEqual(float(np.exp(logp).sum()), 1.0, places=5)
        drawn, _ = sample(actor, ctx, batch["joint"], batch["slot_valid"], 20000, 1, rng)
        freq = (drawn[0] == sel[0].T).mean(0)
        np.testing.assert_allclose(freq, np.exp(logp), atol=0.015)

    def test_elbo_is_a_lower_bound(self):
        # Without coupling between the slots the sampler is the model whose likelihood is bounded.
        env = make_env(4)
        actor = make_actor(env)
        batch = stack_group_obs([state_with(env, 4, 40)])
        plans = batch["joint"][0]
        fixed = plans[(plans[:, 2:] == plans[0, 2:]).all(1)]
        a, b = np.unique(fixed[:, 0]), np.unique(fixed[:, 1])
        product = [(x, y, *plans[0, 2:]) for x in a for y in b if x != y]
        joint = [np.array(product)]
        if len(product) != len(a) * len(b):
            self.skipTest("slots compete for a box")
        rng = np.random.default_rng(2)
        with torch.no_grad():
            ctx = actor.context(to_torch(batch, torch.device("cpu")))
            drawn, _ = sample(actor, ctx, joint, batch["slot_valid"], 20000, 4, rng)
            for action in joint[0]:
                prob = (drawn[0] == action).all(1).mean()
                many = np.repeat(action[None, None], 4000, axis=1).astype(np.int64)
                bound = float(elbo(actor, ctx, joint, many, None, 4, rng).mean())
                self.assertLessEqual(bound, np.log(prob) + 0.05)

    def test_weighted_elbo_learns_the_target(self):
        env = make_env(4)
        actor = make_actor(env)
        obs = state_with(env, 10, 60)
        batch, rng = stack_group_obs([obs]), np.random.default_rng(3)
        obs_t = to_torch(batch, torch.device("cpu"))
        target = obs["joint"][len(obs["joint"]) // 2]
        opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
        sel = np.repeat(target[None, None], 8, axis=1).astype(np.int64)
        for _ in range(150):
            loss = -elbo(actor, actor.context(obs_t), batch["joint"], sel, None, 4, rng).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        np.testing.assert_array_equal(greedy_action(actor, obs, torch.device("cpu")), target)

    def test_training_updates(self):
        env = make_env(4, gamma=0.203, discount_mode="per_group")
        critic = {"type": "rel", **NET}
        cfg = DiffusionConfig(
            total_assignments=270, learning_starts=45, critic_only=45, batch_size=4, n_candidates=4
        )
        instances = {"train": {"mode": "random", "low": 0, "high": 1000000}}
        agent = DiffusionAgent(
            env, {"actor": {"type": "diffusion", **NET}, "critic": critic}, cfg, instances, None
        )
        before = [p.detach().clone() for p in agent.actor.parameters()]
        agent.train()
        self.assertGreater(agent.n_updates, 20)
        moved = [not torch.equal(p, q) for p, q in zip(before, agent.actor.parameters())]
        self.assertGreater(np.mean(moved), 0.9)


class CargoStageEnvTest(unittest.TestCase):
    def test_stage_masks_match_the_joint_actions(self):
        # Every path through the stage masks is one of the group actions SRL and RL-D2 choose from.
        rng = np.random.default_rng(4)
        joint_env = make_env(4, gamma=0.203, discount_mode="per_group")
        env = make_env(4, CargoStageEnv, gamma=0.203, discount_mode="per_group")
        group, obs, done = joint_env.reset(2000002), env.reset(2000002), False
        while not done:
            plans, prefix = group["joint"], []
            for j in range(len(joint_env.group_positions)):
                match = (plans[:, :j] == np.array(prefix, dtype=int)).all(1)
                np.testing.assert_array_equal(np.flatnonzero(obs["mask"]), np.unique(plans[match, j]))
                if j == 0:
                    for key in ("cont", "slot", "glob"):
                        np.testing.assert_array_equal(obs[key], group[key])
                prefix.append(int(rng.choice(np.flatnonzero(obs["mask"]))))
                res = env.step(prefix[-1])
                obs = res.obs
            sel = np.full(4, -1)
            sel[: len(prefix)] = prefix
            group, reward, discount, done, _ = joint_env.step_group(sel)
            self.assertEqual((reward, discount, done), (res.reward, res.discount, res.done))


if __name__ == "__main__":
    unittest.main()
