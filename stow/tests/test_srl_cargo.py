"""SRL cargo actions must be complete, physically executable and faithful to the fixed sequence."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import unittest
from itertools import permutations

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig
from group_assign.instance import plan_shifters
from srl_assign.co_layer import check_action, solve_batch
from srl_assign.group_state import SRLGroupEnv, size_rule, stack_group_obs
from srl_assign.replay import GroupReplay


class SRLCargoTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("scenario_s2_cargo.yaml")["environment"]

    def test_exact_joint_set_and_solver(self):
        cfg = dict(
            self.cfg,
            num_containers=6,
            group_num=1,
            vessel_shape=(1, 2, 3),
            yard_shape=(1, 2, 3),
            forty_fraction=0,
            cargo={"stack_limit_t": 54, "powered_slots": 5},
        )
        env = SRLGroupEnv(cfg, GroupEnvConfig(group_size=4))
        obs = env.reset(3)
        base = env.base
        plans = set()
        for perm in permutations(range(6)):
            if np.any(base.needs_power[list(perm)] & ~base.powered):
                continue
            if all(base.mass_t[list(perm[v::2])].sum() <= 54 for v in (0, 1)):
                plans.add(perm[:4])
        self.assertSetEqual(set(map(tuple, obs["joint"])), plans)
        invalid = next(
            perm
            for perm in permutations(range(6), 4)
            if obs["compat"][perm, np.arange(4)].all() and perm not in plans
        )
        self.assertFalse(check_action(np.array(invalid), obs["compat"], obs["slot_valid"], size_rule(obs)))
        with self.assertRaises(ValueError):
            env.step_group(np.array(invalid))
        self.assertEqual((env.stage, env.pos, base.vessel_slots_filled), (0, 0, 0))
        batch = stack_group_obs([obs])
        scores = np.random.default_rng(42).normal(size=(1, 5, 6, 4))
        scores[0, 0, invalid, np.arange(4)] += 100
        sel = solve_batch(scores, batch["compat"], batch["slot_valid"], size=size_rule(batch))
        for s, theta in zip(sel[0], scores[0]):
            best = max(plans, key=lambda a: theta[a, np.arange(4)].sum())
            self.assertTupleEqual(tuple(s), best)

    def test_identical_plan_and_cost_at_every_k(self):
        # Record a physical plan without SRL, then commit exactly that plan at every K.
        base = make_stowage_env(self.cfg)
        base.reset(seed=728)
        rng = np.random.default_rng(18)
        plan = []
        while base.current_vessel_slot is not None:
            action = int(rng.choice(np.flatnonzero(base.action_masks())))
            plan.append(int(base.yard_ids[action]))
            base.step(action)
        self.assertEqual(plan_shifters(base.inst, plan), base.total_shifters)
        for k in (1, 2, 4):
            env = SRLGroupEnv(self.cfg, GroupEnvConfig(group_size=k, lookahead_slots=4 - k))
            obs = env.reset(728)
            total = 0
            for t in range(0, 45, k):
                sel = np.full(k, -1)
                sel[: min(k, 45 - t)] = plan[t : t + k]
                self.assertEqual(len(obs["slot"]), 4)
                self.assertTrue(check_action(sel, obs["compat"], obs["slot_valid"], size_rule(obs)))
                obs, reward, discount, done, _ = env.step_group(sel)
                self.assertEqual(discount, 1.0)
                total += reward
            self.assertTrue(done)
            self.assertEqual(env.stats["commits"], (45 + k - 1) // k)
            self.assertEqual(-total, base.total_shifters)
            self.assertEqual(env.base.total_shifters, base.total_shifters)
            np.testing.assert_array_equal(env.base.stack_remaining_t, base.stack_remaining_t)

    def test_ragged_replay_and_short_final_group(self):
        env = SRLGroupEnv(self.cfg, GroupEnvConfig(group_size=4))
        obs = env.reset(123)
        replay = GroupReplay(20)
        while obs is not None:
            sel = obs["joint"][0]
            nxt, r, d, done, _ = env.step_group(sel)
            replay.add(obs, sel, r, d, done)
            obs = nxt
        self.assertEqual(sel.tolist()[1:], [-1] * 3)
        restored = GroupReplay(20)
        restored.load_state_dict(replay.state_dict())
        rng = np.random.default_rng(42)
        batch = restored.sample(rng, 64)
        self.assertTrue(batch["done"].any())
        for part in ["obs", "next_obs"]:
            b = batch[part]
            scores = rng.normal(size=(64, 3, 45, 4))
            actions = solve_batch(scores, b["compat"], b["slot_valid"], size=size_rule(b))
            for plans, group, valid in zip(b["joint"], actions, b["slot_valid"]):
                if valid.any():
                    self.assertTrue(all((plans == sel).all(axis=1).any() for sel in group))
                else:
                    self.assertTrue((group == -1).all())

    def test_legacy_group_scenarios(self):
        for scenario in ("scenario_s2.yaml", "scenario_s2_size.yaml"):
            env = SRLGroupEnv(load_config(scenario)["environment"], GroupEnvConfig(group_size=4))
            obs = env.reset(301)
            while obs is not None:
                self.assertNotIn("joint", obs)
                b = stack_group_obs([obs])
                scores = np.zeros((1, 1, 45, 4))
                action = solve_batch(scores, b["compat"], b["slot_valid"], size=size_rule(b))[0, 0]
                obs, *_ = env.step_group(action)
            self.assertEqual(env.base.vessel_slots_filled, 45)


if __name__ == "__main__":
    unittest.main()
