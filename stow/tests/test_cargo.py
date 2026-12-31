"""Regression checks for the fixed-sequence S2 cargo environment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "experiments"))  # feature_pilot

import unittest
from itertools import permutations

import numpy as np
from envs.stowage_size import make_stowage_env
from feature_pilot import optimum, synthetic_data
from group_assign.cargo import CargoMask
from group_assign.config import load_config
from group_assign.heuristics import execute_plan
from group_assign.instance import YardModel
from gymnasium.utils.env_checker import check_env


class CargoTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config("scenario_s2_cargo.yaml")["environment"]
        self.seed = 1234
        self.env = make_stowage_env(dict(cfg, seed=self.seed))
        self.addCleanup(self.env.close)
        self.obs, _ = self.env.reset()

    def test_gym_api(self):
        check_env(self.env, skip_render_check=True)

    def test_pilot_instance_and_optimal_replay(self):
        env = self.env
        data = synthetic_data(env.inst, self.seed)
        np.testing.assert_array_equal(env.mass_t, data[0])
        np.testing.assert_array_equal(env.needs_power, data[1])
        np.testing.assert_array_equal(env.powered, data[2] < 8)
        self.assertEqual(np.count_nonzero(env.needs_power), 5)
        self.assertEqual(np.count_nonzero(env.powered), 8)
        plan, cost = optimum(env.inst, data, cap=54, powered=8)
        self.assertEqual(execute_plan(env, env.inst, plan)["total_shifters"], cost)
        self.assertIsNone(env.current_vessel_slot)

    def test_invalid_action_and_reset(self):
        env = self.env
        self.assertTrue(env.observation_space.contains(self.obs))
        mask = np.array(env.action_masks(), dtype=bool)
        invalid = int(np.flatnonzero((env.yard_ids >= 0) & ~mask)[0])
        obs, reward, done, truncated, _ = env.step(invalid)
        self.assertFalse(done or truncated)
        self.assertLess(reward, 0)
        self.assertEqual(env.vessel_slots_filled, 0)
        np.testing.assert_array_equal(obs, self.obs)
        env.step(int(np.flatnonzero(mask)[0]))
        obs, _ = env.reset()
        np.testing.assert_array_equal(obs, self.obs)
        np.testing.assert_array_equal(env.action_masks(), mask)

    def test_random_masked_plan(self):
        env, rng = self.env, np.random.default_rng(42)
        inst = env.inst
        yard, remaining = YardModel(inst), np.full(env.n_vessel_stacks, 54)
        sizes = {}
        for t, slot in enumerate(inst.slot_sequence):
            self.assertEqual(env.current_vessel_slot, slot)
            valid = np.flatnonzero(env.action_masks())
            self.assertGreater(len(valid), 0)
            np.testing.assert_array_equal(valid, np.sort(env._get_valid_yard_actions()))
            action = int(rng.choice(valid))
            c, stack = int(env.yard_ids[action]), inst.slot_stack[t]
            self.assertEqual(inst.group[c], inst.slot_group[t])
            self.assertEqual(inst.size[c], sizes.setdefault(stack, inst.size[c]))
            self.assertTrue(env.powered[t] or not env.needs_power[c])
            remaining[stack] -= env.mass_t[c]
            self.assertGreaterEqual(remaining[stack], 0)
            obs, reward, done, truncated, _ = env.step(action)
            self.assertEqual(reward, -yard.retrieve(c))
            self.assertFalse(truncated)
            self.assertEqual(done, t == inst.horizon - 1)
            self.assertTrue(env.observation_space.contains(obs))
            np.testing.assert_array_equal(env.stack_remaining_t, remaining)
            expected = np.full(env.action_space.n, -1)
            for other in np.flatnonzero(yard.present):
                expected[yard.yard_index(other)] = other
            np.testing.assert_array_equal(env.yard_ids, expected)
        self.assertFalse(any(env.action_masks()))

    def test_mask_matches_exhaustive_search(self):
        # One group, two 3-tier stacks, one active reefer. Check *all* feasible
        # prefixes including ones that would strand a heavy box or the reefer.
        cfg = load_config("scenario_s2_cargo.yaml")["environment"]
        shape = (1, 2, 3)
        tiny = make_stowage_env(
            dict(
                cfg,
                vessel_shape=shape,
                yard_shape=shape,
                group_num=1,
                num_containers=6,
                forty_fraction=0.0,
                cargo={"stack_limit_t": 54, "powered_slots": 5},
            )
        )
        self.addCleanup(tiny.close)
        tiny.reset()
        mass = [26, 26, 16, 16, 10, 10]
        needs = [False, False, True, False, False, False]
        powered = [True, False, True, False, False, False]
        extensions = {}
        for plan in permutations(range(6)):
            if not powered[plan.index(2)]:
                continue
            if any(sum(mass[c] for c in plan[v::2]) > 54 for v in [0, 1]):
                continue
            for t, c in enumerate(plan):
                extensions.setdefault(plan[:t], set()).add(c)
        self.assertIn(0, extensions[()])  # dry is allowed in the first powered slot
        self.assertEqual(extensions[(0, 1)], {2})  # last plug must go to the reefer
        self.assertNotIn(3, extensions[(4, 5, 2, 0)])  # remaining mass would overload the other stack
        for prefix, legal in extensions.items():
            mask = CargoMask(tiny.inst, mass, needs, powered, 54)
            for t, c in enumerate(prefix):
                mask.place(t, c)
            self.assertEqual(set(mask.allowed(len(prefix))), legal, prefix)

    def test_hide_attributes_keeps_same_constraints(self):
        cfg = load_config("scenario_s2_cargo.yaml")["environment"]
        hidden = make_stowage_env(dict(cfg, cargo_features=False))
        self.addCleanup(hidden.close)
        obs, _ = hidden.reset(seed=self.seed)
        self.assertFalse(np.array_equal(obs, self.obs))
        for _ in range(self.env.inst.horizon):
            mask = self.env.action_masks()
            np.testing.assert_array_equal(mask, hidden.action_masks())
            a = int(np.flatnonzero(mask)[0])
            self.assertEqual(self.env.step(a)[1:4], hidden.step(a)[1:4])


if __name__ == "__main__":
    unittest.main()
