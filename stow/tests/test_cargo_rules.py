"""The optional cargo rules: exact completion mask, MILP agreement, SRL features and unchanged defaults."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import unittest

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan, synthetic_data
from group_assign.cargo_milp import CargoModel
from group_assign.cargo_rules import priority_inversions
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig, feature_dims
from group_assign.heuristics import execute_plan
from group_assign.instance import plan_shifters
from srl_assign.group_state import SRLGroupEnv


def model(env):
    return CargoModel(
        env.inst,
        mass_t=env.mass_t,
        needs_power=env.needs_power,
        powered=env.powered,
        limit_t=env.limit_t,
        rules=env.rules,
    )


class CargoRulesTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config("scenario_s2_rules.yaml")["environment"]

    def test_defaults_unchanged(self):
        # Without rules the simulator draws exactly the attributes of the original cargo scenario.
        plain = make_stowage_env(load_config("scenario_s2_cargo.yaml")["environment"])
        plain.reset(seed=2000003)
        self.assertIsNone(plain.rules)
        masses, needs, plugs, _ = synthetic_data(plain.inst, 2000003, 5)
        np.testing.assert_array_equal(plain.mass_t, masses)
        np.testing.assert_array_equal(plain.needs_power, needs)
        *same, ref = synthetic_data(plain.inst, 2000003, 5, return_plan=True)
        np.testing.assert_array_equal(same[0], masses)
        self.assertEqual(feature_dims(True, True), feature_dims(True, 1))

    def test_mask_is_exact(self):
        # Along random rollouts, a box is legal exactly when the MILP with the same prefix is feasible.
        rng = np.random.default_rng(5)
        for seed in (1000000, 1000007):
            env = make_stowage_env(self.cfg)
            env.reset(seed=seed)
            plan, t = [], 0
            while env.current_vessel_slot is not None:
                if t % 3 == 0:  # every third position keeps the test fast
                    legal = set(env.cargo_mask.allowed(t))
                    present = set(env.yard_ids[env.yard_ids >= 0].tolist())
                    group = [c for c in np.flatnonzero(env.inst.group == env.inst.slot_group[t]) if c in present]
                    for c in map(int, group):
                        trial = model(env)
                        for u, box in enumerate(plan):
                            trial.fix(u, box)
                        if c not in trial.candidates[t]:
                            self.assertNotIn(c, legal)
                            continue
                        trial.fix(t, c)
                        try:
                            trial.solve(time_limit=20)
                            feasible = True
                        except RuntimeError:
                            feasible = False
                        self.assertEqual(feasible, c in legal, (seed, t, c))
                a = int(rng.choice(env._get_valid_yard_actions()))
                plan.append(int(env.yard_ids[a]))
                env.step(a)
                t += 1

    def test_random_play_and_milp(self):
        rng = np.random.default_rng(11)
        for seed in range(2000000, 2000012):
            env = make_stowage_env(self.cfg)
            env.reset(seed=seed)
            plan = []
            while env.current_vessel_slot is not None:
                a = int(rng.choice(env._get_valid_yard_actions()))
                plan.append(int(env.yard_ids[a]))
                env.step(a)
            check_plan(env, plan)  # also checks every new rule
            random_cost = env.total_shifters
            env.reset(seed=seed)
            sol, value, bound = model(env).solve()
            best = [sol[t] for t in range(env.inst.horizon)]
            self.assertEqual(execute_plan(env, env.inst, best)["total_shifters"], value)
            check_plan(env, best)
            self.assertEqual(value, bound)
            self.assertLessEqual(value, random_cost)
            self.assertEqual(plan_shifters(env.inst, best), value)
            self.assertGreaterEqual(priority_inversions(env.inst, best, env.rules.priority), 0)

    def test_rules_bind(self):
        # Every rule removes options somewhere on these instances.
        env = make_stowage_env(self.cfg)
        env.reset(seed=2000001)
        r = env.rules
        ok = r.pair_ok()
        self.assertFalse(ok.all())
        self.assertTrue(((r.slot_class >= 0).sum()) > 0 and r.pallet_wide.sum() == 3 and r.wide.sum() == 8)
        self.assertEqual(int((r.deck_req == 1).sum()), 2)
        self.assertEqual(int((r.deck_req == 0).sum()), 2)
        mass = env.mass_t.copy()
        mass[[0, 1, 2]] = (8, 26, 8)  # 18 t heavier than the box below, tolerance 10 t
        stack = [0, 5, 10]  # bay 1, row 1, tiers 1-3
        self.assertTrue((env.inst.slot_stack[stack] == env.inst.slot_stack[0]).all())
        self.assertFalse(r.stack_ok(stack, (0, 1, 2), mass))

    def test_srl_features_and_replay(self):
        for k in (1, 4):
            env = SRLGroupEnv(self.cfg, GroupEnvConfig(group_size=k, lookahead_slots=4 - k))
            obs = env.reset(2000005)
            n_cf, n_sf, _ = feature_dims(True, 2)
            self.assertEqual(obs["cont"].shape[1], n_cf)
            self.assertEqual(obs["slot"].shape[1], n_sf)
            rules = env.base.rules
            np.testing.assert_allclose(obs["cont"][:, -2], (rules.deck_req == 0).astype(np.float32))
            done, plan = False, []
            while not done:
                sel = obs["joint"][0]
                plan += [int(c) for c in sel[: len(env.group_positions)]]
                obs, _, _, done, _ = env.step_group(sel)
            check_plan(env.base, plan)


if __name__ == "__main__":
    unittest.main()
