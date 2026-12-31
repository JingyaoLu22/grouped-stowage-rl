"""Regression tests for the bay-local four-tier full-rules experiment."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.bay_milp import solve_all
from group_assign.cargo import check_plan
from group_assign.cargo_general import GeneralCargoMask
from group_assign.cargo_milp import CargoModel
from group_assign.config import load_config, seed_list
from group_assign.group_env import GroupEnvConfig
from group_assign.heuristics import execute_plan
from group_assign.instance import plan_shifters
from srl_assign.group_state import CargoStageEnv, SRLGroupEnv


def scenario(order="layer"):
    cfg = load_config("scenario_200_rules.yaml")["environment"]
    cfg["cargo"]["sequencer"] = order
    return cfg


def model(env):
    return CargoModel(env.inst, env.mass_t, env.needs_power, env.powered, env.limit_t, rules=env.rules)


class TransferRulesTest(unittest.TestCase):
    def test_config(self):
        cfg = load_config("scenario_200_rules.yaml")
        self.assertEqual(list(seed_list(cfg["instances"]["test"])), list(range(3000000, 3000200)))
        self.assertEqual(load_config("scenario_s2_rules.yaml")["environment"]["num_containers"], 45)
        env = make_stowage_env(cfg["environment"])
        env.reset(seed=3000000)
        self.assertEqual(env.inst.horizon, 200)
        self.assertEqual(env.inst.vessel_dims, (10, 5, 4))
        self.assertEqual(env.inst.yard_dims, (10, 5, 4))
        self.assertEqual(np.bincount(env.inst.group).tolist(), [5] * 38 + [10])
        self.assertEqual((env.limit_t, env.needs_power.sum(), env.powered.sum()), (72, 22, 36))
        self.assertEqual((env.rules.pallet_wide.sum(), env.rules.wide.sum()), (13, 36))
        self.assertEqual([(env.rules.deck_req == v).sum() for v in (0, 1)], [9, 9])
        self.assertTrue(
            all(len(set(env.inst.slot_coords[idx, 0])) == 1 for idx in env.inst.demand_positions().values())
        )

    def test_all_orders_and_views(self):
        for order in ["layer", "layer-side", "column", "column-side"]:
            with self.subTest(order=order):
                cfg = scenario(order)
                group = GroupEnvConfig(group_size=4)
                env = SRLGroupEnv(cfg, group)
                staged = CargoStageEnv(cfg, group)
                obs, other = env.reset(3000002), staged.reset(3000002)
                plan = []
                while obs is not None:
                    actions = obs["joint"]
                    chosen = actions[0]
                    for i, c in enumerate(chosen):
                        np.testing.assert_array_equal(np.flatnonzero(other["mask"]), np.unique(actions[:, i]))
                        other = staged.step(int(c)).obs
                        actions = actions[actions[:, i] == c]
                    plan.extend(chosen.tolist())
                    obs = env.step_group(chosen)[0]
                self.assertEqual(len(plan), 200)
                check_plan(env.base, plan)
                check_plan(staged.base, plan)
                self.assertEqual(env.total_shifters, staged.total_shifters)

    def test_four_tier_mask_against_independent_assignment_milp(self):
        env = make_stowage_env(scenario("column-side"))
        env.reset(seed=3000007)
        exact = GeneralCargoMask(env.inst, env.mass_t, env.needs_power, env.powered, env.limit_t, env.rules)
        rng = np.random.default_rng(42)
        plan = []
        for t in range(env.inst.horizon):
            choices = env.cargo_mask.allowed(t)
            self.assertEqual(sorted(choices), exact.allowed(t))
            picked = int(rng.choice(choices))
            exact.place(t, picked)
            action = np.flatnonzero(env.yard_ids == picked).item()
            env.step(action)
            plan.append(picked)
        check_plan(env, plan)

    def test_pair_cost_after_presolve(self):
        # A redundant yard-pair charge on this case previously inflated the fifth bay's cost.
        env = make_stowage_env(scenario())
        env.reset(seed=3000166)
        plan = solve_all(env, (200,))[200]
        _, optimum, bound = model(env).solve()
        self.assertEqual(optimum, bound)
        self.assertEqual(execute_plan(env, env.inst, plan)["total_shifters"], optimum)
        check_plan(env, plan)

    def test_rolling_costs_and_full_optimum(self):
        env = make_stowage_env(scenario())
        seed = 3000004
        env.reset(seed=seed)
        plans = solve_all(env, (4, 8, 15, 200))
        for w, plan in plans.items():
            env.reset(seed=seed)
            ref = model(env)
            # Check first-window optima and partial windows crossing a bay boundary.
            for end in sorted({w, min(200, (20 // w + 1) * w)}):
                for t in range(end - w):
                    ref.fix(t, plan[t])
                _, value, bound = ref.solve(charge_before=end)
                self.assertEqual(value, bound)
                self.assertEqual(plan_shifters(env.inst, plan[:end]), value)
            execute_plan(env, env.inst, plan)
            check_plan(env, plan)
            self.assertGreaterEqual(env.total_shifters, plan_shifters(env.inst, plans[200]))


if __name__ == "__main__":
    unittest.main()
