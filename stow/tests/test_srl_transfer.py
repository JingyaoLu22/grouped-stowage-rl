"""Cross-check the scalable completion and score solver against independent small problems."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import unittest
from itertools import permutations

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.cargo_chain import ChainCargoMask
from group_assign.config import load_config
from srl_assign.co_layer import solve_chain


class TransferTest(unittest.TestCase):
    def test_s2_exact_actions_and_matching(self):
        env = make_stowage_env(load_config("scenario_s2_cargo.yaml")["environment"])
        rng = np.random.default_rng(42)
        for seed in range(10):
            env.reset(seed=seed)
            state = ChainCargoMask(env.inst, env.mass_t, env.needs_power, env.powered, env.limit_t)
            for t in range(0, 45, 4):
                k = min(45 - t, 4)
                plans = env.cargo_mask.joint_actions(t, k)
                compat = np.zeros((45, k), bool)
                for i in range(k):
                    compat[state.allowed(t + i), i] = True
                    self.assertSetEqual(set(np.flatnonzero(compat[:, i])), set(plans[:, i]))
                scores = rng.normal(size=(45, k))
                selected = solve_chain(scores, compat, state, t)
                best = plans[scores[plans, np.arange(k)].sum(axis=1).argmax()]
                np.testing.assert_array_equal(selected, best)
                for i, c in enumerate(selected):
                    a = np.flatnonzero(env.yard_ids == c).item()
                    self.assertTrue(env.action_masks()[a])
                    env.step(a)
                    state.place(t + i, int(c))
            self.assertEqual(env.vessel_slots_filled, 45)

    def test_five_tiers_cross_bay_against_complete_permutations(self):
        # Use 3 classes with counts 3, 3 and 4.
        # Group 1 crosses the bay boundary, so each stack has two classes.
        cfg = load_config("scenario_s2_cargo.yaml")["environment"]
        shape = (2, 1, 5)
        cfg.update(
            vessel_shape=shape,
            yard_shape=shape,
            group_num=3,
            num_containers=10,
            cargo=dict(mask="chain", stack_limit_t=90, active_reefers=3, powered_slots=5),
        )
        env = make_stowage_env(cfg)
        from itertools import product

        for seed in range(8):
            env.reset(seed=seed)
            inst = env.inst
            alternatives = [permutations(np.flatnonzero(inst.group == g)) for g in range(3)]
            complete = set()
            for parts in product(*alternatives):
                ids = np.concatenate(parts)
                if (env.needs_power[ids] & ~env.powered).any():
                    continue
                if any(
                    np.unique(inst.size[ids[v : v + 5]]).size > 1 or env.mass_t[ids[v : v + 5]].sum() > 90
                    for v in (0, 5)
                ):
                    continue
                complete.add(tuple(ids))
            self.assertTrue(complete)

            def visit(mask, prefix):
                t = len(prefix)
                if t == len(inst.group):
                    self.assertIn(prefix, complete)
                    return
                expected = {plan[t] for plan in complete if plan[:t] == prefix}
                self.assertEqual(set(mask.allowed(t)), expected)
                for c in expected:
                    visit(mask.branch(t, c), prefix + (c,))

            visit(env.cargo_mask, ())


if __name__ == "__main__":
    unittest.main()
