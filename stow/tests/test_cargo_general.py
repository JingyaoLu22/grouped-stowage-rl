"""Verify the general completion mask against all feasible small assignments."""

import sys
import unittest
from itertools import permutations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/

from envs.stowage_size import make_stowage_env
from group_assign.cargo import synthetic_data
from group_assign.cargo_general import GeneralCargoMask
from group_assign.cargo_rules import synthetic_rules
from group_assign.config import load_config
from group_assign.instance import StowageInstance
from group_assign.sequencer import OrderedSequencer


def small_instance(seed, groups=3):
    # Ten slots in two five-tier stacks. With three classes one class crosses bays.
    cfg = load_config("scenario_s5i_size.yaml")["environment"]
    cfg.update(vessel_shape=(2, 1, 5), yard_shape=(2, 1, 5), num_containers=10, group_num=groups)
    env = make_stowage_env(cfg)
    env.reset(seed=seed)
    return StowageInstance.from_env(env, OrderedSequencer().plan(env))


def complete_plans(inst, mass, needs, powered, rules):
    alternatives = [permutations(np.flatnonzero(inst.group == g).tolist()) for g in range(inst.n_groups)]
    plans = set()
    for parts in product(*alternatives):
        ids = np.concatenate(parts)
        if np.any(needs[ids] & ~powered):
            continue
        if any(np.ptp(inst.size[stack]) or mass[stack].sum() > 90 for stack in ids.reshape(2, 5)):
            continue
        if rules is not None:
            try:
                rules.check(inst, ids, mass)
            except RuntimeError:
                continue
        plans.add(tuple(ids))
    return plans


class GeneralMaskTest(unittest.TestCase):
    def test_s5i_rules_in_simulator(self):
        env = make_stowage_env(load_config("scenario_s5i_rules.yaml")["environment"])
        env.reset(seed=3000000)
        self.assertIsInstance(env.cargo_mask, GeneralCargoMask)
        self.assertEqual(tuple(env.vessel_shape), (8, 5, 5))
        self.assertEqual(env.inst.n_containers, 200)
        self.assertEqual(env.inst.n_groups, 12)
        self.assertTrue(
            any(np.ptp(env.inst.slot_coords[idx, 0]) for idx in env.inst.demand_positions().values())
        )
        for t in range(4):
            actions = np.flatnonzero(env.action_masks())
            self.assertEqual(set(env.yard_ids[actions]), set(env.cargo_mask.allowed(t)))
            env.step(int(actions[0]))
        self.assertEqual(env.vessel_slots_filled, 4)

    def test_exact_actions_and_arbitrary_positions(self):
        cfg = load_config("scenario_s2_rules.yaml")["environment"]["cargo"]["rules"]
        cfg.update(pallet_wide=1, wide_slots=3, deck_only=1, hold_only=1)
        for seed in range(4):
            inst = small_instance(seed)
            mass, needs, rank, _, ref = synthetic_data(inst, seed, 3, return_plan=True)
            rules = None
            if seed:
                rules, mass = synthetic_rules(inst, ref, mass, seed, cfg)
            mask = GeneralCargoMask(inst, mass, needs, rank < 5, 90, rules)
            complete = complete_plans(inst, mass, needs, rank < 5, rules)
            self.assertIn(tuple(ref), complete)
            # A group spanning the bay boundary, and a padded group at the end.
            self.assertEqual(set(map(tuple, mask.joint_actions(4, 3))), {p[4:7] for p in complete})
            self.assertEqual(set(map(tuple, mask.joint_actions(8, 3))), {p[8:] + (-1,) for p in complete})
            for t in (9, 0, 5, 4, 6, 3, 8, 2, 1, 7):
                choices = {p[t] for p in complete}
                self.assertEqual(set(mask.allowed(t)), choices)
                for c in choices:
                    child = mask.branch(t, c)
                    self.assertEqual(child.allowed(t), [])
                    self.assertEqual(set(child.allowed(7)), {p[7] for p in complete if p[t] == c and t != 7})
                self.assertEqual(set(mask.allowed(t)), choices)
                mask.place(t, ref[t])
                complete = {p for p in complete if p[t] == ref[t]}

    def test_an_infeasible_component_blocks_every_move(self):
        inst = small_instance(1, groups=2)
        mass = np.where(inst.group == 0, 10, 25)
        no_power = np.zeros(10, dtype=bool)
        mask = GeneralCargoMask(inst, mass, no_power, no_power, 90)
        self.assertEqual(mask.allowed(0), [])
        with self.assertRaises(ValueError):
            mask.place(0, int(np.flatnonzero(inst.group == 0)[0]))


if __name__ == "__main__":
    unittest.main()
