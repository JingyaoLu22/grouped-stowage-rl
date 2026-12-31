"""Reassign pre-stow classes on the exact same physical S1000 cargo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

from copy import deepcopy
from functools import lru_cache

import numpy as np
from envs.stowage_cargo import CargoStowageEnv
from envs.stowage_size import GRP
from group_assign.config import load_config, seed_list
from group_assign.heuristics import random_plan
from group_assign.instance import StowageInstance

CFG = load_config("stow/configs/srl/s1000_cargo.yaml")
CASES = seed_list(CFG["instances"]["eval"])
CONFIG = CFG["environment"]


@lru_cache(maxsize=1)
def source(case):
    env = CargoStowageEnv(CONFIG)
    env.reset(seed=case)
    inst = env.inst
    # Reconstruct the feasible packing used to generate the original S1000 cargo.
    # This is used to assign labels only. No placement decisions consult it.
    ref = np.asarray(random_plan(inst, np.random.default_rng(case + 5_000_000)))
    assert np.array_equal(inst.group[ref], inst.slot_group)
    assert np.array_equal(np.sort(ref), np.arange(1000))
    assert np.all(env.powered | ~env.needs_power[ref])
    assert np.max(np.bincount(inst.slot_stack, weights=env.mass_t[ref])) <= env.limit_t
    assert np.isin(np.bincount(inst.slot_stack, weights=inst.size[ref]), [0, 5]).all()
    return env, ref


def template(case, groups):
    original, ref = source(case)
    env = deepcopy(original)
    old = original.inst
    assert 200 % groups == 0 and env.n_vessel_stacks == 200
    # Each new class occupies an integer number of complete stacks.
    slot_groups = old.slot_stack // (200 // groups)
    labels = np.empty_like(old.group)
    labels[ref] = slot_groups
    if groups in (40, 20):
        np.testing.assert_array_equal(labels, old.group // (40 // groups))
    env.group_num = groups
    env.yard_state[old._occupied_at_reset, GRP] = labels
    env.vessel_state[old.slot_sequence, GRP] = slot_groups
    env.available_groups = np.unique(labels)
    env.inst = inst = StowageInstance.from_env(env, old.slot_sequence)
    np.testing.assert_array_equal(inst.group[ref], inst.slot_group)
    np.testing.assert_array_equal(np.bincount(inst.group), np.full(groups, 1000 // groups))
    for key in ("stack", "tier0", "size", "slot_coords", "slot_stack", "slot_sequence"):
        np.testing.assert_array_equal(getattr(inst, key), getattr(old, key))
    for key in ("mass_t", "needs_power", "powered"):
        np.testing.assert_array_equal(getattr(env, key), getattr(original, key))
    env.cargo_mask = env.mask_type(inst, env.mass_t, env.needs_power, env.powered, env.limit_t)
    env._valid = None
    fits = (inst.group[:, None] == inst.slot_group) & (~env.needs_power[:, None] | env.powered)
    env._first = fits.argmax(axis=1)
    env._last = inst.horizon - 1 - fits[:, ::-1].argmax(axis=1)
    return env


class MatchedCargo(CargoStowageEnv):
    """Restore a fresh copy at reset. Count legal candidates before each physical load."""

    def __init__(self, initial):
        super().__init__(dict(CONFIG, group_num=initial.group_num))
        self.initial = initial

    def _reset(self):
        if self.seed != self.initial.seed:
            raise ValueError("This instance was prepared for a different seed")
        self.__dict__.update(deepcopy(self.initial.__dict__))
        self.choices = []

    def _process_shifters(self, action, vessel_slot):
        self.choices.append(len(self._get_valid_yard_actions()))
        return super()._process_shifters(action, vessel_slot)
