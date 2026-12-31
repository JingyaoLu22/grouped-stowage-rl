"""Loading sequences other than the default: same instance, exact masks, MILP agreement and all policies' views."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import copy
import json
import tempfile
import unittest

import numpy as np
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan
from group_assign.cargo_milp import CargoModel
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig
from group_assign.heuristics import execute_plan
from group_assign.instance import plan_shifters
from srl_assign.group_state import CargoStageEnv, SRLGroupEnv

NAMES = ("layer", "layer-side", "column", "column-side")


def config(sequencer=None):
    cfg = copy.deepcopy(load_config("scenario_s2_rules.yaml")["environment"])
    if sequencer is not None:
        cfg["cargo"]["sequencer"] = sequencer
    return cfg


def fresh(sequencer, seed):
    env = make_stowage_env(config(sequencer))
    env.reset(seed=seed)
    return env


def model(env):
    return CargoModel(
        env.inst,
        mass_t=env.mass_t,
        needs_power=env.needs_power,
        powered=env.powered,
        limit_t=env.limit_t,
        rules=env.rules,
    )


def random_load(env, rng):
    plan = []
    while env.current_vessel_slot is not None:
        a = int(rng.choice(env._get_valid_yard_actions()))
        plan.append(int(env.yard_ids[a]))
        env.step(a)
    check_plan(env, plan)
    return plan


class SequencerTest(unittest.TestCase):
    def test_orders(self):
        coords = {n: fresh(n, 2000000).inst.slot_coords.tolist() for n in NAMES}
        self.assertEqual(coords["layer"], fresh(None, 2000000).inst.slot_coords.tolist())
        middle, side = [1, 2, 3, 4, 5], [5, 3, 1, 2, 4]  # row 1 is in the middle of the ship
        for name, rows in (("layer", middle), ("layer-side", side)):
            expected = [[b, r, t] for b in (1, 3, 5) for t in (1, 2, 3) for r in rows]
            self.assertEqual(coords[name], expected)
        for name, rows in (("column", middle), ("column-side", side)):
            expected = []
            for b in (1, 3, 5):
                expected += [[b, r, t] for r in rows for t in (1, 2)] + [[b, r, 3] for r in side]
            self.assertEqual(coords[name], expected)

    def test_side_follows_the_drawing(self):
        env = fresh("layer-side", 2000000)
        self.assertEqual(env.inst.slot_coords[:5, 1].tolist(), env._get_row_order(5, is_vessel=True))

    def test_mixed_draws_every_strategy_reproducibly(self):
        known = {str(fresh(n, 2000000).inst.slot_coords.tolist()): n for n in NAMES}
        drawn = [known[str(fresh("mixed", s).inst.slot_coords.tolist())] for s in range(40)]
        self.assertEqual(set(drawn), set(NAMES))
        self.assertEqual(drawn[7], known[str(fresh("mixed", 7).inst.slot_coords.tolist())])

    def test_same_instance_for_every_sequencer(self):
        # Only the order may change. A loading allowed under one order is allowed under every other.
        rng = np.random.default_rng(1)
        for seed in range(2000000, 2000006):
            envs = {n: fresh(n, seed) for n in NAMES}
            base = envs["layer"]
            by_slot = {}
            for n, env in envs.items():
                np.testing.assert_array_equal(env.yard_state, base.yard_state)
                np.testing.assert_array_equal(env.vessel_state, base.vessel_state)
                np.testing.assert_array_equal(env.mass_t, base.mass_t)
                np.testing.assert_array_equal(env.needs_power, base.needs_power)
                r, i = env.rules, env.inst
                for field in ("weight_class", "high_cube", "hc_cap", "pallet_wide", "deck_req", "priority"):
                    np.testing.assert_array_equal(getattr(r, field), getattr(base.rules, field))
                order = np.argsort(i.slot_sequence)
                per_position = (env.powered, r.slot_class, r.deck, r.wide, r.stack_of, i.slot_stack, i.slot_group)
                by_slot[n] = [np.asarray(a)[order] for a in per_position]
                for a, b in zip(by_slot[n], by_slot["layer"]):
                    np.testing.assert_array_equal(a, b)
            box_in = dict(zip(base.inst.slot_sequence, random_load(base, rng)))
            for n in NAMES[1:]:
                plan = [box_in[s] for s in envs[n].inst.slot_sequence]
                execute_plan(envs[n], envs[n].inst, plan)  # raises if the mask rejects a box
                check_plan(envs[n], plan)

    def test_mask_is_exact(self):
        rng = np.random.default_rng(5)
        for name in NAMES[1:]:
            env, plan, t = fresh(name, 1000003), [], 0
            while env.current_vessel_slot is not None:
                if t % 5 == 0:
                    legal = set(env.cargo_mask.allowed(t))
                    present = set(env.yard_ids[env.yard_ids >= 0].tolist())
                    for c in present & set(np.flatnonzero(env.inst.group == env.inst.slot_group[t]).tolist()):
                        trial = model(env)
                        for u, box in enumerate(plan):
                            trial.fix(u, box)
                        feasible = c in trial.candidates[t]
                        if feasible:
                            trial.fix(t, c)
                            try:
                                trial.solve(time_limit=20)
                            except RuntimeError:
                                feasible = False
                        self.assertEqual(feasible, c in legal, (name, t, c))
                a = int(rng.choice(env._get_valid_yard_actions()))
                plan.append(int(env.yard_ids[a]))
                env.step(a)
                t += 1

    def test_milp_replays(self):
        rng = np.random.default_rng(2)
        for name in NAMES[1:]:
            for seed in range(2000000, 2000004):
                env = fresh(name, seed)
                sol, value, bound = model(env).solve()
                plan = [sol[t] for t in range(env.inst.horizon)]
                self.assertEqual(execute_plan(env, env.inst, plan)["total_shifters"], value)
                check_plan(env, plan)
                self.assertEqual((value, value), (bound, plan_shifters(env.inst, plan)))
                env.reset(seed=seed)
                random_load(env, rng)
                self.assertLessEqual(value, env.total_shifters)

    def test_group_views(self):
        # Groups that share a vessel stack: ISQ stages follow the joint actions and see the space left.
        rng = np.random.default_rng(4)
        shared = 0
        for name in NAMES:
            for k in (1, 4):
                gcfg = GroupEnvConfig(group_size=k, lookahead_slots=4 - k, gamma=0.203, discount_mode="per_group")
                joint_env, env = SRLGroupEnv(config(name), gcfg), CargoStageEnv(config(name), gcfg)
                group, obs, done, plan = joint_env.reset(2000002), env.reset(2000002), False, []
                while not done:
                    plans, prefix = group["joint"], []
                    positions, base = list(env.group_positions), env.base
                    for j, q in enumerate(positions):
                        match = (plans[:, :j] == np.array(prefix, dtype=int)).all(1)
                        np.testing.assert_array_equal(np.flatnonzero(obs["mask"]), np.unique(plans[match, j]))
                        stack = base.inst.slot_stack
                        done_there = [(u, c) for u, c in enumerate(plan + prefix) if stack[u] == stack[q]]
                        shared += any(u >= positions[0] for u, _ in done_there)
                        left = base.limit_t - sum(base.mass_t[c] for _, c in done_there)
                        cubes = sum(base.rules.high_cube[c] and not base.rules.deck[u] for u, c in done_there)
                        # Slot features: 16 + 4 for sizes, power, mass left, 4 rule features, high-cube room.
                        self.assertAlmostEqual(float(obs["slot"][j, 21]), left / base.limit_t, places=5)
                        room = (base.rules.hc_cap[stack[q]] - cubes) / 3
                        self.assertAlmostEqual(float(obs["slot"][j, 26]), room, places=5)
                        prefix.append(int(rng.choice(np.flatnonzero(obs["mask"]))))
                        res = env.step(prefix[-1])
                        obs = res.obs
                    plan += prefix
                    sel = np.full(k, -1)
                    sel[: len(prefix)] = prefix
                    group, reward, discount, done, _ = joint_env.step_group(sel)
                    self.assertEqual((reward, discount, done), (res.reward, res.discount, res.done))
                check_plan(env.base, plan)
        self.assertGreater(shared, 20)

    def test_client_file(self):
        coords = fresh("column-side", 2000000).inst.slot_coords.tolist()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "client.json"
            path.write_text(json.dumps(coords))
            env = fresh(f"file:{path}", 2000009)
            self.assertEqual(env.inst.slot_coords.tolist(), coords)
            random_load(env, np.random.default_rng(0))
            for bad in (coords[:-1], coords[::-1], coords[:-1] + coords[:1], coords[:-1] + [[9, 1, 1]]):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    fresh(f"file:{path}", 2000009)


if __name__ == "__main__":
    unittest.main()
