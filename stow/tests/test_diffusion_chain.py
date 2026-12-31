"""Verify lazy diffusion decoding against exhaustive cargo actions on the same small vessel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
from unittest.mock import patch

import numpy as np
import torch
from diffusion_assign.agent import build_actor
from diffusion_assign.denoiser import MASK
from diffusion_assign.diffusion import greedy_action
from group_assign.cargo import check_plan
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig
from srl_assign.group_state import SRLGroupEnv


class DiffusionChainTest(unittest.TestCase):
    def test_matches_explicit_actions_and_masks(self):
        for scenario in ("scenario_s2_cargo.yaml", "scenario_s2_rules.yaml"):
            with self.subTest(scenario=scenario):
                self._compare_rollout(load_config(scenario)["environment"])

    def _compare_rollout(self, cfg):
        explicit = SRLGroupEnv(cfg, GroupEnvConfig(group_size=4))
        lazy_cfg = dict(cfg, cargo=dict(cfg["cargo"], mask="chain"))
        lazy = SRLGroupEnv(lazy_cfg, GroupEnvConfig(group_size=4))
        torch.manual_seed(7)
        net = dict(d_model=16, n_heads=2, n_layers=1, ff=32)
        actor = build_actor(4, net, lazy.size_features, lazy.cargo_features).eval()
        logits = actor.logits

        def decode(obs):
            trace = []

            def record(ctx, x, t, allowed):
                trace.append((x.numpy().copy(), t.item(), allowed.numpy().copy()))
                return logits(ctx, x, t, allowed)

            with patch.object(actor, "logits", side_effect=record):
                action = greedy_action(actor, obs, torch.device("cpu"))
            return action, trace

        a, b = explicit.reset(2000000), lazy.reset(2000000)
        plan, out_of_order = [], False
        while b is not None:
            expected, ref = decode(a)
            actual, trace = decode(b)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(len(trace), len(ref))
            for (x, t, allowed), (y, u, other) in zip(trace, ref):
                np.testing.assert_array_equal(x, y)
                self.assertEqual(t, u)
                np.testing.assert_array_equal(allowed, other)
                out_of_order |= bool(np.any((x[..., :-1] == MASK) & (x[..., 1:] >= 0)))
            plan.extend(actual[actual >= 0].tolist())
            a = explicit.step_group(expected)[0]
            b = lazy.step_group(actual)[0]
        self.assertTrue(out_of_order)
        self.assertEqual(actual.tolist()[1:], [-1, -1, -1])
        check_plan(lazy.base, plan)


if __name__ == "__main__":
    unittest.main()
