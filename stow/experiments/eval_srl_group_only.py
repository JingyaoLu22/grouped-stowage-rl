"""Frozen SRL control with group matching only. Keep the four-slot context and zero absent features."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv

import numpy as np
import torch
from group_assign.config import load_config
from group_assign.group_env import GroupEnvConfig, feature_dims
from group_assign.instance import plan_shifters
from srl_assign.agent import load_actor
from srl_assign.evaluation import greedy_action
from srl_assign.group_state import SRLGroupEnv


def evaluate(actor, env, case):
    obs = env.reset(case)
    plan = []
    while obs is not None:
        # Match the input width and normalization used in the S2 cargo checkpoints.
        # The underlying group-only environment has no size, mass or power checks.
        obs["slot"][:, 11] *= env.cfg.group_size / env.n_context
        for key, width in zip(("cont", "slot", "glob"), feature_dims(True, True)):
            x = obs[key]
            padding = [(0, 0)] * (x.ndim - 1) + [(0, width - x.shape[-1])]
            obs[key] = np.pad(x, padding)
        sel = greedy_action(actor, obs, torch.device("cpu"))
        plan.extend(int(i) for i in sel if i >= 0)
        obs, _, _, _, _ = env.step_group(sel)
    inst = env.inst
    if (
        sorted(plan) != list(range(inst.horizon))
        or not np.array_equal(inst.group[plan], inst.slot_group)
        or plan_shifters(inst, plan) != env.base.total_shifters
    ):
        raise RuntimeError("Group-only replay failed")
    return int(env.base.total_shifters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--scenario", choices=["s2", "s5i"], default="s5i")
    args = parser.parse_args()
    torch.set_num_threads(1)
    target = Path("results/srl_200") / f"group_only_{args.scenario}.csv"
    target.parent.mkdir(exist_ok=True, parents=True)
    env_cfg = load_config(f"scenario_{args.scenario}.yaml")["environment"]
    models = []
    for k in (1, 2, 4):
        for seed in range(3):
            actor, meta, _ = load_actor(f"runs/srl_cargo/k{k}_s{seed}/model.pt")
            cfg = GroupEnvConfig(**dict(meta["group_env"], sequencer="ordered:bay,tier,row"))
            models.append((k, seed, actor, SRLGroupEnv(env_cfg, cfg)))
    cases = list(range(3000000, 3000000 + args.count))
    if target.exists():
        with target.open() as f:
            done = {int(r["case"]) for r in csv.DictReader(f)}
        cases = [c for c in cases if c not in done]
    with target.open("a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["case", "boxes"] + [f"k{k}_s{s}" for k, s, *_ in models])
        for case in cases:
            scores = [evaluate(actor, env, case) for _, _, actor, env in models]
            writer.writerow([case, env_cfg["num_containers"], *scores])
            f.flush()
            if (case + 1) % 5 == 0:
                print(f"{args.scenario}: finished case {case}", flush=True)


if __name__ == "__main__":
    main()
