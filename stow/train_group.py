"""Train the group-assignment policy (ISQ, a masked group DQN) under a fixed slot sequencer.

Run from the repository root, composing configs left to right:

    uv run stow/train_group.py --config scenario_s2.yaml algo_group_dqn.yaml \
        --set group_env.group_size=4 --set dqn.seed=0 --out runs/group/s2_dqn_K4_s0

`group_env.group_size=1` recovers single-assignment decisions (one commit per
selection) with the same encoder and learner.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys

import torch

# Module execution starts one directory above the STOW packages.
if __package__:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from group_assign.config import build_config, check_disjoint, compose_config, seed_list
from group_assign.dqn import DQNConfig, GroupDQN
from group_assign.group_env import GroupAssignmentEnv, GroupEnvConfig
from srl_assign.group_state import CargoStageEnv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config", nargs="+", required=True, help="YAML files (configs/group/), merged left to right"
    )
    ap.add_argument("--set", action="append", default=[], help="override, e.g. group_env.group_size=8")
    ap.add_argument("--out", default=None, help="output directory (default: <output_dir>/<name>)")
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (recorded for timing)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = compose_config(args.config, args.set)
    algo = cfg.get("algorithm", "dqn")
    genv_cfg = build_config(GroupEnvConfig, cfg.get("group_env", {}))
    out = args.out or os.path.join(cfg.get("output_dir", "runs/group"), cfg.get("name", "run"))

    warn = check_disjoint(cfg["instances"]["train"], seed_list(cfg["instances"]["eval"]))
    if warn:
        print(f"WARNING: {warn} (expected only for the single-instance protocol)")

    env_cls = CargoStageEnv if cfg["environment"].get("cargo") else GroupAssignmentEnv
    env = env_cls(cfg["environment"], genv_cfg)
    net_kwargs = cfg.get("network", {})
    if algo == "dqn":
        learner = GroupDQN(
            env, net_kwargs, build_config(DQNConfig, cfg.get("dqn", {})), cfg["instances"], out
        )
    else:
        raise ValueError(f"algorithm must be dqn, got {algo}")

    os.makedirs(out, exist_ok=True)
    meta = {
        "config": cfg,
        "argv": sys.argv,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "parameters_at_init": learner.net.parameter_counts(),
    }
    with open(os.path.join(out, "run_config.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(
        f"algorithm={algo} K={genv_cfg.group_size} params={learner.net.parameter_counts()} out={out}",
        flush=True,
    )
    summary = learner.learn()
    fe = summary["final_eval"]["shifters"]
    print(
        f"final eval: mean shifters {fe['mean']:.2f} (95% CI {fe['ci95_low']:.2f}-{fe['ci95_high']:.2f}), "
        f"completion {summary['final_eval']['completion_rate']:.2f}, wall {summary['wall_time_s']:.0f}s"
    )


if __name__ == "__main__":
    main()
