"""Train Structured RL (SRL) for group assignment.

Run from the repository root; configs are merged left to right:

    uv run stow/train_srl.py \
        --config stow/configs/srl/s2.yaml stow/configs/srl/base.yaml stow/configs/srl/nets_rel.yaml \
        --set group_env.group_size=4 --set srl.seed=0 --out runs/srl/s2_K4_s0

Add stow/configs/srl/diffusion.yaml as the last config to train the diffusion policy (RL-D2) instead.

A run directory contains run_config.json, curve.csv (validation instances), diagnostics.csv,
checkpoints/, best_val.pt, model.pt (final step) and summary.json. `--resume` continues from
resume.pt if it exists. Test instances (seeds 1,000,000-1,000,049) are never touched here;
use eval_srl.py for them.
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

from diffusion_assign.agent import DiffusionAgent, DiffusionConfig
from group_assign.config import build_config, check_disjoint, compose_config, seed_list
from group_assign.group_env import GroupEnvConfig
from srl_assign.agent import SRLAgent, SRLConfig
from srl_assign.group_state import SRLGroupEnv
from srl_assign.nets import n_params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = compose_config(args.config, args.set)
    for split in ("val", "eval"):
        if split in cfg["instances"]:
            warn = check_disjoint(cfg["instances"]["train"], seed_list(cfg["instances"][split]))
            if warn:
                raise SystemExit(f"{split}: {warn}")

    if os.path.exists(os.path.join(args.out, "summary.json")):
        raise SystemExit(f"{args.out} already holds a finished run; choose another --out")
    env = SRLGroupEnv(cfg["environment"], build_config(GroupEnvConfig, cfg.get("group_env", {})))
    settings = cfg.get("srl", {})
    if cfg.get("algorithm") == "diffusion":  # RL-D2: same critic, replay and budget, other actor
        settings = {**settings, **cfg.get("diffusion", {})}
        agent_cls, config_cls = DiffusionAgent, DiffusionConfig
    else:
        agent_cls, config_cls = SRLAgent, SRLConfig
    agent = agent_cls(env, cfg["nets"], build_config(config_cls, settings), cfg["instances"], args.out, cfg)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(
            {
                "config": cfg,
                "argv": sys.argv,
                "parameters": {"actor": n_params(agent.actor), "critic": n_params(agent.critic)},
                "hardware": {
                    "platform": platform.platform(),
                    "torch": torch.__version__,
                    "threads": args.threads,
                },
            },
            f,
            indent=2,
            default=str,
        )
    if args.resume and os.path.exists(os.path.join(args.out, "resume.pt")):
        agent.load_resume()
        print(f"resumed at {agent.n_assign} assignments", flush=True)
    print(
        f"K={env.cfg.group_size} actor={cfg['nets']['actor']} ({n_params(agent.actor)}) "
        f"critic={cfg['nets']['critic']} ({n_params(agent.critic)}) out={args.out}",
        flush=True,
    )
    s = agent.train()
    print(
        f"done: final val={s['final_val_shifters']} best val={s['best_val_shifters']} "
        f"train_time={s['train_time_s']:.0f}s solver={s['solver_time_s']:.0f}s ({s['solver_calls']} calls)",
        flush=True,
    )


if __name__ == "__main__":
    main()
