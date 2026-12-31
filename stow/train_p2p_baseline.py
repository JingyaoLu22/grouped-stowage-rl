"""Train a point-to-point SB3 baseline, with an optional shared action scorer for cargo.

    uv run stow/train_p2p_baseline.py --config scenario_s2.yaml algo_p2p_ppo.yaml \
        --set p2p.seed=0 --out runs/group/s2_p2p_ppo_s0

Use `stow/train_spge.py` for the multi-crane SPAEC training protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

# Module execution starts one directory above the STOW packages.
if __package__:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.stowage_size import make_stowage_env
from group_assign.config import compose_config, make_seed_sampler, seed_list
from group_assign.dqn import _write_csv
from group_assign.sb3_baseline import EvalOnSeeds, ReseedOnReset, algo_registry, evaluate_sb3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (recorded for timing)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = compose_config(args.config, args.set)
    p2p = cfg["p2p"]
    out = args.out or os.path.join(cfg.get("output_dir", "runs/group"), cfg.get("name", "p2p"))
    os.makedirs(out, exist_ok=True)

    seed = int(p2p.get("seed", 0))
    rng = np.random.default_rng(seed)
    env_cfg = dict(cfg["environment"])
    train_env = ReseedOnReset(make_stowage_env(env_cfg), make_seed_sampler(cfg["instances"]["train"], rng))
    hp = dict(p2p.get("hyperparameters", {}))
    pk = dict(hp.pop("policy_kwargs", {}) or {})
    if "activation_fn" in pk:
        pk["activation_fn"] = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[pk["activation_fn"]]
    algo_cls = algo_registry()[p2p["algorithm"]]
    policy = "MlpPolicy"
    if p2p.get("policy", "mlp") == "shared":
        from group_assign.cargo_policy import CandidatePolicy

        if p2p["algorithm"] != "ppo" or env_cfg.get("cargo") is None:
            raise ValueError("The shared policy requires PPO and candidate observations from the cargo env")
        policy = CandidatePolicy
    elif p2p.get("policy", "mlp") != "mlp":
        raise ValueError(f"Unknown point-to-point policy {p2p['policy']}")
    model = algo_cls(policy, train_env, verbose=0, seed=seed, policy_kwargs=pk or None, **hp)
    n_params = sum(p.numel() for p in model.policy.parameters())

    log = []
    eval_seeds = seed_list(cfg["instances"]["eval"])
    cb = EvalOnSeeds(env_cfg, eval_seeds, int(p2p.get("eval_every", 5000)), log)
    t0 = time.perf_counter()
    model.learn(total_timesteps=int(p2p["total_timesteps"]), callback=cb)
    train_wall = time.perf_counter() - t0 - cb.eval_time
    final = evaluate_sb3(model, env_cfg, eval_seeds)
    log.append(
        {
            "physical_assignments": int(model.num_timesteps),
            "decision_steps": int(model.num_timesteps),
            "wall_time_s": round(train_wall, 3),
            "eval_mean_shifters": final["shifters"]["mean"],
            "eval_std_shifters": final["shifters"]["std"],
            "eval_median_shifters": final["shifters"]["median"],
            "eval_ci95_low": final["shifters"]["ci95_low"],
            "eval_ci95_high": final["shifters"]["ci95_high"],
            "eval_completion": final["completion_rate"],
        }
    )
    _write_csv(os.path.join(out, "eval.csv"), log)
    model.save(os.path.join(out, "model.zip"))
    summary = {
        "config": cfg,
        "parameters": n_params,
        "train_wall_s": train_wall,
        "final_eval": final,
        "hardware": {"platform": platform.platform(), "torch": torch.__version__},
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    s = final["shifters"]
    print(
        f"final eval ({p2p['algorithm']}, {n_params} params): mean shifters {s['mean']:.2f} "
        f"(95% CI {s['ci95_low']:.2f}-{s['ci95_high']:.2f}), completion {final['completion_rate']:.2f}, "
        f"train wall {train_wall:.0f}s"
    )


if __name__ == "__main__":
    main()
