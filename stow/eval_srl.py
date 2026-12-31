"""Evaluate trained SRL actors (deterministic, no perturbation) on held-out instances.

    uv run stow/eval_srl.py --runs runs/srl/s2_K4_s0 runs/srl/s2_K4_s1 \
        --split test --checkpoint model.pt --out results/srl/s2_test

`--split val` uses instances.val of the run's own config, `test` uses instances.eval. The rows
have the same columns as eval_group.py (method, seed, shifters, ...) so both can be joined.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch

# Module execution starts one directory above the STOW packages.
if __package__:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from group_assign.config import apply_overrides, seed_list
from group_assign.group_env import GroupEnvConfig
from srl_assign.agent import load_actor
from srl_assign.evaluation import run_srl_policy
from srl_assign.group_state import SRLGroupEnv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--checkpoint", default="model.pt")
    ap.add_argument(
        "--set", action="append", default=[], help="override the run config (e.g. another scenario)"
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rows, summary = [], {}
    for run in args.runs:
        actor, _, _ = load_actor(os.path.join(run, args.checkpoint))
        with open(os.path.join(run, "run_config.json")) as f:
            cfg = apply_overrides(json.load(f)["config"], args.set)
        seeds = seed_list(cfg["instances"]["val" if args.split == "val" else "eval"])
        env = SRLGroupEnv(cfg["environment"], GroupEnvConfig(**cfg["group_env"]))
        res = run_srl_policy(env, actor, seeds)
        label = f"srl:{os.path.basename(os.path.normpath(run))}"
        rows += [{"method": label, **r} for r in res["rows"]]
        summary[label] = {k: v for k, v in res.items() if k != "rows"}
        s = res["shifters"]
        print(
            f"{label:42s} {s['mean']:7.2f} (std {s['std']:.2f}) done={res['completion_rate']:.2f} "
            f"feasible={res['feasible_action_rate']:.2f} policy={res['policy_time_s'] * 1000:.1f} ms/instance",
            flush=True,
        )
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "per_instance.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(
                {"split": args.split, "checkpoint": args.checkpoint, "runs": args.runs, "summary": summary},
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
