"""Frozen 45-box SRL actors (K = 1, 2, 4) and greedy on a 10,000-container cargo vessel.

    uv run --locked python stow/experiments/s10000_run.py CASE METHOD [SEED]

METHOD is greedy, K1, K2 or K4. One CSV row is appended per finished rollout. A K = 1 rollout
takes about 15 minutes on one core, so run several processes side by side.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv
import fcntl
from time import perf_counter

import torch
from envs.stowage_size import make_stowage_env
from eval_srl_transfer import RUNS, evaluate
from group_assign.config import check_disjoint, load_config
from group_assign.group_env import GroupEnvConfig
from srl_assign.agent import load_actor
from srl_assign.fast_actor import wrap
from srl_assign.group_state import SRLGroupEnv

OUT = Path("results/srl_10000")
CASES = list(range(5000000, 5000005))


def config():
    """S10000 (50 x 25 x 8, 400 classes) with the per-tier mass limit and cargo ratios of S1000."""
    env = load_config("scenario_s10000.yaml")["environment"]
    env.update(container_sizes=True, forty_fraction=0.3)
    env["cargo"] = dict(stack_limit_t=144, active_reefers=1100, powered_slots=1800, mask="chain")
    return env


def model(cfg, k, seed):
    actor, meta, _ = load_actor(RUNS / f"k{k}_s{seed}" / "model.pt")
    splits = meta["config"]["instances"]
    if any(check_disjoint(splits[key], CASES) for key in ("train", "val", "eval")):
        raise ValueError("Checkpoint data overlaps the test cases")
    group = GroupEnvConfig(**meta["group_env"])
    if (meta["environment"]["num_containers"], group.group_size, meta["srl"]["seed"]) != (45, k, seed):
        raise ValueError("Unexpected checkpoint")
    return SRLGroupEnv(cfg, group), actor


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("case", type=int)
    parser.add_argument("method", choices=["greedy", "K1", "K2", "K4"])
    parser.add_argument("seed", type=int, nargs="?", default=-1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = config()
    start = perf_counter()
    if args.method == "greedy":
        k, env, actor = 1, make_stowage_env(cfg), None
    else:
        k = int(args.method[1])
        env, actor = model(cfg, k, args.seed)
        actor = wrap(actor)  # the full 10,000-token attention does not fit in memory
    row = evaluate(args.case, k, args.seed, env, actor)  # checks every rule and the cost
    row["total_s"] = perf_counter() - start
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rollouts.csv").open("a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.DictWriter(f, fieldnames=row)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(row, flush=True)


if __name__ == "__main__":
    main()
