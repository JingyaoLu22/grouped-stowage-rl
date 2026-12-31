"""Frozen model comparison for the same cases across pre-stow class counts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import csv
import fcntl
from time import perf_counter

import numpy as np
import torch
from eval_srl_transfer import checkpoints, evaluate
from group_assign.instance import forced_shifters
from s1000_groups_matched import CASES, CONFIG, GRP, MatchedCargo, template
from srl_assign.fast_actor import wrap

OUT = Path("results/srl_1000_groups")
BASE = Path("results/srl_1000/paired_test.csv")


def checked(actor):
    """Compare the selected-row inference with the unmodified model at three decisions."""
    fast = wrap(actor)
    step = 0

    def infer(obs):
        nonlocal step
        out = fast(obs)
        if step in (0, 500 // actor.K, 1000 // actor.K - 1):
            ref = actor(obs)
            torch.testing.assert_close(out, ref, rtol=0, atol=1e-4)
        step += 1
        return out

    return infer


def run(case, groups, reference=False):
    start = perf_counter()
    initial = template(case, groups)
    inst = initial.inst
    lower = forced_shifters(inst)
    blocks = int(1 + np.count_nonzero(np.diff(inst.slot_group)))
    cfg = dict(CONFIG, group_num=groups)
    models = [(1, -1, None, None), *checkpoints(cfg, CASES)]
    with BASE.open() as f:
        baseline = {
            (r["method"], int(r["training_seed"])): int(r["shifters"])
            for r in csv.DictReader(f)
            if int(r["case"]) == case
        }
    target = OUT / f"g{groups}_{case}.csv"
    done = set()
    if target.exists():
        with target.open() as f:
            for r in csv.DictReader(f):
                assert int(r["groups"]) == groups and int(r["case"]) == case
                done.add((r["method"], int(r["training_seed"])))
    with target.open("a", newline="") as f:
        for k, seed, env, actor in models:
            key = ("greedy" if actor is None else f"K{k}", seed)
            if key in done:
                continue
            base = MatchedCargo(initial)
            if env is None:
                env = base
            else:
                env.base = base
                if not reference:
                    actor = checked(actor)
            row = evaluate(case, k, seed, env, actor)
            if groups == 40 and row["shifters"] != baseline[key]:
                raise RuntimeError(f"Different baseline score {case} {key} {row} vs {baseline[key]}")
            counts = np.asarray(base.choices)
            assert len(counts) == 1000 and counts.min() >= 1 and row["shifters"] >= lower
            assert np.array_equal(base.vessel_state[inst.slot_sequence, GRP], inst.slot_group)
            row.update(
                groups=groups,
                blocks=blocks,
                group_bound=lower,
                mean_legal=counts.mean(),
                forced=int((counts == 1).sum()),
                max_legal=counts.max(),
            )
            w = csv.DictWriter(f, fieldnames=row)
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)
            f.flush()
            print(groups, case, key, row["shifters"], round(row["elapsed_s"], 2), flush=True)
    print("verified", groups, case, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int, choices=range(len(CASES)))
    p.add_argument("--groups", type=int, nargs="+", default=[25, 20, 40])
    p.add_argument("--reference", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for count in args.groups:
        case = CASES[args.index]
        with (OUT / f"g{count}_{case}.csv").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(case, count, args.reference)
