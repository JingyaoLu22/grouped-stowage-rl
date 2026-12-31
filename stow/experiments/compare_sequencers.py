"""Policies on loading sequences they were not trained on (S2 with the extra cargo rules).

    .venv/bin/python stow/experiments/compare_sequencers.py --out results/sequencers \
        --runs runs/baselines_rules/isq_lr0.0003_k4_s0 runs/sequencers/*/isq_lr0.0003_k4_s?

The regime of a run follows from the sequencer it was trained with (`environment.cargo.sequencer`):

    zero-shot    trained on layer, the default, and tested on every sequencer
    mixed        trained on one of the four strategies per episode, and tested on every sequencer
    specialised  trained on the test sequencer itself; for layer these are the zero-shot runs

A test case has the same yard, cargo and vessel under every sequencer. Its optimum does change, so it is
solved again and methods are compared by their gap. loss = zero-shot gap minus specialised gap.
Every plan is replayed in the simulator and checked against all rules. Pass exactly one learning rate
per method and group size, chosen on validation cases beforehand.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import copy
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from compare_baselines import evaluate, greedy_rows, interval, read_run
from compare_rules import milp_case
from group_assign.config import load_config
from group_assign.sequencer import STRATEGIES


def with_sequencer(env_cfg, name):
    cfg = copy.deepcopy(env_cfg)
    cfg["cargo"]["sequencer"] = name
    return cfg


def policy_job(job):
    info, name, seeds = job
    cfg = dict(info["cfg"], environment=with_sequencer(info["cfg"]["environment"], name))
    return [
        {**row, "trained_on": info["trained_on"], "sequencer": name}
        for row in evaluate((dict(info, cfg=cfg), seeds))
    ]


def milp_job(job):
    env_cfg, name, seed = job
    value, proven, _ = milp_case(with_sequencer(env_cfg, name), seed)
    return name, seed, value, proven


def greedy_job(job):
    env_cfg, name, seeds = job
    return greedy_rows(with_sequencer(env_cfg, name), seeds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sequencers", nargs="+", default=list(STRATEGIES))
    ap.add_argument("--start", type=int, default=2000000)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("results/sequencers"))
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.count))
    env_cfg = load_config("scenario_s2_rules.yaml")["environment"]
    expected = json.loads(json.dumps(env_cfg))

    groups = defaultdict(list)
    for run in args.runs:
        info = read_run(run)
        scenario = copy.deepcopy(info["cfg"]["environment"])
        info["trained_on"] = scenario["cargo"].pop("sequencer", "layer")
        if scenario != expected:
            raise ValueError(f"{run} was trained on another scenario")
        groups[info["method"], info["k"], info["trained_on"]].append(info)
    for key, infos in groups.items():
        if len({i["lr"] for i in infos}) > 1 or len({i["seed"] for i in infos}) < len(infos):
            raise ValueError(f"{key}: pass one learning rate and each training seed once")

    jobs = [
        (info, name, seeds)
        for (_, _, trained_on), infos in groups.items()
        for info in infos
        for name in args.sequencers
        if trained_on in ("layer", "mixed", name)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        policy = pool.map(policy_job, jobs)
        greedy = pool.map(greedy_job, [(env_cfg, n, seeds) for n in args.sequencers])
        milp = pool.map(milp_job, [(env_cfg, n, s) for n in args.sequencers for s in seeds], chunksize=8)
        df = pd.DataFrame([row for rows in policy for row in rows])
        greedy = {n: np.array([rows[s] for s in seeds]) for n, rows in zip(args.sequencers, greedy)}
        milp = {(name, seed): (value, proven) for name, seed, value, proven in milp}
    optimum = {n: np.array([milp[n, s][0] for s in seeds]) for n in args.sequencers}
    df["optimum"] = [milp[n, s][0] for n, s in zip(df["sequencer"], df["case"])]
    if (df["reshuffles"] < df["optimum"]).any() or any((greedy[n] < optimum[n]).any() for n in optimum):
        raise RuntimeError("A policy beat the MILP optimum")
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "cases.csv", index=False)

    gaps = {}  # (method, k, trained on, tested on) -> [training seed, case]
    for key, part in df.groupby(["method", "k", "trained_on", "sequencer"]):
        table = part.pivot(index="seed", columns="case", values="reshuffles")[seeds].to_numpy()
        gaps[key] = table - optimum[key[3]]

    rng = np.random.default_rng(42)

    def stats(table):
        mean, lo, hi = interval(table, rng)
        return {"mean": mean, "ci95": [lo, hi], "training_seeds": len(table)}

    summary = {"cases": len(seeds), "sequencers": {}}
    columns = ("zero-shot", "mixed", "specialised", "loss")
    for name in args.sequencers:
        entry = summary["sequencers"][name] = {
            "optimum": float(optimum[name].mean()),
            "proven_optimal": float(np.mean([milp[name, s][1] for s in seeds])),
            "greedy": stats((greedy[name] - optimum[name])[None]),
            "methods": {},
        }
        print(
            f"\n{name}: optimum {entry['optimum']:.2f}, greedy gap {entry['greedy']['mean']:.2f}\n"
            f"  {'mean gap [95% CI]':10s}" + "".join(f"{c:>22s}" for c in columns)
        )
        for method, k in sorted({key[:2] for key in groups}):
            tables = {
                "zero-shot": gaps.get((method, k, "layer", name)),
                "mixed": gaps.get((method, k, "mixed", name)),
                "specialised": gaps.get((method, k, name, name)),
            }
            zero, special = tables["zero-shot"], tables["specialised"]
            if zero is not None and special is not None and zero.shape == special.shape and name != "layer":
                tables["loss"] = zero - special
            row = entry["methods"][f"{method} K={k}"] = {
                c: stats(t) for c, t in tables.items() if t is not None
            }
            cells = [
                f"{row[c]['mean']:.2f} [{row[c]['ci95'][0]:.2f}, {row[c]['ci95'][1]:.2f}]" if c in row else "--"
                for c in columns
            ]
            print(f"  {method + f' K={k}':17s}" + "".join(f"{c:>22s}" for c in cells))
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
