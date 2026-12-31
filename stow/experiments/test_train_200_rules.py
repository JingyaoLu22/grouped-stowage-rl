"""Test the policies trained on 200 containers (run_train_200_rules.sh) on the 200 test vessels.

Final-step models only. Every plan is checked against all cargo rules. The optimum, greedy and Group
MILP come from results/rules_200/references.csv, the 45-box transfers and the window rule from
results/discounted_rules, all on the same vessels. Finished (run, case) rows are reused.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from compare_baselines import evaluate, read_run
from envs.stowage_size import make_stowage_env
from group_assign.cargo import check_plan
from group_assign.config import load_config

CFG = json.loads(json.dumps(load_config("scenario_200_rules.yaml")["environment"]))
FIELDS = ["run", "method", "k", "seed", "case", "reshuffles"]


def ppo_rows(run, cases):
    import torch
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    cfg = json.loads((run / "summary.json").read_text())["config"]
    assert cfg["environment"] == CFG and cfg["p2p"]["hyperparameters"]["gamma"] == 0.203
    model = MaskablePPO.load(run / "model.zip", device="cpu")
    env, out = make_stowage_env(CFG), []
    for s in cases:
        (obs, _), plan, done = env.reset(seed=s), [], False
        while not done:
            mask = np.asarray(env.action_masks(), dtype=bool)
            a = int(np.asarray(model.predict(obs, deterministic=True, action_masks=mask[None])[0]).reshape(-1)[0])
            plan.append(int(env.yard_ids[a]))
            obs, _, done, truncated, _ = env.step(a)
            assert not truncated
        check_plan(env, plan)
        out.append(int(env.total_shifters))
    return out


def job(args):
    run, cases = args
    run = Path(run)
    m = re.match(r"(ppo_short|ppo_long|isq|srl)(?:_lr[\d.]+_k(\d))?_s(\d+)$", run.name)
    method, k, seed = m[1], int(m[2] or 1), int(m[3])
    if method.startswith("ppo"):
        values = ppo_rows(run, cases)
    else:
        info = read_run(str(run))
        g = info["cfg"]["group_env"]
        assert info["cfg"]["environment"] == CFG
        assert g["gamma"] == 0.203 and g["discount_mode"] == "per_group" and g["group_size"] == k
        values = [r["reshuffles"] for r in evaluate((info, cases))]
    return [dict(zip(FIELDS, (run.name, method, k, seed, c, v))) for c, v in zip(cases, values)]


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs/rules_200_trained"))
    ap.add_argument("--out", type=Path, default=Path("results/rules_200_trained"))
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path, cases = a.out / "cases.csv", list(range(3000000, 3000000 + a.count))
    names = sorted(p.parent.name for p in a.runs.glob("*/summary.json"))
    done = {(r["run"], int(r["case"])) for r in read(path)} if path.exists() else set()
    jobs = []
    for i in range(0, len(cases), 10):
        for n in names:
            block = [c for c in cases[i : i + 10] if (n, c) not in done]
            if block:
                jobs.append((str(a.runs / n), block))
    with Pool(a.workers) as pool, path.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if f.tell() == 0:
            w.writeheader()
        for rows in pool.imap_unordered(job, jobs):
            w.writerows(rows)
            f.flush()

    ref = {int(r["case"]): r for r in read("results/rules_200/references.csv") if r["order"] == "layer"}
    opt = np.array([int(ref[c]["w200"]) for c in cases])
    table = {n: np.array([int(ref[c][col]) for c in cases])[None] for n, col in
             (("Full MILP", "w200"), ("Group MILP K=1", "w1"), ("Group MILP K=2", "w2"),
              ("Group MILP K=4", "w4"), ("greedy", "greedy"))}
    window = {int(r["case"]): int(r["reshuffles"]) for r in
              read("results/discounted_rules/window_rule_cases.csv") if r["size"] == "200"}
    table["window rule"] = np.array([window[c] for c in cases])[None]
    by = defaultdict(dict)
    for r in read(path):
        by[r["method"], int(r["k"]), int(r["seed"])][int(r["case"])] = int(r["reshuffles"])
    for m, k, s in sorted(by):
        key, row = f"{m} K={k}", np.array([by[m, k, s][c] for c in cases])[None]
        table[key] = np.vstack([table[key], row]) if key in table else row
    lines = [f"200 boxes, trained on 200 boxes, {len(cases)} test vessels",
             f"{'method':16s} {'mean':>8s} {'gap':>7s} {'optimal':>8s} {'vs greedy [95% CI, vessels]':>30s}  seeds"]
    rng = np.random.default_rng(42)
    for n, t in table.items():
        d = (t - table["greedy"]).mean(0)
        lo, hi = np.quantile(d[rng.integers(len(d), size=(5000, len(d)))].mean(1), [0.025, 0.975])
        assert (t >= opt).all()
        lines.append(f"{n:16s} {t.mean():8.3f} {(t - opt).mean():7.3f} {(t == opt).mean():8.1%} "
                     f"{d.mean():+8.3f} [{lo:+.3f}, {hi:+.3f}]      {np.round(t.mean(1), 3).tolist()}")
    (a.out / "table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
