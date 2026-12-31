"""Summarise the matched 200-container experiments in results/rules_200.

Run after compare_200_rules.py. Include --other-orders once those jobs are complete.
All differences use paired case IDs. The three non-default orders are averaged
within each case before bootstrapping. Inference uses only training seed zero.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

SEEDS = range(3_000_000, 3_000_200)
ORDERS = ("layer-side", "column", "column-side")
LABELS = {"isq": "ISQ", "rld2": "RL-D²", "srl": "SRL"}


def index(path, keys):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out = {tuple(r[k] for k in keys) + (int(r["case"]),): r for r in rows}
    if len(rows) != len(out):
        raise ValueError(f"Duplicate cases in {path}")
    if any(int(r["seed"]) != 0 for r in rows if "seed" in r):
        raise ValueError("Unexpected training seed")
    return out


def summarise(folder, other=False):
    suffix = "_other.csv" if other else ".csv"
    orders = ORDERS if other else ("layer",)
    ref = index(folder / ("references" + suffix), ["order"])
    pol = index(folder / ("policies" + suffix), ["order", "method", "k", "train"])
    if set(ref) != {(o, s) for o in orders for s in SEEDS}:
        raise ValueError("Missing or unexpected reference cases")
    for row in ref.values():
        if row["monolithic"] and row["monolithic"] != row["w200"]:
            raise ValueError("Full-horizon formulations disagree")
    validation = folder / ("verified" + suffix)
    if validation.exists():
        verified = index(validation, ["order"])
        if set(verified) != set(ref):
            raise ValueError(f"Unfinished independent verification in {validation}")
        for key, row in verified.items():
            if not row["reshuffles"] == row["proven_lower_bound"] == ref[key]["w200"]:
                raise ValueError(f"Independent full MILP or replay disagrees on {key}")
    expected = {
        (o, m, str(k), tr, s)
        for o in orders
        for m in LABELS
        for k in ([4] if other else [1, 4])
        for tr in (["layer", "mixed", o] if other else ["layer"])
        for s in SEEDS
    }
    if set(pol) != expected:
        raise ValueError(f"Expected {len(expected)} policy results, received {len(pol)}")

    def refs(c):
        return np.array([[int(ref[o, s][c]) for s in SEEDS] for o in orders])

    def policies(m, k, train):
        return np.array(
            [
                [
                    int(pol[o, m, str(k), o if train == "specialised" else train, s]["reshuffles"])
                    for s in SEEDS
                ]
                for o in orders
            ]
        )

    opt = refs("w200")
    table = []

    def add(name, k, values, regime=""):
        gap = values - opt
        if gap.min() < 0:
            raise ValueError(f"Better than proven optimum: {name}")
        table.append(
            dict(
                method=name,
                group_size=k,
                training=regime,
                mean_reshuffles=round(float(values.mean()), 6),
                gap=round(float(gap.mean()), 6),
                optimal_count=int((gap == 0).sum()),
                n=int(gap.size),
                optimal_percent=round(float((gap == 0).mean() * 100), 6),
            )
        )

    add("Full MILP", 200, opt)
    add("Greedy", 1, refs("greedy"))
    for k in [4] if other else [1, 2, 4, 8, 15]:
        add("Group-based MILP", k, refs(f"w{k}"))
        if k in [1, 4]:
            for m, name in LABELS.items():
                for train in ["layer", "mixed", "specialised"] if other else ["layer"]:
                    add(name, k, policies(m, k, train), "zero-shot" if other and train == "layer" else train)
    ids = np.random.default_rng(42).integers(len(SEEDS), size=(5000, len(SEEDS)))

    def diff(a, b):
        x = (a - b).mean(axis=0)
        return dict(
            mean=float(x.mean()),
            ci95=np.quantile(x[ids].mean(axis=1), [0.025, 0.975]).tolist(),
            lower=int((x < 0).sum()),
            equal=int((x == 0).sum()),
            higher=int((x > 0).sum()),
        )

    paired = {
        f"{label} K4 - group MILP W4": diff(policies(m, 4, "layer"), refs("w4"))
        for m, label in LABELS.items()
    }
    paired["ISQ K4 - RL-D2 K4"] = diff(policies("isq", 4, "layer"), policies("rld2", 4, "layer"))
    details = dict(
        scenario="transfer_200_rules",
        containers=200,
        cases=200,
        orders=orders,
        training_boxes=45,
        independently_verified=validation.exists(),
        training_seeds=[0],
        optimum_by_order=dict(zip(orders, opt.mean(axis=1).tolist())),
        comparisons=table,
        paired=paired,
    )
    target = folder / ("comparison" + suffix)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    target.with_suffix(".json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/rules_200"))
    parser.add_argument("--other-orders", action="store_true")
    args = parser.parse_args()
    summarise(args.out)
    if args.other_orders:
        summarise(args.out, True)
