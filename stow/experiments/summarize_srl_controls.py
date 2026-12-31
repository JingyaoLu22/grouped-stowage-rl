"""Summarize only complete matched rollouts, including incremental runs on battery."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import csv
import json
from statistics import mean

import numpy as np

OUT = Path("results/srl_200")
MODELS = [f"k{k}_s{s}" for k in (1, 2, 4) for s in range(3)]


def read_cargo():
    cases = {}
    for part in sorted(OUT.glob("part_*.csv")):
        with part.open() as file:
            for row in csv.DictReader(file):
                case = int(row["case"])
                if int(row["boxes"]) != 200:
                    raise RuntimeError("Not a 200-container case")
                key = row["method"]
                if key != "greedy":
                    key = f"{key.lower()}_s{row['training_seed']}"
                if key in cases.setdefault(case, {}):
                    raise RuntimeError("Duplicate policy or case")
                cases[case][key] = int(row["shifters"])
    if any(set(row) != set(MODELS + ["greedy"]) for row in cases.values()):
        raise RuntimeError("Incomplete cargo case")
    return cases


def read_control(name):
    with (OUT / f"group_only_{name}.csv").open() as file:
        return {int(r["case"]): {key: int(r[key]) for key in MODELS} for r in csv.DictReader(file)}


def describe(rows):
    n = len(rows)
    stats = {"cases": n}
    if "greedy" in next(iter(rows.values())):
        stats["greedy"] = mean(row["greedy"] for row in rows.values())
    samples = np.random.default_rng(42).integers(n, size=(5000, n))
    for k in (1, 2, 4):
        scores = np.array([[r[f"k{k}_s{s}"] for s in range(3)] for r in rows.values()])
        if k == 1:
            baseline = scores
        delta = (scores - baseline).mean(axis=1)
        stats[f"K{k}"] = dict(
            mean=float(scores.mean()),
            seed_means=scores.mean(axis=0).tolist(),
            minus_K1=float(delta.mean()),
            ci95=np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist(),
        )
    return stats


if __name__ == "__main__":
    cargo = read_cargo()
    control = read_control("s5i")
    matched = sorted(cargo.keys() & control.keys())
    data = {
        "cargo": describe(cargo),
        "group_only": describe(control),
        "matched_cargo": describe({c: cargo[c] for c in matched}),
        "matched_group_only": describe({c: control[c] for c in matched}),
    }
    if (OUT / "group_only_s2.csv").exists():
        data["group_only_45"] = describe(read_control("s2"))
    with (OUT / "cases.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["case", "constraints", *MODELS, "greedy"])
        writer.writeheader()
        for name, rows in [("cargo", cargo), ("group_only", control)]:
            for key, results in sorted(rows.items()):
                writer.writerow(dict(case=key, constraints=name, **results))
    (OUT / "controls.json").write_text(json.dumps(data, indent=2) + "\n")
    for label, stats in data.items():
        print(label, stats["cases"], stats.get("greedy"))
        for k in ("K1", "K2", "K4"):
            print(k, stats[k])
