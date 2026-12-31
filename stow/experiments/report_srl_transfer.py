"""Summarize frozen SRL tests with paired intervals and optional serial timing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json

import numpy as np
import pandas as pd
from group_assign.config import load_config, seed_list

OUT = Path("results/srl_200")
GROUP_SIZES = {"greedy": 1, "K1": 1, "K2": 2, "K4": 4}


def summarize(data, timing, cases, boxes=200):
    keys = ["case", "method", "training_seed"]
    if data.duplicated(keys).any() or set(data.method) != set(GROUP_SIZES):
        raise ValueError("Duplicate or unknown model runs")
    if timing is not None:
        check = timing.merge(data, on=keys, suffixes=("", "_ref"), validate="one_to_one", how="left")
        if not (check.shifters == check.shifters_ref).all():
            raise ValueError("Timed replay and original evaluation disagree")
    stats = {"cases": len(cases), "boxes_per_case": boxes}
    scores = {}
    for method, k in GROUP_SIZES.items():
        calls = (boxes + k - 1) // k
        rows = data[data.method == method]
        seeds = [-1] if method == "greedy" else [0, 1, 2]
        matrix = rows.pivot(index="training_seed", columns="case", values="shifters")
        if (
            list(matrix.index) != seeds
            or list(matrix.columns) != cases
            or matrix.isna().any().any()
            or not ((rows.boxes == boxes) & (rows.decisions == calls)).all()
        ):
            raise ValueError(f"{method} has incomplete or unmatched cases")
        scores[method] = matrix.to_numpy()
        stats[method] = dict(
            mean=float(scores[method].mean()),
            seed_means=scores[method].mean(1).tolist(),
            completed=len(rows),
            calls=calls,
        )
        if timing is not None:
            timed = timing[timing.method == method]
            if len(timed) != 10 * len(seeds) or timed.case.nunique() != 10:
                raise ValueError(f"{method} has incomplete timing data")
            stats[method]["median_ms"] = 1000 * float(timed.elapsed_s.median())
    sample = np.random.default_rng(42).integers(len(cases), size=(5000, len(cases)))
    for method in ["K1", "K2", "K4"]:
        for ref in list(GROUP_SIZES)[: list(GROUP_SIZES).index(method)]:
            delta = scores[method] - scores[ref]
            boot = delta.mean(0)[sample].mean(1)
            stats[method]["minus_" + ref] = dict(
                mean=float(delta.mean()),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                seed_deltas=delta.mean(1).tolist(),
                wins_ties_losses=[int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())],
            )
    return stats


def plot(stats, scenario="s5i"):
    import matplotlib.pyplot as plt

    navy, gray = "#182f47", "#506b81"
    colors = {"K1": gray, "K2": "#007d70", "K4": "#b25128"}
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "text.color": navy,
            "xtick.color": gray,
            "ytick.color": navy,
            "axes.labelcolor": gray,
            "pdf.fonttype": 42,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 5))
    fig.subplots_adjust(left=0.095, right=0.95, top=0.69, bottom=0.245, wspace=0.37)
    title = f"Structured RL transfer from 45 to {stats['boxes_per_case']:,} containers"
    fig.text(0.046, 0.89, title, fontsize=18, weight="bold")
    fig.text(
        0.046,
        0.806,
        f"Frozen policies   /   {scenario.capitalize()}   /   {stats['cases']} test cases   /   "
        "3 training seeds per group size   /   4 visible slots",
        color=gray,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e9ed", lw=0.8)
    left.set_title("Change in reshuffles relative to K = 1", loc="left", weight="bold", pad=16)
    left.axvline(0, color=gray, ls="--", lw=1)
    left.set_yticks([1, 0], ["K = 2", "K = 4"])
    left.set_ylim(-0.45, 1.45)
    for i, k in enumerate(["K2", "K4"]):
        d = stats[k]["minus_K1"]
        lo, hi = d["ci95"]
        x = d["mean"]
        left.errorbar(x, 1 - i, xerr=[[x - lo], [hi - x]], fmt="o", color=colors[k], lw=2.3, capsize=5, ms=8)
        left.annotate(
            f"{x:+.3f}",
            (x, 1 - i),
            (0, 14),
            textcoords="offset points",
            ha="center",
            weight="bold",
            color=colors[k],
        )
    left.margins(x=0.18)
    left.set_xlabel("Mean difference per case  ·  negative is better", labelpad=10)
    right.set_title("Median time to simulate one case", loc="left", weight="bold", pad=16)
    right.set_yticks([2, 1, 0], ["K = 1", "K = 2", "K = 4"])
    for i, k in enumerate(colors):
        ms, n = stats[k]["median_ms"], stats[k]["calls"]
        right.barh(2 - i, ms, height=0.44, color=colors[k])
        right.annotate(
            f"{n} decisions",
            (ms, 2 - i),
            (-7, 0),
            textcoords="offset points",
            color="white",
            va="center",
            ha="right",
            fontsize=9.5,
        )
        right.annotate(
            f"{ms:.0f}", (ms, 2 - i), (7, 0), textcoords="offset points", va="center", weight="bold"
        )
    right.set_xlim(0, max(stats[k]["median_ms"] for k in colors) * 1.17)
    right.set_xlabel("Milliseconds including reset and feasibility checks", labelpad=10)
    fig.text(
        0.046,
        0.045,
        "95% intervals resample paired cases with training seeds held fixed. Timings use 10 shared cases per model on one CPU thread.",
        fontsize=9.6,
        color=gray,
    )
    fig.savefig(OUT / "comparison.png", dpi=180)
    fig.savefig(OUT / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["s5i", "s1000"], default="s5i")
    parser.add_argument("--no-timing", action="store_true", help="Report costs without a serial timing pass")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(Path(__file__).resolve().parents[1] / f"configs/srl/{args.scenario}_cargo.yaml")
    boxes = cfg["environment"]["num_containers"]
    OUT = Path(f"results/srl_{boxes}")
    data = pd.concat([pd.read_csv(OUT / f"part_{i}.csv") for i in range(args.workers)], ignore_index=True)
    data.sort_values(["case", "method", "training_seed"], inplace=True)
    timing = None if args.no_timing else pd.read_csv(OUT / "timing.csv")
    stats = summarize(data, timing, seed_list(cfg["instances"]["eval"]), boxes)
    data.to_csv(OUT / "paired_test.csv", index=False)
    text = json.dumps(stats, indent=2)
    (OUT / "summary.json").write_text(text + "\n")
    if timing is not None:
        plot(stats, args.scenario)
    print(text)
