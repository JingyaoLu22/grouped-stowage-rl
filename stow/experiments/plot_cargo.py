"""Generate the validation and held-out comparison figure from a completed S2 cargo run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, GRAY, LINE = "#142e43", "#52697b", "#dce4ec"
COLORS = dict(mlp="#b55b20", shared="#007c70", hidden="#6571bf")
LABELS = dict(
    random="Random",
    greedy="Greedy",
    window="Demand-window rule",
    mlp="PPO · flat MLP",
    shared="PPO · shared scorer",
    hidden="PPO · cargo inputs hidden",
    optimal="MILP optimum",
)


def plot(runs, out):
    stats = json.loads((out / "summary.json").read_text())
    seeds = stats["training_seeds"]
    mpl.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "pdf.fonttype": 42,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.9))
    fig.subplots_adjust(left=0.065, bottom=0.215, right=0.95, top=0.73, wspace=0.73)
    fig.text(
        0.046, 0.90, "Fixed-sequence STOW with stack mass and reefer power limits", fontsize=18, weight="bold"
    )
    fig.text(
        0.046,
        0.835,
        f"S2    /    {stats['horizon']} containers per case    /    "
        f"{len(seeds)} training seeds per PPO variant    /    Lower is better",
        color=GRAY,
        fontsize=11,
    )
    for ax in (left, right):
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)

    left.set_title("Validation  ·  mean reshuffles", loc="left", pad=14, weight="bold")
    left.grid(axis="y", color=LINE, linewidth=0.8)
    for name, color in COLORS.items():
        curves = []
        for seed in seeds:
            log = pd.read_csv(runs / f"{name}_{seed}" / "eval.csv")
            curves.append(
                log.drop_duplicates("decision_steps", keep="last").set_index("decision_steps")[
                    "eval_mean_shifters"
                ]
            )
        curve = pd.concat(curves, axis=1).mean(axis=1)
        left.plot(
            curve.index / 1000,
            curve,
            "o-" if name != "hidden" else "s--",
            label=LABELS[name],
            color=color,
            linewidth=2,
            markersize=4,
        )
    left.legend(frameon=False, loc="upper right", fontsize=9.6)
    left.set_xlabel("Training steps (thousands)", labelpad=10)
    left.set_xlim(-1, 51.4)
    left.set_xticks(np.arange(0, 51, 10))

    right.set_title(f"Test  ·  {stats['test_cases']} unseen cases", loc="left", pad=14, weight="bold")
    names = ["optimal", "window", "hidden", "shared", "mlp", "greedy", "random"]
    baseline = stats["optimal_mean"]
    right.axvline(baseline, color=GRAY, lw=1, ls="--")
    right.set_yticks(range(len(names)), labels=[LABELS[k] for k in names])
    for y, name in enumerate(names):
        value = baseline if name == "optimal" else stats[name]["mean_shifters"]
        color = COLORS.get(name, INK)
        right.hlines(y, baseline, value, color=color, alpha=0.5, linewidth=2)
        right.scatter(value, y, color=color, s=48, zorder=3)
        right.annotate(
            f"{value:.2f}", (value, y), (9, -3.5), textcoords="offset points", color=color, weight="bold"
        )
    right.set_xlim(baseline - 0.35, stats["random"]["mean_shifters"] + 1.1)
    right.set_ylim(-0.5, len(names) - 0.5)
    right.set_xlabel("Mean reshuffles per case", labelpad=10)
    fig.text(
        0.046,
        0.045,
        "Every method uses the same feasibility constraints. Hiding cargo inputs keeps "
        "the mass and power checks in the action mask.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(out / "comparison.png", dpi=180)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/s2_cargo"))
    parser.add_argument("--out", type=Path, default=Path("results/s2_cargo"))
    args = parser.parse_args()
    plot(args.runs, args.out)
