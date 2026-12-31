"""Audit the matched K experiment and summarize paired held-out SRL results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import numpy as np
import pandas as pd
from group_assign.config import check_disjoint, seed_list

RUNS = Path("runs/srl_cargo")
OUT = Path("results/srl_cargo")
SIZES = (1, 2, 4)
SEEDS = (0, 1, 2)


def read_run(k, seed):
    label = f"k{k}_s{seed}"
    path = RUNS / label
    cfg = json.loads((path / "run_config.json").read_text())["config"]
    train = json.loads((path / "summary.json").read_text())
    test = json.loads((OUT / label / "summary.json").read_text())
    group, srl = cfg["group_env"], cfg["srl"]
    if group["group_size"] != k or k + group["lookahead_slots"] != 4 or srl["seed"] != seed:
        raise ValueError(f"{label} has the wrong K, context or training seed")
    if test["split"] != "test" or test["checkpoint"] != "model.pt":
        raise ValueError(f"{label} is not a final checkpoint test")
    rows = pd.read_csv(OUT / label / "per_instance.csv")
    cases = seed_list(cfg["instances"]["eval"])
    if cases != rows.seed.tolist() or not (rows.method == f"srl:{label}").all():
        raise ValueError(f"Instance or policy mismatch for {label}")
    for source in ("train", "val"):
        if check_disjoint(cfg["instances"][source], cases):
            raise ValueError(f"{source} overlaps held-out cases")
    if not (
        (rows.completed == 1)
        & (rows.feasible_actions == 1)
        & (rows.assignments == 45)
        & (rows.groups == (45 + k - 1) // k)
    ).all():
        raise RuntimeError(f"Invalid rollout in {label}")
    # Identical optimizer, splits, budgets and parameter counts, including critic.
    for field in ("group_size", "lookahead_slots"):
        del group[field]
    del srl["seed"]
    settings = [cfg, *[train[key] for key in ("assignments", "episodes", "updates", "parameters")]]
    return rows.assign(k=k, training_seed=seed), settings


def paired(delta):
    """Resample the same scenario indices across all three paired training runs."""
    rng = np.random.default_rng(42)
    n_cases = delta.shape[1]
    samples = rng.integers(n_cases, size=(5000, n_cases))
    bootstrap = delta.mean(axis=0)[samples].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "per_training_seed": delta.mean(axis=1).tolist(),
        "ci95_cases": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "wins_ties_losses": [int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())],
    }


def time_serial(df, count=30):
    """Repeat the same test subset with each model. Rotate execution order and keep model loading out."""
    import torch
    from group_assign.group_env import GroupEnvConfig
    from srl_assign.agent import load_actor
    from srl_assign.evaluation import run_srl_policy
    from srl_assign.group_state import SRLGroupEnv

    torch.set_num_threads(1)
    runs = []
    rng = np.random.default_rng(42)
    cases = rng.choice(df.seed.unique(), count, replace=False)
    for k in SIZES:
        for seed in SEEDS:
            actor, meta, _ = load_actor(RUNS / f"k{k}_s{seed}" / "model.pt")
            env = SRLGroupEnv(meta["environment"], GroupEnvConfig(**meta["group_env"]))
            run_srl_policy(env, actor, [1000000])  # warm up on a validation instance
            runs.append((k, seed, env, actor))
    results = []
    expected = df.set_index(["k", "training_seed", "seed"])["shifters"]
    for case in cases:
        for i in rng.permutation(len(runs)):
            k, seed, env, actor = runs[i]
            row = run_srl_policy(env, actor, [case])["rows"][0]
            if row["shifters"] != expected.loc[k, seed, case]:
                raise RuntimeError("The timed replay disagrees with the original test")
            results.append(dict(k=k, training_seed=seed, **row))
    timing = pd.DataFrame(results)
    timing.to_csv(OUT / "serial_timing.csv", index=False)
    return timing


def plot(report):
    """Show the paired cost difference and the separately timed serial runs."""
    import matplotlib.pyplot as plt

    navy, gray = "#172f43", "#52697b"
    colors = {1: gray, 2: "#007b72", 4: "#aa5427"}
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
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5))
    fig.subplots_adjust(left=0.1, right=0.95, top=0.69, bottom=0.245, wspace=0.37)
    fig.text(0.046, 0.89, "Structured RL for fixed-sequence STOW", fontsize=18, weight="bold")
    fig.text(
        0.046,
        0.806,
        "45 containers per case    /    4 visible slots    /    200 test cases    /    3 training seeds per group size",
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
    for i, k in enumerate([2, 4]):
        d = report[f"K{k}"]["minus_K1"]
        lo, hi = d["ci95_cases"]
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
    left.set_xlabel("Mean additional moves per case", labelpad=10)
    right.set_title("Median time to simulate one case", loc="left", weight="bold", pad=16)
    right.set_yticks([2, 1, 0], [f"K = {k}" for k in SIZES])
    for i, k in enumerate(SIZES):
        ms = report[f"K{k}"]["median_ms_including_reset"]
        n = report[f"K{k}"]["decisions_per_case"]
        right.barh(2 - i, ms, height=0.44, color=colors[k])
        right.text(ms - 1, 2 - i, f"{n} decisions", color="white", va="center", ha="right", fontsize=9.5)
        right.text(ms + 1.1, 2 - i, f"{ms:.1f}", va="center", weight="bold")
    right.set_xlim(0, report["K1"]["median_ms_including_reset"] * 1.17)
    right.set_xlabel("Milliseconds including reset and feasibility checks", labelpad=10)
    fig.text(
        0.046,
        0.045,
        "Intervals resample paired cases with training seeds held fixed. Timings use 30 of the same cases per model on one CPU thread.",
        fontsize=9.6,
        color=gray,
    )
    fig.savefig(OUT / "comparison.png", dpi=180)
    fig.savefig(OUT / "comparison.pdf")
    plt.close(fig)


def main():
    rows, reference = [], None
    for k in SIZES:
        for seed in SEEDS:
            run, settings = read_run(k, seed)
            if reference is not None and settings != reference:
                raise ValueError("Runs differ in more than K, context and seed")
            reference = settings
            rows.append(run)
    df = pd.concat(rows, ignore_index=True)
    timing = time_serial(df)
    scores = {}
    report = {"training_seeds": SEEDS, "test_cases": int(df.seed.nunique())}
    for k, block in df.groupby("k"):
        timed = timing[timing.k == k]
        scores[k] = block.pivot(index="training_seed", columns="seed", values="shifters").to_numpy()
        report[f"K{k}"] = {
            "mean_shifters": float(scores[k].mean()),
            "per_training_seed": scores[k].mean(axis=1).tolist(),
            "rollouts_completed": int(block.completed.sum()),
            "decisions_per_case": int(block.groups.iloc[0]),
            "median_ms_including_reset": float(1000 * timed.with_reset_s.median()),
            "timed_rollouts": len(timed),
            "median_policy_ms": float(1000 * timed.policy_time_s.median()),
            "minus_K1": paired(scores[k] - scores[1]),
        }
    report["K4"]["minus_K2"] = paired(scores[4] - scores[2])
    df.to_csv(OUT / "paired_test.csv", index=False)
    text = json.dumps(report, indent=2)
    (OUT / "comparison.json").write_text(text + "\n")
    plot(report)
    print(text)


if __name__ == "__main__":
    main()
