"""Render the verified S1000 case table and paired differences."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd

OUT = Path("results/srl_1000")
ink, muted, light = "#152e44", "#4c6375", "#e0e8ec"
colors = {"greedy": "#758795", "K1": "#375984", "K2": "#007d70", "K4": "#b14f28"}
labels = {"greedy": "Greedy", "K1": "K = 1", "K2": "K = 2", "K4": "K = 4"}


def chinese(bold=False):
    weight = "Medium" if bold else "Light"
    font = Path(f"/System/Library/Fonts/STHeiti {weight}.ttc")
    if font.exists():
        return FontProperties(fname=font)
    return FontProperties(family="Noto Sans CJK SC", weight="bold" if bold else "normal")


def draw(summary, bound, path):
    mpl.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": ink,
            "axes.labelcolor": muted,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=0.105, right=0.955, bottom=0.28, top=0.68, wspace=0.34)
    fig.text(
        0.048,
        0.885,
        "1,000 箱迁移测试  /  联合决策对翻箱次数的影响",
        fontproperties=chinese(True),
        fontsize=20,
    )
    subtitle = (
        f"直接使用在 45 箱场景训练的 9 个模型    ·    {summary['cases']} 个测试场景    ·    "
        "40 个预配组    ·    所有模型可见 4 个船位"
    )
    fig.text(0.048, 0.81, subtitle, fontproperties=chinese(), fontsize=12, color=muted)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=light, lw=0.8)
    a.set_title(
        "各策略平均比分组下界多翻多少次", loc="left", fontproperties=chinese(True), fontsize=14, pad=15
    )
    vals = [summary[m]["mean"] - bound for m in labels]
    a.barh([3, 2, 1, 0], vals, height=0.54, color=list(colors.values()))
    a.set_yticks([3, 2, 1, 0], list(labels.values()))
    for i, v in enumerate(vals):
        a.annotate(
            f"{v:.2f}",
            (v, 3 - i),
            (6, 0),
            textcoords="offset points",
            va="center",
            color=list(colors.values())[i],
            weight="bold",
        )
    a.set_xlim(0, max(vals) * 1.23)
    a.set_xlabel(
        f"每船额外翻箱次数，平均下界为 {bound:.1f} 次", fontproperties=chinese(), fontsize=11, labelpad=11
    )
    b.set_title(
        "与 K = 1 相比，每船翻箱次数的变化", loc="left", fontproperties=chinese(True), fontsize=14, pad=15
    )
    b.set_yticks([1, 0], ["K = 2", "K = 4"])
    b.axvline(0, color=muted, ls="--", lw=1.1)
    b.set_ylim(-0.49, 1.53)
    limit = 0.0
    for i, method in enumerate(["K2", "K4"]):
        d = summary[method]["minus_K1"]
        lo, hi = d["ci95"]
        v = d["mean"]
        limit = max(limit, abs(lo), abs(hi))
        b.errorbar(
            v, 1 - i, xerr=[[v - lo], [hi - v]], capsize=6, fmt="o", color=colors[method], ms=8, lw=2.6
        )
        b.annotate(
            f"{v:+.2f}   [{lo:+.2f}, {hi:+.2f}]",
            (v, 1 - i),
            (0, 14),
            textcoords="offset points",
            color=colors[method],
            ha="center",
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.8},
        )
    b.set_xlim(-limit * 1.25, limit * 1.25)
    b.set_xlabel("负值表示翻箱更少，横线为配对 95% 区间", fontproperties=chinese(), fontsize=11, labelpad=11)
    fig.text(
        0.048,
        0.096,
        "如果下层箱的预配组必须先于上层箱所在的组装船，就至少要翻箱一次。分组下界只计这些翻箱，实际最优值可能更高。",
        fontsize=10.4,
        fontproperties=chinese(),
        color=muted,
    )
    fig.text(
        0.048,
        0.047,
        "每个 K 先按场景对 3 个训练种子取平均，再对同一批场景进行 5,000 次配对重采样。",
        fontsize=10.4,
        fontproperties=chinese(),
        color=muted,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    results = json.loads((OUT / "summary.json").read_text())
    cases = pd.read_csv(OUT / "cases.csv")
    draw(results, cases.group_lower_bound.mean(), OUT / "comparison.png")
