"""Plot candidate counts and paired intervals for completed scenarios."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

OUT = Path("results/srl_1000_groups")
INK, MUTED, GRID = "#152e44", "#4c6375", "#e0e8ec"
COLORS = {"K1": "#375984", "K2": "#007d70", "K4": "#b14f28"}


def zh(bold=False):
    weight = "Medium" if bold else "Light"
    font = Path(f"/System/Library/Fonts/STHeiti {weight}.ttc")
    if font.exists():
        return FontProperties(fname=font)
    return FontProperties(family="Noto Sans CJK SC", weight="bold" if bold else "normal")


def draw(stats, output):
    groups = ["40", "25", "20"]
    mpl.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.labelcolor": MUTED,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 6.6), gridspec_kw={"width_ratios": [0.85, 1.3]})
    fig.subplots_adjust(left=0.126, right=0.95, top=0.72, bottom=0.255, wspace=0.37)
    fig.text(
        0.046,
        0.893,
        "1,000 箱迁移测试  /  减少预配组后，联合选箱能否减少翻箱？",
        fontproperties=zh(True),
        fontsize=20,
    )
    n = stats["40"]["cases"]
    fig.text(
        0.047,
        0.826,
        f"同一批 {n} 个场景    ·    箱子位置、长度、重量及供电条件固定    ·    9 个冻结模型    ·    每个模型可见 4 个船位",
        fontproperties=zh(),
        fontsize=12,
        color=MUTED,
    )
    for ax in [a, b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_ylim(-0.48, 2.52)
    a.set_title("K = 1 每步的平均合法候选箱数", loc="left", fontproperties=zh(True), fontsize=14, pad=18)
    b.set_title("每船翻箱次数相对 K = 1 的变化", loc="left", fontproperties=zh(True), fontsize=14, pad=18)
    vals = [stats[g]["K1"]["legal_per_load"] for g in groups]
    ys = [2, 1, 0]
    a.set_yticks(
        ys,
        [f"{g} 组\n每组 {1000 // int(g)} 箱" for g in groups],
        fontproperties=zh(),
        fontsize=11.4,
        linespacing=1.5,
    )
    a.set_xlim(0, max(vals) * 1.25)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    a.barh(ys, vals, height=0.39, color=COLORS["K1"])
    for y, v in zip(ys, vals):
        a.annotate(
            f"{v:.2f}",
            (v, y),
            (7, 0),
            textcoords="offset points",
            va="center",
            weight="bold",
            color=COLORS["K1"],
        )
    a.set_xlabel("可选箱数已计入全部装载约束", fontproperties=zh(), fontsize=11, labelpad=13)
    for y in (0.5, 1.5):
        b.axhline(y, color=GRID, lw=0.8)
    b.axvline(0, color=MUTED, ls="--", lw=1.1)
    ticks = []
    labels = []
    spread = 0.0
    for y, g in zip(ys, groups):
        for j, k in enumerate(("K2", "K4")):
            z = y + 0.218 - 0.436 * j
            delta = stats[g][k]["minus_K1"]
            lo, hi = delta["ci95"]
            v = delta["mean"]
            spread = max(spread, abs(lo), abs(hi))
            b.errorbar(v, z, xerr=[[v - lo], [hi - v]], capsize=4, fmt="o", color=COLORS[k], ms=7, lw=2.2)
            b.annotate(
                f"{v:+.2f}",
                (v, z),
                (0, 10),
                textcoords="offset points",
                ha="center",
                color=COLORS[k],
                weight="bold",
                fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
            ticks.append(z)
            labels.append(f"K = {k[1]}")
    b.set_xlim(-spread * 1.12, spread * 1.12)
    b.xaxis.set_major_locator(MaxNLocator(nbins=6))
    b.set_yticks(ticks, labels)
    for j, t in enumerate(b.get_yticklabels()):
        t.set_color(COLORS["K2" if j % 2 == 0 else "K4"])
    b.set_xlabel("负值表示翻箱更少，横线是配对 95% 区间", fontproperties=zh(), fontsize=11, labelpad=13)
    fig.text(
        0.047,
        0.102,
        "25 组重新划分船位，保留交错装船。20 组直接两两合并原有组别，每个贝位只装一个组。",
        fontproperties=zh(),
        fontsize=10.6,
        color=MUTED,
    )
    fig.text(
        0.047,
        0.052,
        "每种分组内先对同一场景的 3 个训练种子取平均，再对场景进行 5,000 次配对重采样。",
        fontproperties=zh(),
        fontsize=10.6,
        color=MUTED,
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads((OUT / "summary.json").read_text()), OUT / "comparison.png")
