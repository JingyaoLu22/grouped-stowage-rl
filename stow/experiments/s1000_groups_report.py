"""Audit matched runs and estimate within-group effects and changes vs 40 classes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import numpy as np
import pandas as pd
from group_assign.config import load_config, seed_list
from report_srl_transfer import summarize

OUT = Path("results/srl_1000_groups")
CASES = seed_list(load_config("stow/configs/srl/s1000_cargo.yaml")["instances"]["eval"])
METHODS = ["greedy", "K1", "K2", "K4"]
COUNTS = [40, 25, 20]
KEY = ["case", "method", "training_seed"]


def read_checked():
    parts = []
    for count in COUNTS:
        for case in CASES:
            frame = pd.read_csv(OUT / f"g{count}_{case}.csv")
            if len(frame) != 10 or not (frame["groups"] == count).all() or not (frame.case == case).all():
                raise ValueError(f"Incomplete or mismatched case {count} / {case}")
            assert frame.group_bound.nunique() == 1
            assert (frame.shifters >= frame.group_bound).all()
            assert frame.mean_legal.between(1, 1000 // count).all()
            assert frame.max_legal.between(1, 1000 // count).all()
            assert frame.forced.between(0, 1000).all()
            assert (frame.blocks == {40: 200, 25: 185, 20: 20}[count]).all()
            parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    old = pd.read_csv(OUT.parent / "srl_1000/paired_test.csv")
    keys = KEY + ["boxes", "decisions", "shifters"]
    baseline = data[data["groups"] == 40][keys].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(old[keys].sort_values(KEY).reset_index(drop=True), baseline)
    return data


def aggregate(data):
    summary = {}
    per_case = []
    overview = []
    for g in COUNTS:
        part = data[data["groups"] == g]
        result = summarize(part, None, CASES, 1000)
        costs = part.groupby(["case", "method"]).shifters.mean().unstack().loc[CASES, METHODS]
        costs["groups"] = g
        costs["bound"] = part.groupby("case").group_bound.first()
        costs["K2_minus_K1"] = costs.K2 - costs.K1
        costs["K4_minus_K1"] = costs.K4 - costs.K1
        for m in METHODS:
            rows = part[part.method == m]
            costs[f"{m}_legal"] = rows.groupby("case").mean_legal.mean()
            result[m]["legal_per_load"] = float(rows.mean_legal.mean())
            result[m]["forced_percent"] = float(rows.forced.mean() / 10)
        result["bound"] = float(costs["bound"].mean())
        result["blocks"] = int(part.blocks.iloc[0])
        summary[g] = result
        per_case.append(costs.reset_index())
        overview.append(
            {
                "groups": g,
                "boxes_per_group": 1000 // g,
                "blocks": result["blocks"],
                "K1_legal_per_load": result["K1"]["legal_per_load"],
                "K1_forced_percent": result["K1"]["forced_percent"],
                **{m: result[m]["mean"] for m in METHODS},
                **{f"{m}_minus_K1": result[m]["minus_K1"]["mean"] for m in ("K2", "K4")},
            }
        )
    # Pair the same yard across class counts as well as across the policies.
    cases = pd.concat(per_case, ignore_index=True)
    assert np.array_equal(per_case[0]["bound"], per_case[2]["bound"])
    sample = np.random.default_rng(42).integers(len(CASES), size=(5000, len(CASES)))
    for m in ["K2", "K4"]:
        d = cases.pivot(index="case", columns="groups", values=f"{m}_minus_K1")
        for g in (25, 20):
            gain = (d[g] - d[40]).to_numpy()
            ci = np.quantile(gain[sample].mean(axis=1), [0.025, 0.975])
            summary[g][m]["change_in_minus_K1_vs_40"] = dict(mean=float(gain.mean()), ci95=ci.tolist())
    return summary, cases, pd.DataFrame(overview)


if __name__ == "__main__":
    data = read_checked()
    summary, cases, overview = aggregate(data)
    data.to_csv(OUT / "paired_test.csv", index=False)
    cases.to_csv(OUT / "cases.csv", index=False, float_format="%.6f")
    overview.to_csv(OUT / "overview.csv", index=False, float_format="%.6f")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(overview.round(4).to_string(index=False))
    for g, report in summary.items():
        for m in ("K2", "K4"):
            print(g, m, report[m]["minus_K1"], report[m].get("change_in_minus_K1_vs_40"))
