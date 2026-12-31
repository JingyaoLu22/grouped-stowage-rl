"""Summarize S1000 cost above the bound from nonoverlapping demand intervals.

Run from the repository root after report_srl_transfer.py:

    uv run --locked python stow/experiments/s1000_bound.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import numpy as np
import pandas as pd
from envs.stowage_size import make_stowage_env
from group_assign.config import load_config, seed_list
from group_assign.instance import forced_shifters

out = Path("results/srl_1000")
cfg = load_config("stow/configs/srl/s1000_cargo.yaml")
cases = seed_list(cfg["instances"]["eval"])


def measure():
    env = make_stowage_env(cfg["environment"])
    rows = []
    for case in cases:
        env.reset(seed=case)
        inst = env.inst
        assert inst.horizon == inst.n_containers == 1000
        assert inst.n_groups == 40 and (np.bincount(inst.group) == 25).all()
        assert inst.size.sum() == 300 and env.needs_power.sum() == 110 and env.powered.sum() == 180
        # Here each bay is assigned exactly two groups, spanning all five tiers.
        # Independently count the lower-then-upper forced pairs by bay order.
        assert np.array_equal(
            inst.slot_group, np.repeat(np.arange(40).reshape(20, 2), 5, axis=1).repeat(5, axis=0).ravel()
        )
        bays = inst.group.reshape(-1, 5) // 2
        forced = forced_shifters(inst)
        assert forced == int(np.triu(bays[:, :, None] < bays[:, None, :], k=1).sum())
        rows.append(dict(case=case, group_lower_bound=forced))
    env.close()
    return pd.DataFrame(rows).set_index("case")


if __name__ == "__main__":
    table = measure()
    summary = json.loads((out / "summary.json").read_text())
    data = pd.read_csv(out / "paired_test.csv")
    assert len(data) == 10 * len(cases) and set(data.case) == set(cases)
    assert (data.shifters >= data.case.map(table.group_lower_bound)).all()
    for method in ["greedy", "K1", "K2", "K4"]:
        table[method] = data[data.method == method].groupby("case").shifters.mean()
        assert np.isclose(table[method].mean(), summary[method]["mean"])
    table["K2_minus_K1"] = table.K2 - table.K1
    table["K4_minus_K1"] = table.K4 - table.K1
    table.to_csv(out / "cases.csv", float_format="%.6f")
    print(table.round(3).to_string())
    print(table.mean().round(4))
