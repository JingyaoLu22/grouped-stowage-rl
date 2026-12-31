"""Does grouping lose ground as the simulator gains rules? SRL K = 1, 2, 4 on three S2 variants.

    bash stow/experiments/run_compare_levels.sh

The variants share yards and demand: classes only (s2), plus one length per vessel stack
(s2_size), plus stack mass and reefer power (cargo). Reads the per-case costs written by
run_compare_levels.sh, compare_srl_ppo.py and group_milp.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import json

import numpy as np
import pandas as pd
from envs.stowage_size import make_stowage_env
from group_assign.config import load_config, seed_list
from group_assign.instance import StowageInstance
from group_assign.milp import solve_full
from group_assign.sequencer import EnvDefaultSequencer

OUT = Path("results/verify_levels")
CARGO = Path("results/verify_cargo")
SIZES, SEEDS = (1, 2, 4), (0, 1, 2)


def class_only_optimum(cases):
    cfg = load_config("scenario_s2.yaml")["environment"]
    values = []
    for seed in cases:
        env = make_stowage_env(dict(cfg, seed=seed))
        env.reset()
        res = solve_full(StowageInstance.from_env(env, EnvDefaultSequencer().plan(env)), time_limit=60)
        if res.status != "optimal":
            raise RuntimeError(f"Case {seed} was not solved to optimality")
        values.append(res.objective)
    return np.array(values)


def main():
    cases = seed_list(load_config("scenario_s2_cargo.yaml")["instances"]["test"])
    cargo = pd.read_csv(CARGO / "cases.csv").set_index("seed").loc[cases]
    milp = pd.read_csv(CARGO / "group_milp_cases.csv").set_index("seed").loc[cases]
    optimum = {
        "s2": class_only_optimum(cases),
        "s2_size": milp.plain_w45.to_numpy(),
        "cargo": cargo.optimal.to_numpy(),
    }
    rng = np.random.default_rng(42)
    samples = rng.integers(len(cases), size=(5000, len(cases)))
    report = {}
    for level, best in optimum.items():
        scores = {}
        for k in SIZES:
            if level == "cargo":
                runs = [cargo[f"srl_k{k}_{s}"].to_numpy() for s in SEEDS]
            else:
                rows = pd.read_csv(OUT / level / "per_instance.csv")
                runs = [
                    rows[rows.method == f"srl:{level}_k{k}_s{s}"]
                    .set_index("seed")
                    .shifters.loc[cases]
                    .to_numpy()
                    for s in SEEDS
                ]
            scores[k] = np.stack(runs)
            if (scores[k] < best).any():
                raise RuntimeError(f"A K = {k} rollout beat the optimum on {level}")
        entry = report[level] = {"optimum": float(best.mean())}
        for k in SIZES:
            entry[f"K{k}"] = {
                "mean": float(scores[k].mean()),
                "per_seed": scores[k].mean(1).round(3).tolist(),
                "gap": float((scores[k] - best).mean()),
            }
        for k in SIZES[1:]:
            delta = scores[k] - scores[1]  # paired by case and training seed
            entry[f"K{k}_minus_K1"] = {
                "mean": float(delta.mean()),
                "ci95": np.quantile(delta.mean(0)[samples].mean(1), [0.025, 0.975]).round(3).tolist(),
                "per_seed": delta.mean(1).round(3).tolist(),
                "wtl": [int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())],
            }
    text = json.dumps(report, indent=2)
    (OUT / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
