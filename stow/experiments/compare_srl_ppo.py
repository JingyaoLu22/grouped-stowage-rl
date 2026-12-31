"""Paired held-out check of SRL against point-to-point PPO on the S2 cargo simulator.

Train into runs/verify_cargo first (SRL K = 1, 2, 4 and the PPO variants yunqi, mlp, shared), then:

    uv run --locked python stow/experiments/compare_srl_ppo.py

Final checkpoints only. Every learned rollout is checked for class, length, stack mass,
reefer power and reshuffle count independently of the action mask.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json

import numpy as np
import pandas as pd
import torch
from envs.stowage_size import make_stowage_env
from eval_cargo import benchmark
from eval_srl_transfer import evaluate
from group_assign.cargo import check_plan
from group_assign.config import check_disjoint, load_config, seed_list
from group_assign.group_env import GroupEnvConfig
from sb3_contrib import MaskablePPO
from srl_assign.agent import load_actor
from srl_assign.group_state import SRLGroupEnv

SEEDS = (0, 1, 2)
PPO = ("yunqi", "mlp", "shared")
SIZES = (1, 2, 4)
RULES = ("random", "greedy", "window")


def plain(x):
    return json.loads(json.dumps(x))


def ppo_rollout(env, model, case):
    obs, _ = env.reset(seed=case)
    plan = []
    while env.current_vessel_slot is not None:
        mask = env.action_masks()
        action, _ = model.predict(obs, deterministic=True, action_masks=mask)
        a = int(action.item())
        if not mask[a]:
            raise RuntimeError("Illegal PPO action")
        plan.append(int(env.yard_ids[a]))
        obs, *_ = env.step(a)
    check_plan(env, plan)
    return int(env.total_shifters)


def paired(delta, rng):
    """delta [training seeds, cases]. Resample cases with the trained models held fixed."""
    n = delta.shape[1]
    boot = delta.mean(axis=0)[rng.integers(n, size=(5000, n))].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "ci95_cases": np.quantile(boot, [0.025, 0.975]).tolist(),
        "wins_ties_losses": [int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs/verify_cargo"))
    ap.add_argument("--out", type=Path, default=Path("results/verify_cargo"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config("scenario_s2_cargo.yaml")
    env_cfg = plain(cfg["environment"])
    cases = seed_list(cfg["instances"]["test"])

    ppo, srl, budget = {}, {}, {}
    for name in PPO:
        for s in SEEDS:
            path = args.runs / f"{name}_{s}"
            summary = json.loads((path / "summary.json").read_text())
            run = summary["config"]
            if plain(run["environment"]) != env_cfg or run["p2p"]["seed"] != s:
                raise ValueError(f"{path} used another environment or seed")
            if any(check_disjoint(run["instances"][k], cases) for k in ("train", "eval")):
                raise ValueError(f"{path} overlaps the test cases")
            ppo[f"{name}_{s}"] = MaskablePPO.load(path / "model.zip", device="cpu")
            budget[name] = dict(
                env_steps=run["p2p"]["total_timesteps"],
                parameters=summary["parameters"],
                train_wall_s=round(summary["train_wall_s"], 1),
            )
    for k in SIZES:
        for s in SEEDS:
            path = args.runs / f"srl_k{k}_s{s}"
            actor, meta, _ = load_actor(path / "model.pt")
            group = GroupEnvConfig(**meta["group_env"])
            if plain(meta["environment"]) != env_cfg or (group.group_size, meta["srl"]["seed"]) != (k, s):
                raise ValueError(f"{path} used another environment, K or seed")
            splits = meta["config"]["instances"]
            if any(check_disjoint(splits[key], cases) for key in ("train", "val")):
                raise ValueError(f"{path} overlaps the test cases")
            train = json.loads((path / "summary.json").read_text())
            srl[f"srl_k{k}_{s}"] = (k, s, SRLGroupEnv(meta["environment"], group), actor)
            budget[f"srl_k{k}"] = dict(
                env_steps=train["assignments"],
                parameters=sum(p.numel() for p in actor.parameters()),
                train_wall_s=round(train["train_time_s"], 1),
            )

    env = make_stowage_env(cfg["environment"])
    rows = []
    for case in cases:
        row = benchmark(env, env, case, {})  # MILP optimum replayed in the simulator, plus the rules
        for key, model in ppo.items():
            row[key] = ppo_rollout(env, model, case)
        for key, run in srl.items():
            row[key] = evaluate(case, *run)["shifters"]
        for key in [*ppo, *srl]:
            if row[key] < row["optimal"]:
                raise RuntimeError(f"{key} beat the MILP optimum on case {case}")
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"Verified {len(rows)}/{len(cases)} cases", flush=True)
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "cases.csv", index=False)

    rng = np.random.default_rng(42)
    opt = df["optimal"].to_numpy()
    scores = {name: df[name].to_numpy()[None] for name in RULES}
    for name in [*PPO, *(f"srl_k{k}" for k in SIZES)]:
        scores[name] = np.stack([df[f"{name}_{s}"].to_numpy() for s in SEEDS])
    report = {"test_cases": len(cases), "training_seeds": SEEDS, "optimal_mean": float(opt.mean())}
    for name, x in scores.items():
        report[name] = {
            "mean_shifters": float(x.mean()),
            "per_training_seed": x.mean(axis=1).tolist(),
            "gap_to_optimal": float((x - opt).mean()),
            "optimal_fraction": float((x == opt).mean()),
            **budget.get(name, {}),
        }
    for k in SIZES:
        for ref in [*RULES[1:], *PPO]:
            report[f"srl_k{k}"]["minus_" + ref] = paired(scores[f"srl_k{k}"] - scores[ref], rng)
    text = json.dumps(report, indent=2)
    (args.out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
