"""Evaluate baselines and trained policies on the same held-out instances.

    uv run stow/eval_group.py --config scenario_s2.yaml \
        --methods random greedy unblock rolling_milp:4 rolling_milp:8 milp \
                  group:runs/group/s2_dqn_K4_s0 sb3:runs/group/s2_p2p_ppo_s0 \
        --out results/group/s2

Methods
  random            uniform feasible container per slot (seeded)
  greedy            port of the existing heuristic_best_action (origin/heuristic, a414b95)
  greedy_la:N       same heuristic with its `lookahead=N` option
  unblock           Heuristic (min shifters, tie-break on urgency below)
  rolling_milp:W    grouped exact optimisation over windows of W slots (myopic beyond W)
  milp              full-horizon exact MILP (offline, complete information)
  enumeration       existing DFS solver (algorithms/enumeration.py), tiny instances only
  ilp_existing      existing ilp_solver.py (requires `pulp`; skipped otherwise)
  group:<run_dir>   trained GroupDQN checkpoint
  sb3:<run_dir>     trained SB3 point-to-point baseline (train_p2p_baseline.py)
Every shifter count comes from StowageEnv itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

# Module execution starts one directory above the STOW packages.
if __package__:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from envs.stowage_gym import StowageEnv
from envs.stowage_size import make_stowage_env, uses_size_features
from group_assign.config import compose_config, seed_list
from group_assign.evaluation import run_group_policy, summarize
from group_assign.group_env import GroupAssignmentEnv, GroupEnvConfig, make_sequencer
from group_assign.heuristics import (
    execute_plan,
    greedy_unblock_plan,
    random_plan,
    run_env_policy,
    yunqi_greedy_action,
)
from group_assign.instance import StowageInstance
from group_assign.milp import rolling_window_plan, solve_full
from group_assign.nets import GroupNet, to_torch


def fresh_env(env_cfg: Dict, seed: int) -> StowageEnv:
    env = make_stowage_env(dict(env_cfg, seed=int(seed)))
    env.reset()
    return env


def instance_of(env_cfg: Dict, seed: int, sequencer: str) -> StowageInstance:
    env = fresh_env(env_cfg, seed)
    return StowageInstance.from_env(env, make_sequencer(sequencer).plan(env))


def eval_plan_method(name, env_cfg, seeds, sequencer, make_plan) -> List[Dict]:
    rows = []
    override = not make_sequencer(sequencer).matches_env_internal
    for s in seeds:
        t0 = time.perf_counter()
        inst = instance_of(env_cfg, s, sequencer)
        plan, extra = make_plan(inst, s)
        t_plan = time.perf_counter() - t0
        res = execute_plan(fresh_env(env_cfg, s), inst, plan, override_slots=override)
        rows.append(
            {
                "method": name,
                "seed": s,
                "shifters": res["total_shifters"],
                "completed": 1,
                "end_to_end_s": t_plan,
                **extra,
            }
        )
    return rows


def load_group_policy(run_dir: str, group_env_overrides: Dict | None = None):
    """Load a trained group policy. `group_env_overrides` (e.g. {"token_scope": "group"}) replaces
    fields of the run's GroupEnvConfig at evaluation time, for zero-shot tests of new settings."""
    with open(os.path.join(run_dir, "run_config.json")) as f:
        meta = json.load(f)
    cfg = meta["config"]
    gcfg = GroupEnvConfig(**{**cfg.get("group_env", {}), **(group_env_overrides or {})})
    ckpt = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=False)
    net = GroupNet(gcfg.group_size, sizes=uses_size_features(cfg["environment"]), **cfg.get("network", {}))
    net.load_state_dict(ckpt["state_dict"])
    net.psharing_level = ckpt.get("psharing_level", 0)
    net.eval()

    @torch.no_grad()
    def act(obs):
        q, _ = net(to_torch({k: np.asarray(v)[None] for k, v in obs.items()}, torch.device("cpu")))
        return int(obs["cont_ids"][int(q[0].argmax().item())])  # token index -> container id

    return cfg, gcfg, act, net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--methods", nargs="+", default=["random", "greedy", "unblock", "rolling_milp:4", "milp"])
    ap.add_argument("--milp_time_limit", type=float, default=120.0)
    ap.add_argument("--window_time_limit", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--group_env_set",
        action="append",
        default=[],
        help="override a GroupEnvConfig field of loaded group policies, e.g. token_scope=group",
    )
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (recorded for timing)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = compose_config(args.config, args.set)
    env_cfg = cfg["environment"]
    seeds = seed_list(cfg["instances"]["eval"])
    sequencer = cfg.get("group_env", {}).get("sequencer", "env_default")
    rows: List[Dict] = []
    notes: Dict[str, str] = {}
    milp_ref: Dict[int, float] = {}

    for m in args.methods:
        print(f"== {m}", flush=True)
        if m == "random":
            rows += eval_plan_method(
                m,
                env_cfg,
                seeds,
                sequencer,
                lambda inst, s: (random_plan(inst, np.random.default_rng(s)), {}),
            )
        elif m == "greedy" or m.startswith("greedy_la:"):
            la = int(m.split(":")[1]) if ":" in m else 0
            if sequencer != "env_default":
                notes[m] = "skipped: the existing heuristic follows the env's internal sequencer"
                continue
            for s in seeds:
                r = run_env_policy(fresh_env(env_cfg, s), lambda e: yunqi_greedy_action(e, la))
                rows.append(
                    {
                        "method": m,
                        "seed": s,
                        "shifters": r["total_shifters"],
                        "completed": int(r["completed"]),
                        "end_to_end_s": r["decision_time_s"],
                    }
                )
        elif m == "unblock":
            rows += eval_plan_method(
                m, env_cfg, seeds, sequencer, lambda inst, s: (greedy_unblock_plan(inst), {})
            )
        elif m.startswith("rolling_milp:"):
            W = int(m.split(":")[1])

            def mk(inst, s, W=W):
                plan, st = rolling_window_plan(inst, W, time_limit=args.window_time_limit)
                return plan, {
                    "solver_time_s": st["solve_time"],
                    "non_optimal_windows": st["non_optimal_windows"],
                }

            rows += eval_plan_method(m, env_cfg, seeds, sequencer, mk)
        elif m == "milp":

            def mk(inst, s):
                res = solve_full(inst, time_limit=args.milp_time_limit)
                if not res.has_solution:
                    raise RuntimeError(f"MILP found no solution for seed {s} ({res.status})")
                return [res.assignment[t] for t in range(inst.horizon)], {
                    "status": res.status,
                    "dual_bound": res.dual_bound,
                    "gap": res.gap,
                    "solver_time_s": res.solve_time,
                    "build_time_s": res.build_time,
                    "n_binary": res.n_binary,
                }

            mrows = eval_plan_method(m, env_cfg, seeds, sequencer, mk)
            for r in mrows:
                if r["status"] == "optimal":
                    milp_ref[r["seed"]] = r["shifters"]
            rows += mrows
            notes[m] = f"time limit {args.milp_time_limit}s per instance (HiGHS via scipy.optimize.milp)"
        elif m == "enumeration":
            from algorithms.enumeration import enumeration_solver

            for s in seeds:
                env = fresh_env(env_cfg, s)
                if env.num_containers > 12:
                    notes[m] = "skipped: exponential DFS, only for <= 12 containers"
                    break
                t0 = time.perf_counter()
                _, best = enumeration_solver(env)
                rows.append(
                    {
                        "method": m,
                        "seed": s,
                        "shifters": int(-best),
                        "completed": 1,
                        "end_to_end_s": time.perf_counter() - t0,
                    }
                )
        elif m.startswith("ilp_existing"):
            try:
                from ilp_solver import ILPStowageSolver
            except ImportError as e:
                notes[m] = f"skipped: {e} (try `uv run --extra ilp ...`)"
                continue
            la = int(m.split(":")[1]) if ":" in m else 3
            for s in seeds:
                env = make_stowage_env(dict(env_cfg, seed=int(s)))
                t0 = time.perf_counter()
                _, _, info = ILPStowageSolver(env, lookahead_steps=la, time_limit=10).solve_episode()
                rows.append(
                    {
                        "method": m,
                        "seed": s,
                        "shifters": int(info["total_shifters"]),
                        "completed": int(env.current_vessel_slot is None),
                        "end_to_end_s": time.perf_counter() - t0,
                    }
                )
            notes[m] = f"existing heuristic lookahead ILP (lookahead_steps={la}); not an exact formulation"
        elif m.startswith("group:"):
            run_dir = m.split(":", 1)[1]
            import yaml as _yaml

            overrides = {
                kv.split("=", 1)[0]: _yaml.safe_load(kv.split("=", 1)[1]) for kv in args.group_env_set
            }
            rcfg, gcfg, act, net = load_group_policy(run_dir, overrides)
            genv = GroupAssignmentEnv(env_cfg, gcfg)
            res = run_group_policy(genv, act, seeds)
            label = f"group:{os.path.basename(os.path.normpath(run_dir))}" + (
                "" if not args.group_env_set else "[" + ",".join(args.group_env_set) + "]"
            )
            for r in res["rows"]:
                rows.append({"method": label, **r})
            notes[label] = f"K={gcfg.group_size}, params={net.parameter_counts()['total_active']}"
        elif m.startswith("sb3:"):
            from group_assign.sb3_baseline import algo_registry, evaluate_sb3

            run_dir = m.split(":", 1)[1]
            with open(os.path.join(run_dir, "summary.json")) as f:
                summ = json.load(f)
            algo = summ["config"]["p2p"]["algorithm"]
            model = algo_registry()[algo].load(os.path.join(run_dir, "model.zip"), device="cpu")
            res = evaluate_sb3(model, env_cfg, seeds)
            label = f"sb3:{os.path.basename(os.path.normpath(run_dir))}"
            for r in res["rows"]:
                rows.append({"method": label, **r})
            notes[label] = f"{algo}, params={summ['parameters']}"
        else:
            raise ValueError(f"unknown method {m}")

    for r in rows:
        if r["seed"] in milp_ref:
            r["gap_to_optimal"] = r["shifters"] - milp_ref[r["seed"]]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    summary = {}
    for m in methods:
        mr = [r for r in rows if r["method"] == m]
        summary[m] = {
            "shifters": summarize([r["shifters"] for r in mr]),
            "completion_rate": float(np.mean([r["completed"] for r in mr])),
            "end_to_end_s": summarize([r.get("end_to_end_s", 0.0) for r in mr]),
            "gap_to_optimal": summarize([r["gap_to_optimal"] for r in mr if "gap_to_optimal" in r]),
            "note": notes.get(m, ""),
        }
        if m == "milp":
            summary[m]["status_counts"] = {
                s: sum(r["status"] == s for r in mr) for s in {r["status"] for r in mr}
            }
    print(
        f"\n{'method':38s} {'mean':>7s} {'95% CI':>15s} {'median':>7s} {'gap*':>6s} {'done':>5s} {'time/inst':>10s}"
    )
    for m in methods:
        s, g = summary[m]["shifters"], summary[m]["gap_to_optimal"]
        gap = f"{g['mean']:.2f}" if g.get("n") else "-"
        print(
            f"{m:38s} {s['mean']:7.2f} {s['ci95_low']:7.2f}-{s['ci95_high']:<7.2f} {s['median']:7.1f} {gap:>6s} "
            f"{summary[m]['completion_rate']:5.2f} {summary[m]['end_to_end_s']['mean']:9.3f}s"
        )
    print("* mean gap to the proven MILP optimum on instances where the MILP status is optimal")
    for k, v in notes.items():
        print(f"note [{k}]: {v}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(args.out, "per_instance.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump({"config": cfg, "seeds": seeds, "summary": summary}, f, indent=2, default=str)
        print(f"wrote {args.out}/per_instance.csv and summary.json")


if __name__ == "__main__":
    main()
