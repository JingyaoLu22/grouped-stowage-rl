"""How much harder does each rule layer make S2? Same instance seeds for every scenario.

    uv run --locked python stow/experiments/scenario_complexity.py --cases 30

Along one uniformly random legal rollout per case, each step records the legal boxes (exact
completion check), the "local" boxes that pass every rule visible at that slot alone, and the
traps: local boxes that leave no complete loading. At each group start the number of feasible
joint actions for K = 4 is counted. The MILP gives the optimum, its size and solve time.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # stow/, where the packages live

import argparse
import json
import time

import numpy as np
from envs.stowage_size import OPEN, make_stowage_env
from group_assign.cargo_milp import CargoModel
from group_assign.config import load_config
from group_assign.group_env import make_sequencer
from group_assign.instance import SizeState, StowageInstance, YardModel
from group_assign.milp import solve_full

SCENARIOS = {
    "classes": "scenario_s2.yaml",
    "+lengths": "scenario_s2_size.yaml",
    "+mass, reefer": "scenario_s2_cargo.yaml",
    "+5 new rules": "scenario_s2_rules.yaml",
}


class State:
    """Planning state with exact legal sets and single-slot ("local") checks for one scenario."""

    def __init__(self, cfg, seed):
        env = make_stowage_env(dict(cfg, seed=seed))
        env.reset(seed=seed) if cfg.get("cargo") else env.reset()
        self.cargo = cfg.get("cargo") is not None
        self.inst = env.inst if self.cargo else StowageInstance.from_env(env, make_sequencer("env_default").plan(env))
        self.env = env
        self.sizes = SizeState(self.inst) if self.inst.size is not None else None
        self.yard = YardModel(self.inst)
        self.rules = getattr(env, "rules", None)
        if self.cargo:
            self.room = np.full(int(self.inst.slot_stack.max()) + 1, float(env.limit_t))
            self.edge = self.rules.pair_ok() if self.rules is not None else None
            self.hc_room = None if self.rules is None or self.rules.hc_cap is None else self.rules.hc_cap.copy()
        self.below = {}  # vessel stack -> last box placed in it
        if self.inst.slot_stack is not None:
            self.stack_of = self.inst.slot_stack
        else:  # without lengths the instance does not record stacks; derive them from (bay, row)
            self.stack_of = np.unique(self.inst.slot_coords[:, :2], axis=0, return_inverse=True)[1].ravel()
        self.t = 0

    def present_group(self, t):
        return np.flatnonzero(self.yard.present & (self.inst.group == self.inst.slot_group[t]))

    def local(self, t):
        v, out = self.stack_of[t], []
        for c in self.present_group(t):
            if self.sizes is not None and self.sizes.stack_size[v] not in (OPEN, self.inst.size[c]):
                continue
            if self.cargo:
                e = self.env
                if e.mass_t[c] > self.room[v] or (e.needs_power[c] and not e.powered[t]):
                    continue
                r = self.rules
                if r is not None:
                    if not self.edge[c, t]:
                        continue
                    low = self.below.get(v)
                    if r.tolerance_t is not None and low is not None and e.mass_t[c] - e.mass_t[low] > r.tolerance_t:
                        continue
                    if self.hc_room is not None and r.high_cube[c] and not r.deck[t] and self.hc_room[v] <= 0:
                        continue
            out.append(int(c))
        return out

    def legal(self, t):
        if self.cargo:
            return list(self.env.cargo_mask.allowed(t))
        cand = self.present_group(t)
        if self.sizes is not None:
            cand = cand[np.isin(self.inst.size[cand], self.sizes.allowed(t))]
        return [int(c) for c in cand]

    def place(self, t, c):
        v = self.stack_of[t]
        shifters = self.yard.retrieve(c)
        if self.sizes is not None:
            self.sizes.place(t, int(self.inst.size[c]))
        if self.cargo:
            self.env.cargo_mask.place(t, c)
            self.room[v] -= self.env.mass_t[c]
            if self.hc_room is not None and self.rules.high_cube[c] and not self.rules.deck[t]:
                self.hc_room[v] -= 1
        self.below[v] = c
        return shifters

    def joint_count(self, t, width=4):
        if self.cargo:
            return len(self.env.cargo_mask.joint_actions(t, width))
        end = min(t + width, self.inst.horizon)

        def count(u, used, sizes):
            if u == end:
                return 1
            cand = self.present_group(u)
            cand = [c for c in cand if c not in used]
            if sizes is not None:
                ok = sizes.allowed(u)
                cand = [c for c in cand if self.inst.size[c] in ok]
            total = 0
            for c in cand:
                nxt = None
                if sizes is not None:
                    nxt = sizes.copy()
                    nxt.place(u, int(self.inst.size[c]))
                total += count(u + 1, used | {c}, nxt)
            return total

        return count(t, frozenset(), self.sizes)

    def milp(self):
        start = time.perf_counter()
        if self.cargo:
            e = self.env
            m = CargoModel(self.inst, e.mass_t, e.needs_power, e.powered, e.limit_t, rules=self.rules)
            _, value, _ = m.solve(time_limit=300)
            return value, m.first_y - len({int(v) for v in self.inst.slot_stack}), m.matrix.shape[0], time.perf_counter() - start
        res = solve_full(self.inst, time_limit=300)
        return res.objective, res.n_binary, res.n_constraints, time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=30)
    ap.add_argument("--start", type=int, default=2000000)
    ap.add_argument("--out", type=Path, default=Path("results/scenario_complexity.json"))
    args = ap.parse_args()
    report = {}
    for name, file in SCENARIOS.items():
        cfg = load_config(file)["environment"]
        m = {k: [] for k in ("legal", "forced", "trap", "trap_step", "joint", "mask_ms", "random", "milp",
                             "binaries", "rows", "milp_s")}
        for seed in range(args.start, args.start + args.cases):
            st, rng = State(cfg, seed), np.random.default_rng(seed)
            total = 0
            for t in range(st.inst.horizon):
                if t % 4 == 0:
                    m["joint"].append(st.joint_count(t))
                t0 = time.perf_counter()
                legal = st.legal(t)
                m["mask_ms"].append(1000 * (time.perf_counter() - t0))
                local = st.local(t)
                assert set(legal) <= set(local), (name, seed, t)
                m["legal"].append(len(legal))
                m["forced"].append(len(legal) == 1)
                m["trap"].append((len(local) - len(legal)) / len(local))
                m["trap_step"].append(len(local) > len(legal))
                total += st.place(t, int(rng.choice(legal)))
            m["random"].append(total)
            value, nb, nr, sec = State(cfg, seed).milp()
            m.update({k: m[k] + [x] for k, x in zip(("milp", "binaries", "rows", "milp_s"), (value, nb, nr, sec))})
        r = {
            "legal_per_step": float(np.mean(m["legal"])),
            "forced_steps": float(np.mean(m["forced"])),
            "trap_share_of_local": float(np.mean(m["trap"])),
            "steps_with_trap": float(np.mean(m["trap_step"])),
            "joint_actions_k4_median": float(np.median(m["joint"])),
            "joint_actions_k4_mean": float(np.mean(m["joint"])),
            "legality_check_ms": float(np.mean(m["mask_ms"])),
            "random_plan": float(np.mean(m["random"])),
            "milp_optimum": float(np.mean(m["milp"])),
            "headroom": float(np.mean(m["random"]) - np.mean(m["milp"])),
            "milp_binaries": float(np.mean(m["binaries"])),
            "milp_rows": float(np.mean(m["rows"])),
            "milp_seconds": float(np.mean(m["milp_s"])),
        }
        report[name] = r
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"cases": args.cases, "start": args.start, "scenarios": report}, f, indent=2)


if __name__ == "__main__":
    main()
