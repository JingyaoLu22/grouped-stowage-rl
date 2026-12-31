"""Fixed, deterministic slot sequencers.

The RL agent never chooses slots. A sequencer returns the complete ordered list
of vessel slots to fill, computed once from the reset state.

Why a full list is well defined for `StowageEnv`: the env's sequencer
(`StowageEnv._get_next_vessel_slot`) picks the unfilled odd-bay vessel slot with
the smallest (bay, tier, row) among slots whose group still has a container in
the yard. Each filled slot consumes exactly one container *of its own group*,
so group availability after t steps depends only on the first t slots, never on
which containers were chosen. The sequence is therefore action-independent;
`EnvDefaultSequencer(check_independence=True)` verifies this per instance.
"""

from __future__ import annotations

import copy
import json
from typing import List, Sequence, Tuple

import numpy as np
from envs.stowage_gym import StowageEnv

from .instance import BAY, GRP, OCC, ROW, TIER


class SlotSequencer:
    """Interface: `plan(env)` -> ordered vessel slot indices for a freshly reset env."""

    name = "base"
    #: True iff the plan is identical to what `StowageEnv.step` itself selects.
    matches_env_internal = False

    def plan(self, env: StowageEnv) -> List[int]:  # pragma: no cover - interface
        raise NotImplementedError


def _simulate_env_sequence(env: StowageEnv, pick: str) -> List[int]:
    sim = copy.deepcopy(env)
    seq: List[int] = []
    while sim.current_vessel_slot is not None:
        seq.append(int(sim.current_vessel_slot))
        valid = sim._get_valid_yard_actions()
        if len(valid) == 0:
            raise RuntimeError("env sequencer produced a slot without a feasible container")
        a = int(valid[0] if pick == "first" else valid[-1])
        _, _, terminated, _, _ = sim.step(a)
        if terminated:
            break
    return seq


class EnvDefaultSequencer(SlotSequencer):
    """Reuses the environment's own sequencer by simulating it on a copy."""

    name = "env_default"
    matches_env_internal = True

    def __init__(self, check_independence: bool = False):
        self.check_independence = check_independence

    def plan(self, env: StowageEnv) -> List[int]:
        seq = _simulate_env_sequence(env, "first")
        if self.check_independence:
            other = _simulate_env_sequence(env, "last")
            if other != seq:
                raise RuntimeError(
                    "slot sequence depends on container choices; a fixed group plan is invalid"
                )
        return seq


class OrderedSequencer(SlotSequencer):
    """Sorts candidate slots by coordinate keys, then skips slots of exhausted groups.

    `keys=("bay", "tier", "row")` reproduces `StowageEnv._get_next_vessel_slot`
    (tested). Other key orders give alternative fixed sequencers; they must still
    respect vessel-stack support, which `validate_sequence` checks.
    """

    _COL = {"bay": BAY, "row": ROW, "tier": TIER}

    def __init__(self, keys: Sequence[str] = ("bay", "tier", "row"), descending: Sequence[str] = ()):
        self.keys = tuple(keys)
        self.descending = set(descending)
        self.name = "ordered_" + "-".join(("-" if k in self.descending else "") + k for k in self.keys)
        self.matches_env_internal = self.keys == ("bay", "tier", "row") and not self.descending

    def plan(self, env: StowageEnv) -> List[int]:
        vs, ys = env.vessel_state, env.yard_state
        cand = np.where((vs[:, OCC] == 0) & (vs[:, BAY] % 2 == 1))[0]
        cols = []
        for k in reversed(self.keys):  # np.lexsort: last key is primary
            v = vs[cand, self._COL[k]].astype(np.int64)
            cols.append(-v if k in self.descending else v)
        order = cand[np.lexsort(tuple(cols))]
        supply = {}
        for g in ys[(ys[:, OCC] == 1), GRP]:
            supply[int(g)] = supply.get(int(g), 0) + 1
        seq = []
        for s in order:
            g = int(vs[s, GRP])
            if supply.get(g, 0) > 0:
                supply[g] -= 1
                seq.append(int(s))
        return seq


class LoadingStrategy(SlotSequencer):
    """Loading strategies from the literature, bay after bay, with the hold of a bay before its deck.

    Steenken, Winter and Zimmermann (Stowage and Transport Optimization in Ship Planning, Sec. 2.3) name
    the two strategies used in ship planning, layer by layer and column-wise, both starting at the water
    side. They treat hold and deck as separate partial bays. Patent application KR20090115274A (Pusan
    National University) lists the directions of stack-wise work in the hold: from one side to the other
    or from the middle to both sides. Work on deck goes tier by tier, from one side to the other (Fig. 5),
    so `column` differs from `column-side` in the hold only.

    Rows follow the ship convention also used by `StowageEnv.render`: row 1 is in the middle, odd rows lie
    on one side and even rows on the other (5 3 1 2 4). So ascending row numbers mean middle to both sides.
    The top tier is the deck, as in cargo_rules.py. `layer` from the middle is the default of `StowageEnv`.
    """

    def __init__(self, by: str, start: str):
        assert by in ("layer", "column") and start in ("middle", "side")
        self.by, self.start = by, start
        self.name = by if start == "middle" else f"{by}-side"
        self.matches_env_internal = self.name == "layer"

    def plan(self, env: StowageEnv) -> List[int]:
        vs, deck_tier = env.vessel_state, env.vessel_shape[2]

        def key(slot):
            bay, row, tier = (int(x) for x in vs[slot, [BAY, ROW, TIER]])
            side = -row if row % 2 else row  # 5 3 1 2 4
            across = row if self.start == "middle" else side
            if self.by == "layer":
                return bay, tier, across
            return (bay, 1, side, tier) if tier == deck_tier else (bay, 0, across, tier)

        return sorted(OrderedSequencer().plan(env), key=key)


class MixedSequencer(SlotSequencer):
    """One of the four loading strategies per instance, drawn from the instance seed. For training only."""

    name = "mixed"
    STREAM = 8000000  # separate from the random streams of the yard and the cargo

    def plan(self, env: StowageEnv) -> List[int]:
        rng = np.random.default_rng((self.STREAM, int(env.seed)))
        return STRATEGIES[list(STRATEGIES)[rng.integers(len(STRATEGIES))]].plan(env)


class FileSequencer(SlotSequencer):
    """A client sequence: a JSON list of [bay, row, tier] vessel coordinates in loading order.

    Coordinates are those of `env.vessel_state`: bays 1, 3, 5, ... and rows and tiers from 1, tier 1 at
    the bottom. The same sequence is used for every instance.
    """

    def __init__(self, path: str):
        self.name = f"file:{path}"
        with open(path) as f:
            self.coords = [tuple(int(x) for x in slot) for slot in json.load(f)]

    def plan(self, env: StowageEnv) -> List[int]:
        index = {tuple(int(x) for x in row[:3]): i for i, row in enumerate(env.vessel_state)}
        unknown = [c for c in self.coords if c not in index]
        if unknown:
            raise ValueError(f"{self.name}: no vessel slot at (bay, row, tier) {unknown[:3]}")
        return [index[c] for c in self.coords]


STRATEGIES = {
    s.name: s for s in (LoadingStrategy(by, start) for by in ("layer", "column") for start in ("middle", "side"))
}


def make_sequencer(spec: str, check_independence: bool = False) -> SlotSequencer:
    """`env_default`, a name in STRATEGIES, `mixed`, `ordered:<keys>` or `file:<path>`."""
    if spec in STRATEGIES:
        return STRATEGIES[spec]
    if spec == "env_default":
        return EnvDefaultSequencer(check_independence=check_independence)
    if spec == "mixed":
        return MixedSequencer()
    if spec.startswith("file:"):
        return FileSequencer(spec.split(":", 1)[1])
    if spec.startswith("ordered:"):
        keys = [k.strip() for k in spec.split(":", 1)[1].split(",")]
        desc = [k[1:] for k in keys if k.startswith("-")]
        return OrderedSequencer([k.lstrip("-") for k in keys], descending=desc)
    raise ValueError(f"unknown sequencer {spec}")


def validate_sequence(env: StowageEnv, seq: Sequence[int]) -> List[str]:
    """Return a list of problems (empty if the sequence is executable and physically ordered)."""
    problems: List[str] = []
    vs, ys = env.vessel_state, env.yard_state
    if len(set(seq)) != len(seq):
        problems.append("duplicate slots")
    supply = {}
    for g in ys[(ys[:, OCC] == 1), GRP]:
        supply[int(g)] = supply.get(int(g), 0) + 1
    filled: set[Tuple[int, int, int]] = set()
    for s in seq:
        if vs[s, BAY] % 2 == 0:
            problems.append(f"slot {s} is an even (40ft) bay coordinate")
        if vs[s, OCC] == 1:
            problems.append(f"slot {s} already occupied")
        g = int(vs[s, GRP])
        supply[g] = supply.get(g, 0) - 1
        if supply[g] < 0:
            problems.append(f"slot {s}: group {g} exhausted")
        b, r, t = (int(x) for x in vs[s, :3])
        if (
            t > 1
            and (b, r, t - 1) not in filled
            and not any(
                vs[i, OCC] == 1 and tuple(int(x) for x in vs[i, :3]) == (b, r, t - 1) for i in range(len(vs))
            )
        ):
            problems.append(f"slot {s} at tier {t} is filled before the tier below it (no support)")
        filled.add((b, r, t))
    return problems
