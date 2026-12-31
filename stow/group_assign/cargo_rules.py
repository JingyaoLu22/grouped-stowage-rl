"""Optional cargo rules from the loadmaster rule table, on top of length, stack mass and reefer power.

Every rule is off unless its key appears under `environment.cargo.rules`:

    weight class       slot_class_fraction    This share of slots requires the weight class of its box
                                              (light <= 14 t, medium 15-20 t, heavy >= 21 t).
    vertical weight    vertical_tolerance_t   A box may be at most this much heavier than the box directly
                                              below it in the same vessel stack, so lighter boxes go on top.
    high cube          high_cube_fraction     This share of boxes is high cube. Below the hatch cover (all
                       high_cube_slack        tiers except the top one) each stack has clearance for a fixed
                                              number of them: the count in the hidden plan, plus one more
                                              with probability `high_cube_slack`.
    pallet wide        pallet_wide            Number of pallet-wide boxes. They fit only in wide slots.
                       wide_slots             Number of wide slots. Other boxes may also use them.
    deck restriction   deck_only, hold_only   Number of boxes that must go on deck (top tier) or in the hold.
    discharge priority priority_levels        Not a constraint. Each box gets an onward-connection priority
                                              and `priority_inversions` counts later boxes stowed above
                                              earlier boxes of the same discharge class, apart from reshuffles.

The attributes are synthetic. They come from the hidden random feasible plan that already generates
masses and reefers in `cargo.synthetic_data`, so every instance keeps a complete loading. The masks,
the MILP and the policies never see that plan. With `vertical_tolerance_t` the masses of each stack in
the hidden plan are reordered heaviest at the bottom. That keeps the stack totals and so the mass limit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

import numpy as np

CLASS_NAMES = ("light", "medium", "heavy")


def weight_class(mass_t: np.ndarray) -> np.ndarray:
    return np.digitize(mass_t, [15, 21])  # 0: <= 14 t, 1: 15-20 t, 2: >= 21 t


@dataclass
class CargoRules:
    weight_class: np.ndarray  # per box
    slot_class: np.ndarray  # per position, -1 when the slot does not specify a class
    tolerance_t: Optional[float]  # None disables the vertical rule
    high_cube: np.ndarray  # per box
    hc_cap: Optional[np.ndarray]  # per vessel stack, None disables the clearance rule
    deck: np.ndarray  # per position: top tier
    pallet_wide: np.ndarray  # per box
    wide: np.ndarray  # per position
    deck_req: np.ndarray  # per box: -1 anywhere, 0 hold only, 1 deck only
    priority: Optional[np.ndarray]  # per box, 0 leaves first; None without priorities
    stack_of: np.ndarray  # vessel stack of each position

    def reorder(self, order: np.ndarray) -> "CargoRules":
        """The same rules for another slot sequence whose position t was position order[t]."""
        per_position = ("slot_class", "deck", "wide", "stack_of")
        return replace(self, **{name: getattr(self, name)[order] for name in per_position})

    def pair_ok(self) -> np.ndarray:
        """[box, position] edges allowed by the rules that look at one box and one slot."""
        ok = (self.slot_class < 0)[None, :] | (self.weight_class[:, None] == self.slot_class[None, :])
        ok &= ~self.pallet_wide[:, None] | self.wide[None, :]
        ok &= (self.deck_req[:, None] < 0) | (self.deck_req[:, None] == self.deck[None, :])
        return ok

    def stack_ok(self, positions, boxes, mass_t) -> bool:
        """Rules over one complete vessel stack. `positions` run from the bottom tier upwards."""
        if self.tolerance_t is not None:
            m = mass_t[list(boxes)]
            if np.any(m[1:] - m[:-1] > self.tolerance_t):
                return False
        if self.hc_cap is not None:
            hold = [c for t, c in zip(positions, boxes) if not self.deck[t]]
            v = self.stack_of[positions[0]]
            if int(self.high_cube[hold].sum()) > self.hc_cap[v]:
                return False
        return True

    def check(self, inst, plan, mass_t) -> None:
        """Raise if a complete plan breaks a rule. Independent of the masks."""
        ids = np.asarray(plan)
        if not self.pair_ok()[ids, np.arange(len(ids))].all():
            raise RuntimeError("Weight class, pallet-wide or deck rule broken")
        for v in np.unique(inst.slot_stack):
            times = np.flatnonzero(inst.slot_stack == v)
            if not self.stack_ok(times.tolist(), ids[times].tolist(), mass_t):
                raise RuntimeError(f"Vertical weight or high-cube rule broken in stack {v}")


def synthetic_rules(inst, ref: np.ndarray, mass_t: np.ndarray, seed: int, cfg: Dict):
    """Return (rules, mass_t). `mass_t` is reordered within stacks when the vertical rule is on."""
    rng = np.random.default_rng(seed + 6000000)  # separate stream: the existing attributes stay as they are
    N, H = inst.n_containers, inst.horizon
    if N != H:
        raise ValueError("The rules assume one box per position")
    mass_t = mass_t.copy()
    deck = inst.slot_coords[:, 2] == inst.vessel_dims[2]
    stacks = [np.flatnonzero(inst.slot_stack == v) for v in range(int(inst.slot_stack.max()) + 1)]

    tol = cfg.get("vertical_tolerance_t")
    if tol is not None:
        for times in stacks:
            ids = ref[times]
            mass_t[ids] = np.sort(mass_t[ids])[::-1]
    wclass = weight_class(mass_t)

    slot_class = np.full(H, -1, dtype=int)
    f = cfg.get("slot_class_fraction")
    if f:
        spec = rng.random(H) < f
        slot_class[spec] = wclass[ref[spec]]

    high_cube = np.zeros(N, dtype=bool)
    hc_cap = None
    if cfg.get("high_cube_fraction"):
        high_cube = rng.random(N) < cfg["high_cube_fraction"]
        slack = cfg.get("high_cube_slack", 0.5)
        hc_cap = np.zeros(len(stacks), dtype=int)
        for v, times in enumerate(stacks):
            hold = times[~deck[times]]
            used = int(high_cube[ref[hold]].sum())
            hc_cap[v] = min(len(hold), used + int(rng.random() < slack))

    pallet_wide = np.zeros(N, dtype=bool)
    wide = np.zeros(H, dtype=bool)
    n_pw = int(cfg.get("pallet_wide", 0))
    if n_pw:
        n_wide = int(cfg.get("wide_slots", n_pw))
        if not n_pw <= n_wide <= H:
            raise ValueError("Need at least one wide slot per pallet-wide box")
        pos_of = np.empty(N, dtype=int)
        pos_of[ref] = np.arange(H)
        pallet_wide[rng.choice(N, n_pw, replace=False)] = True
        wide[pos_of[pallet_wide]] = True
        extra = rng.choice(np.flatnonzero(~wide), n_wide - n_pw, replace=False)
        wide[extra] = True

    deck_req = np.full(N, -1, dtype=int)
    for key, where, value in (("deck_only", deck, 1), ("hold_only", ~deck, 0)):
        n = int(cfg.get(key, 0))
        if n:
            pick = rng.choice(np.flatnonzero(where), n, replace=False)
            deck_req[ref[pick]] = value

    priority = None
    if cfg.get("priority_levels"):
        priority = rng.integers(0, int(cfg["priority_levels"]), N)

    rules = CargoRules(
        weight_class=wclass,
        slot_class=slot_class,
        tolerance_t=None if tol is None else float(tol),
        high_cube=high_cube,
        hc_cap=hc_cap,
        deck=deck,
        pallet_wide=pallet_wide,
        wide=wide,
        deck_req=deck_req,
        priority=priority,
        stack_of=inst.slot_stack,
    )
    rules.check(inst, ref, mass_t)  # the hidden plan must satisfy every rule
    return rules, mass_t


def priority_inversions(inst, plan, priority) -> int:
    """Pairs in one vessel stack and discharge class where the upper box leaves later than the lower."""
    if priority is None:
        return 0
    ids = np.asarray(plan)
    total = 0
    for v in np.unique(inst.slot_stack):
        times = np.flatnonzero(inst.slot_stack == v)  # bottom to top
        boxes = ids[times]
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                lower, upper = boxes[a], boxes[b]
                if inst.group[lower] == inst.group[upper] and priority[upper] > priority[lower]:
                    total += 1
    return total
