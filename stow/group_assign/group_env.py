"""Iterative group-assignment MDP (IS-MDP adaptation) on top of `StowageEnv`.

Planning proceeds in groups of K consecutive slots from a fixed sequencer.
Inside a group the agent makes K internal selections: at stage j it picks a
feasible, still unassigned container for slot j of the group. Selections are
applied to a *virtual* copy of the yard (exact replica of the env transition),
so occupancy, stack heights and incremental shifters stay correct during
construction. After the last stage the whole group is committed to the real
`StowageEnv` through K ordinary `env.step` calls in slot order; the
shifters reported by the env are the ground truth and are cross-checked
against the virtual prediction (`verify=True`).

Why committing a whole group is faithful here (checked at runtime):
  * the slot sequence is action independent (see `sequencer.py`);
  * `StowageEnv` dynamics are deterministic after reset;
  * every container in the yard is retrievable (shifters are a cost, not a
    constraint), so the env accepts exactly the assignments the masks allow.
Under these conditions the committed group yields the same physical result as
executing the same assignments one by one. With stochastic dynamics or
multi-crane timing (SPGE-MC / SPAEC) this would no longer hold, which is why
those environments are out of scope for the group formulation.

Transition / reward / discount conventions:
  reward_timing="commit"      : reward 0 at internal stages, -(group shifters)
                                at the committing stage (paper-faithful IS-MDP).
  reward_timing="incremental" : -(shifters of that selection) at every stage,
                                computed in the virtual state (same total).
  discount_mode="per_assignment": discount 1 inside a group, gamma**n at the
                                commit, n = assignments in the group.
  discount_mode="per_group"   : 1 inside, gamma at the commit (horizon depends on K).
  discount_mode="per_step"    : gamma at every internal selection.
With gamma = 1 (default) all combinations optimise the same undiscounted total.

Container sizes (`container_sizes` in the env config): the virtual state also tracks the size of
every vessel stack, so the mask of each stage follows the size rule of `SizedStowageEnv`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from envs.stowage_size import OPEN, make_stowage_env, uses_size_features

from .instance import SizeState, StowageInstance, YardModel
from .sequencer import make_sequencer, validate_sequence

CONT_FEATURES = 16
SLOT_FEATURES = 16
GLOBAL_FEATURES = 10
SIZE_FEATURES = (2, 4, 2)  # extra container, slot and global features with container sizes
RULE_FEATURES = (6, 5)  # extra container and slot features with the optional cargo rules (cargo_rules.py)


def feature_dims(sizes: bool = False, cargo: int = 0) -> Tuple[int, int, int]:
    """Number of container, slot and global features.

    `cargo`: 0 (or False) none, 1 (or True) mass and reefer demand / power and remaining stack
    capacity, 2 also the attributes of the optional cargo rules.
    """
    level = int(cargo)
    extra_c = (2 if level else 0) + (RULE_FEATURES[0] if level >= 2 else 0)
    extra_s = (2 if level else 0) + (RULE_FEATURES[1] if level >= 2 else 0)
    base = (CONT_FEATURES + extra_c, SLOT_FEATURES + extra_s, GLOBAL_FEATURES)
    return tuple(b + e for b, e in zip(base, SIZE_FEATURES)) if sizes else base


def cargo_level(env_config: Dict) -> int:
    """Feature level of a cargo environment for `feature_dims` (ignores `cargo_features`)."""
    if env_config.get("cargo") is None:
        return 0
    return 2 if env_config["cargo"].get("rules") else 1


class DeadEndError(RuntimeError):
    pass


@dataclass
class GroupEnvConfig:
    group_size: int = 4
    lookahead_slots: int = 0  # extra upcoming slots shown as context only (control experiment)
    reward_timing: str = "commit"  # commit | incremental
    gamma: float = 1.0
    discount_mode: str = "per_assignment"  # per_assignment | per_group | per_step
    feasibility_filter: str = "counts"  # none | counts | matching
    on_dead_end: str = "raise"  # raise | truncate
    max_candidates: Optional[int] = None  # candidate pruning (changes the feasible space!)
    verify: bool = True
    sequencer: str = "env_default"  # see make_sequencer; with cargo use environment.cargo.sequencer
    check_sequence_independence: bool = False
    # full: engineered stack-relational summaries (container features 11-15) included
    # minimal: those summaries zeroed; the attention must learn stack interactions itself
    feature_set: str = "full"
    # all:   every container in the yard is an encoder token (original behaviour)
    # group: only containers that are candidates for a pending slot of the current group,
    #        plus every container in their stacks (blockers and those below); cost depends
    #        on K and stack height, not on the yard size
    token_scope: str = "all"
    # padded token count for token_scope=group. None = no padding (inference only);
    # training needs a fixed value large enough to hold the current slot's candidate stacks.
    max_tokens: Optional[int] = None

    def __post_init__(self):
        assert self.group_size >= 1
        assert self.reward_timing in ("commit", "incremental")
        assert self.discount_mode in ("per_assignment", "per_group", "per_step")
        assert self.feasibility_filter in ("none", "counts", "matching")
        assert self.on_dead_end in ("raise", "truncate")
        assert 0.0 <= self.gamma <= 1.0
        assert self.feature_set in ("full", "minimal")
        assert self.token_scope in ("all", "group")
        assert self.max_tokens is None or self.max_tokens >= 1


@dataclass
class StepResult:
    obs: Optional[Dict[str, np.ndarray]]
    reward: float
    discount: float
    done: bool
    info: Dict = field(default_factory=dict)


class GroupAssignmentEnv:
    """K-stage construction of container-slot groups; commits each group to `StowageEnv`."""

    supports_cargo = False

    def __init__(
        self,
        env_config: Dict,
        cfg: GroupEnvConfig,
        pair_allowed: Optional[Callable[[StowageInstance, int, int], bool]] = None,
    ):
        self.cargo = env_config.get("cargo") is not None
        show = self.cargo and env_config.get("cargo_features", True)
        self.cargo_features = cargo_level(env_config) if show else 0
        if self.cargo and not self.supports_cargo:
            raise ValueError("Cargo requires SRLGroupEnv for joint actions or the point-to-point simulator")
        if self.cargo and cfg.sequencer != "env_default":
            raise ValueError(
                "With cargo the simulator owns the sequence: set environment.cargo.sequencer instead"
            )
        self.env_config = dict(env_config)
        self.cfg = cfg
        self.sized = bool(self.env_config.get("container_sizes"))
        self.size_features = uses_size_features(self.env_config)
        if self.sized and (pair_allowed is not None or cfg.feasibility_filter == "matching"):
            raise ValueError(
                "container sizes have their own exact feasibility check; pair_allowed and matching are unsupported"
            )
        self.base = make_stowage_env(self.env_config)
        self.sequencer = make_sequencer(cfg.sequencer, cfg.check_sequence_independence)
        self.pair_allowed = pair_allowed  # optional extra constraint hook (position, container)
        self.n_context = cfg.group_size + cfg.lookahead_slots
        self.stats: Dict[str, float] = {}
        self.reset_stats()
        self.inst: Optional[StowageInstance] = None
        self.done = True

    # ------------------------------------------------------------------ bookkeeping
    def reset_stats(self):
        self.stats = {
            k: 0.0
            for k in (
                "internal_steps",
                "commits",
                "physical_steps",
                "episodes",
                "dead_end_events",
                "feasible_candidates",
                "pruned_candidates",
                "mask_time",
                "feature_time",
                "feasibility_time",
                "commit_time",
                "verify_time",
                "sequence_time",
            )
        }

    @property
    def n_containers(self) -> int:
        return int(self.base.num_containers)

    # ------------------------------------------------------------------ episode control
    def reset(self, instance_seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        if instance_seed is not None:
            self.base.seed = int(instance_seed)  # StowageEnv reads self.seed in _initialize_containers
        self.base.reset()
        t0 = time.perf_counter()
        # CargoStowageEnv already built the exact fixed sequence on reset.
        seq = self.base.inst.slot_sequence if self.cargo else self.sequencer.plan(self.base)
        if not self.sequencer.matches_env_internal:
            problems = validate_sequence(self.base, seq)
            if problems:
                raise ValueError(
                    f"sequencer {self.sequencer.name} produced an invalid sequence: {problems[:3]}"
                )
        self.stats["sequence_time"] += time.perf_counter() - t0
        self.inst = self.base.inst if self.cargo else StowageInstance.from_env(self.base, seq)
        if self.inst.n_containers != self.n_containers:
            raise RuntimeError("container count mismatch")
        self.demand = self.inst.demand_positions()
        self.real = YardModel(self.inst)
        self.real_sizes = SizeState(self.inst) if self.sized else None
        self.pos = 0  # committed assignments
        self.total_shifters = 0
        self.dead_end = False
        self.done = self.inst.horizon == 0
        self.stats["episodes"] += 1
        if not self.done:
            self._start_group()
        return self.observe() if not self.done else None

    def _start_group(self):
        H = self.inst.horizon
        self.group_positions = list(range(self.pos, min(self.pos + self.cfg.group_size, H)))
        self.stage = 0
        self.virtual = self.real.copy()
        self.virtual_sizes = self.real_sizes.copy() if self.sized else None
        self.selected: List[int] = []
        self.stage_shifters: List[int] = []
        self.stage_levels: List[int] = []
        self._mask: Optional[np.ndarray] = None
        if self.cfg.feasibility_filter != "none":
            self._check_supply()

    def _check_supply(self):
        """Counts check: every remaining demand of every group has a container left."""
        t0 = time.perf_counter()
        rem = self.inst.slot_group[self.pos :]
        for g in np.unique(rem):
            supply = int(np.sum(self.virtual.present & (self.inst.group == g)))
            if supply < int(np.sum(rem == g)):
                self.stats["feasibility_time"] += time.perf_counter() - t0
                self._dead_end(f"group {g} has {supply} containers for {int(np.sum(rem == g))} demands")
                return
        self.stats["feasibility_time"] += time.perf_counter() - t0

    def _dead_end(self, why: str):
        self.stats["dead_end_events"] += 1
        if self.cfg.on_dead_end == "raise":
            raise DeadEndError(why)
        self.dead_end = True
        self.done = True

    # ------------------------------------------------------------------ masks
    @property
    def current_position(self) -> int:
        return self.group_positions[self.stage]

    def _base_mask(self, position: int, yard: YardModel, excluded: Tuple[int, ...] = ()) -> np.ndarray:
        g = self.inst.slot_group[position]
        m = yard.present & (self.inst.group == g)
        if excluded:
            m[list(excluded)] = False
        if self.pair_allowed is not None:
            for c in np.where(m)[0]:
                if not self.pair_allowed(self.inst, position, int(c)):
                    m[c] = False
        return m

    def legal_mask(self) -> np.ndarray:
        """Mask of the current stage (computed once per stage by `observe`)."""
        if self._mask is None:
            self._mask = self._compute_mask()
        return self._mask

    def _compute_mask(self) -> np.ndarray:
        t0 = time.perf_counter()
        m = self._base_mask(self.current_position, self.virtual)
        if self.sized:
            m &= np.isin(self.inst.size, self.virtual_sizes.allowed(self.current_position))
        self.stats["mask_time"] += time.perf_counter() - t0
        if self.cfg.feasibility_filter == "matching" and self.stage < len(self.group_positions) - 1:
            t1 = time.perf_counter()
            for c in np.where(m)[0]:
                if not self._group_completable(int(c)):
                    m[c] = False
            self.stats["feasibility_time"] += time.perf_counter() - t1
        n_feasible = int(m.sum())
        self.stats["feasible_candidates"] += n_feasible
        if self.cfg.max_candidates is not None and n_feasible > self.cfg.max_candidates:
            idx = np.where(m)[0]
            key = np.lexsort((self.virtual.level[idx], self.virtual.n_above_all()[idx]))
            keep = idx[key[: self.cfg.max_candidates]]
            self.stats["pruned_candidates"] += n_feasible - len(keep)
            m = np.zeros_like(m)
            m[keep] = True
        return m

    def _group_completable(self, c: int) -> bool:
        """Bipartite matching check: can the rest of the group be filled after picking c?"""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching

        rest = self.group_positions[self.stage + 1 :]
        if not rest:
            return True
        excluded = tuple(self.selected) + (c,)
        rows, cols = [], []
        for r, p in enumerate(rest):
            for cc in np.where(self._base_mask(p, self.virtual, excluded))[0]:
                rows.append(r), cols.append(int(cc))
        if not rows:
            return False
        graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(rest), self.n_containers))
        match = maximum_bipartite_matching(graph, perm_type="column")
        return bool(np.all(match >= 0))

    # ------------------------------------------------------------------ transition
    def step(self, c: int) -> StepResult:
        if self.done:
            raise RuntimeError("step() on a finished episode")
        c = int(c)
        if not self.legal_mask()[c]:
            raise ValueError(f"illegal container {c} at position {self.current_position}")
        if self.sized:
            self.virtual_sizes.place(self.current_position, int(self.inst.size[c]))
        self.stage_levels.append(int(self.virtual.level[c]))
        shifters = self.virtual.retrieve(c)
        self.selected.append(c)
        self.stage_shifters.append(shifters)
        self._mask = None
        self.stats["internal_steps"] += 1
        gamma = self.cfg.gamma
        last = self.stage == len(self.group_positions) - 1
        info: Dict = {"stage": self.stage, "committed": False, "virtual_shifters": shifters}

        if not last:
            self.stage += 1
            reward = -float(shifters) if self.cfg.reward_timing == "incremental" else 0.0
            discount = gamma if self.cfg.discount_mode == "per_step" else 1.0
            obs = self.observe()
            if not np.any(obs["mask"]):
                self._dead_end("no feasible container for the next stage")
                return StepResult(None, reward, discount, True, dict(info, dead_end=True))
            return StepResult(obs, reward, discount, False, info)

        group_shifters = self._commit()
        n = len(self.group_positions)
        if self.cfg.reward_timing == "incremental":
            reward = -float(shifters)
        else:
            reward = -float(group_shifters)
        discount = {"per_assignment": gamma**n, "per_group": gamma, "per_step": gamma}[self.cfg.discount_mode]
        info.update(
            committed=True, group_shifters=group_shifters, total_shifters=self.total_shifters, group_size=n
        )
        self.done = self.pos >= self.inst.horizon
        if not self.done:
            self._start_group()
            if self.done:  # dead end detected by the supply check (truncate mode)
                return StepResult(None, reward, discount, True, dict(info, dead_end=True))
            obs = self.observe()
            if not np.any(obs["mask"]):
                self._dead_end("no feasible container at the start of a group")
                return StepResult(None, reward, discount, True, dict(info, dead_end=True))
            return StepResult(obs, reward, discount, False, info)
        info["completed"] = True
        if self.sequencer.matches_env_internal and self.base.current_vessel_slot is not None:
            raise RuntimeError("env reports remaining slots although the planned sequence is exhausted")
        return StepResult(None, reward, discount, True, info)

    def _commit(self) -> int:
        t0 = time.perf_counter()
        total = 0
        for p, c, predicted in zip(self.group_positions, self.selected, self.stage_shifters):
            slot = self.inst.slot_sequence[p]
            if self.sequencer.matches_env_internal:
                if self.base.current_vessel_slot != slot:
                    raise RuntimeError(
                        f"env sequencer at slot {self.base.current_vessel_slot}, plan expects {slot}"
                    )
            else:
                self.base.current_vessel_slot = slot
            a = self.real.yard_index(c)
            real_pred = self.real.retrieve(c)
            _, _, _, _, info = self.base.step(a)
            env_shifters = int(info["shifters"])
            if self.cfg.verify and not (env_shifters == real_pred == predicted):
                raise RuntimeError(
                    f"shifter mismatch at position {p}: virtual {predicted}, model {real_pred}, env {env_shifters}"
                )
            total += env_shifters
            self.stats["physical_steps"] += 1
        if self.sized:
            self.real_sizes = self.virtual_sizes
        self.total_shifters = int(info["total_shifters"])
        self.pos = self.group_positions[-1] + 1
        self.stats["commits"] += 1
        self.stats["commit_time"] += time.perf_counter() - t0
        if self.cfg.verify:
            t1 = time.perf_counter()
            if not self.real.matches_env(self.base):
                raise RuntimeError("yard model diverged from StowageEnv after commit")
            if self.sized and not np.array_equal(self.real_sizes.stack_size, self.base.stack_size):
                raise RuntimeError("vessel-stack sizes diverged from SizedStowageEnv after commit")
            self.stats["verify_time"] += time.perf_counter() - t1
        return total

    # ------------------------------------------------------------------ observation
    def observe(self) -> Dict[str, np.ndarray]:
        t0 = time.perf_counter()
        obs = _build_observation(self)
        self.stats["feature_time"] += time.perf_counter() - t0
        return obs


def _build_observation(env: GroupAssignmentEnv) -> Dict[str, np.ndarray]:
    inst, yard, cfg = env.inst, env.virtual, env.cfg
    N, H, K = inst.n_containers, max(inst.horizon, 1), cfg.group_size
    nb, nr, nt = inst.yard_dims
    vb = max(len(inst.vessel_bay_values), 1)
    _, vr, vt = inst.vessel_dims
    p = env.current_position  # global position of the slot being decided
    BIG = 1.0

    # Containers of one kind are interchangeable: same group, and same size if sizes are shown. With sizes,
    # a slot demands every kind of its group that fits its vessel stack (both sizes while the stack is open).
    sized = env.size_features
    n_sizes = 2 if sized else 1
    kind = inst.group * n_sizes + (inst.size if sized else 0)
    n_kinds = inst.n_groups * n_sizes
    slot_size = env.virtual_sizes.slot_size(np.arange(inst.horizon)) if sized else None

    def fits(positions, s):
        return (slot_size[positions] == OPEN) | (slot_size[positions] == s)

    # next demand offset and remaining demand for every kind, measured from position p
    next_off = np.full(n_kinds, BIG, dtype=np.float32)
    rem = np.zeros(n_kinds, dtype=np.float32)
    for g, d in env.demand.items():
        for s in range(n_sizes):
            ds = d[fits(d, s)] if sized else d
            k = np.searchsorted(ds, p)
            if k < len(ds):
                next_off[g * n_sizes + s] = (ds[k] - p) / H
                rem[g * n_sizes + s] = len(ds) - k
    supply = np.bincount(kind[yard.present], minlength=n_kinds).astype(np.float32)

    present = yard.present
    level = yard.level
    heights = yard.heights()
    n_above = yard.n_above_all()
    gcur = int(inst.slot_group[p])
    pending = env.group_positions[env.stage :]
    pending_groups = inst.slot_group[pending]

    # token set: all containers, or only the stacks that hold candidates of the group's pending slots
    if cfg.token_scope == "group":
        cand = present & np.isin(inst.group, np.unique(pending_groups))
        cur_stacks = np.unique(inst.stack[present & (inst.group == gcur)])
        other_stacks = np.setdiff1d(np.unique(inst.stack[cand]), cur_stacks)
        loop_stacks = np.concatenate([cur_stacks, other_stacks]).astype(
            np.int64
        )  # current slot's stacks first
        tokens = np.array([c for s in loop_stacks for c in yard.stacks[s]], dtype=np.int64)
    else:
        loop_stacks = range(len(yard.stacks))
        tokens = None

    n_cf, n_sf, n_gf = feature_dims(sized, env.cargo_features)
    cf = np.zeros((N, n_cf), dtype=np.float32)
    bay_index = np.searchsorted(inst.yard_bay_values, inst.stack_bay)
    cf[:, 0] = present
    cf[:, 1] = (bay_index[inst.stack] + 0.5) / max(nb, 1)
    cf[:, 2] = (inst.stack_row[inst.stack] - 0.5) / max(nr, 1)
    cf[:, 3] = (level + 1) / nt
    cf[:, 4] = heights[inst.stack] / nt
    cf[:, 5] = n_above / nt
    cf[:, 6] = inst.group == gcur
    cf[:, 7] = np.bincount(pending_groups, minlength=inst.n_groups).astype(np.float32)[inst.group] / K
    nd = next_off[kind]
    cf[:, 8] = nd
    cf[:, 9] = rem[kind] / np.maximum(supply[kind], 1.0)
    cf[:, 10] = rem[kind] == 0
    for s_idx in loop_stacks:
        st = yard.stacks[s_idx]
        if not st:
            continue
        nds = nd[st]
        never = rem[kind[st]] == 0
        for k, c in enumerate(st):
            below, above = nds[:k], nds[k + 1 :]
            cf[c, 11] = np.sum(below < nds[k]) / nt
            cf[c, 12] = below.min() if k > 0 else BIG
            cf[c, 13] = above.min() if k + 1 < len(st) else BIG
            cf[c, 14] = np.sum(above < nds[k]) / nt
            cf[c, 15] = np.sum(never[k + 1 :]) / nt
    if cfg.feature_set == "minimal":
        cf[:, 11:16] = 0.0
    if sized:
        cf[:, 16] = inst.size
        cf[:, 17] = [bool(fits(p, s)) for s in inst.size]
    c0 = CONT_FEATURES + (SIZE_FEATURES[0] if sized else 0)
    rules = env.base.rules if env.cargo_features >= 2 else None
    if env.cargo_features:
        cf[:, c0] = env.base.mass_t / 26
        cf[:, c0 + 1] = env.base.needs_power
    if rules is not None:
        cf[:, c0 + 2] = rules.weight_class / 2
        cf[:, c0 + 3] = rules.high_cube
        cf[:, c0 + 4] = rules.pallet_wide
        cf[:, c0 + 5] = rules.deck_req == 1
        cf[:, c0 + 6] = rules.deck_req == 0
        if rules.priority is not None:
            cf[:, c0 + 7] = rules.priority / max(int(rules.priority.max()), 1)
    cf[~present] = 0.0

    S = env.n_context
    sf = np.zeros((S, n_sf), dtype=np.float32)
    smeta = np.full((S, 3 if sized else 2), -1, dtype=np.int16)
    ctx_positions = list(env.group_positions) + list(
        range(
            env.group_positions[-1] + 1, min(env.group_positions[-1] + 1 + cfg.lookahead_slots, inst.horizon)
        )
    )
    min_above = np.full(n_kinds, BIG, dtype=np.float32)
    zero_cost = np.zeros(n_kinds, dtype=np.float32)
    for g in np.unique(inst.slot_group[ctx_positions]):  # only groups shown in slot tokens are needed
        for k in range(g * n_sizes, (g + 1) * n_sizes):
            sel = present & (kind == k)
            if np.any(sel):
                min_above[k] = n_above[sel].min() / nt
                zero_cost[k] = np.sum(n_above[sel] == 0)
    if env.cargo_features:
        # Vessel stacks as they are when slot q is filled: also count the boxes picked earlier in this
        # group. This matters only when two slots of a group lie in the same vessel stack.
        picked = list(zip(env.group_positions, env.selected))
        mass_left, hc_left = env.base.stack_remaining_t, env.base.hc_room

        def picked_below(q):
            return [(u, c) for u, c in picked if u < q and inst.slot_stack[u] == inst.slot_stack[q]]

    vbay_index = np.searchsorted(inst.vessel_bay_values, inst.slot_coords[:, 0]) if inst.horizon else None
    for s, q in enumerate(ctx_positions):
        g = int(inst.slot_group[q])
        kinds = [g * n_sizes + z for z in range(n_sizes) if not sized or fits(q, z)]  # demanded by this slot
        in_group = s < len(env.group_positions)
        filled = in_group and s < env.stage
        sf[s, 0] = 1.0
        sf[s, 1] = in_group
        sf[s, 2] = not in_group
        sf[s, 3] = in_group and s == env.stage
        sf[s, 4] = filled
        sf[s, 5] = (q - p) / H
        sf[s, 6] = (vbay_index[q] + 0.5) / vb
        sf[s, 7] = (inst.slot_coords[q, 1] - 0.5) / max(vr, 1)
        sf[s, 8] = inst.slot_coords[q, 2] / max(vt, 1)
        sf[s, 9] = min(supply[kinds].sum() / max(rem[kinds].max(), 1.0), 2.0) / 2.0
        sf[s, 10] = min_above[kinds].min()
        sf[s, 11] = zero_cost[kinds].sum() / (S if env.cargo else K)
        s0 = SLOT_FEATURES + (SIZE_FEATURES[1] if sized else 0)
        if env.cargo_features:
            sf[s, s0] = env.base.powered[q]
            below = picked_below(q)
            room = mass_left[inst.slot_stack[q]] - sum(env.base.mass_t[c] for _, c in below)
            sf[s, s0 + 1] = room / env.base.limit_t
        if rules is not None:
            sf[s, s0 + 2] = rules.slot_class[q] >= 0
            sf[s, s0 + 3] = max(int(rules.slot_class[q]), 0) / 2
            sf[s, s0 + 4] = rules.wide[q]
            sf[s, s0 + 5] = rules.deck[q]
            if hc_left is not None:
                used = sum(rules.high_cube[c] and not rules.deck[u] for u, c in below)
                sf[s, s0 + 6] = (hc_left[inst.slot_stack[q]] - used) / max(vt, 1)
        if filled:
            c = env.selected[s]
            sf[s, 12] = env.stage_shifters[s] / nt
            sf[s, 13] = (env.stage_levels[s] + 1) / nt  # tier of the chosen container at retrieval
            sf[s, 14] = (bay_index[inst.stack[c]] + 0.5) / max(nb, 1)
            sf[s, 15] = (inst.stack_row[inst.stack[c]] - 0.5) / max(nr, 1)
        if sized:
            left = supply[2 * g : 2 * g + 2]
            sf[s, 16] = slot_size[q] == 0
            sf[s, 17] = slot_size[q] == 1
            sf[s, 18] = slot_size[q] == OPEN
            sf[s, 19] = left[1] / max(left.sum(), 1.0)  # share of 40ft among the group's containers
            smeta[s, 2] = slot_size[q]
        smeta[s, 0] = g
        smeta[s, 1] = env.selected[s] if filled else -1

    unpaid = sum(env.stage_shifters) if cfg.reward_timing == "commit" else 0
    gf = np.zeros(n_gf, dtype=np.float32)
    n_group = len(env.group_positions)
    gf[0] = p / H
    gf[1] = (H - p) / H
    gf[2] = env.stage / K
    gf[3] = n_group / K
    gf[4] = env.stage == n_group - 1
    gf[5] = unpaid / nt
    gf[6] = present.sum() / max(N, 1)
    gf[7] = np.sum(rem > 0) / max(n_kinds, 1)
    gf[8] = (n_group - 1 - env.stage) / K
    gf[9] = np.log1p(H) / np.log(1000.0)

    if sized:
        gf[10] = np.mean(env.virtual_sizes.stack_size == OPEN)
        gf[11] = inst.size[present].mean() if present.any() else 0.0

    cmeta = np.stack([inst.stack, level, inst.group] + ([inst.size] if sized else []), axis=1).astype(
        np.int16
    )
    mask = env.legal_mask()
    if tokens is None:
        cont_ids = np.arange(N, dtype=np.int32)
    else:
        # max_tokens=None: no padding (variable length; fine for single-observation inference).
        # Batched training (replay) needs a fixed max_tokens; the learners enforce it.
        M = cfg.max_tokens or len(tokens)
        if len(tokens) > M:  # drop trailing stacks; the current slot's stacks come first
            env.stats["truncated_tokens"] = env.stats.get("truncated_tokens", 0.0) + (len(tokens) - M)
            tokens = tokens[:M]
            if np.any(mask & ~np.isin(np.arange(N), tokens)):
                raise ValueError(
                    f"max_tokens={M} too small: legal candidates of the current slot were dropped"
                )
        n_tok = len(tokens)
        cf_t = np.zeros((M, n_cf), dtype=np.float32)
        cm_t = np.full(
            (M, cmeta.shape[1]), -1, dtype=np.int16
        )  # level -1 marks padding (key-masked in attention)
        mk_t = np.zeros(M, dtype=bool)
        cont_ids = np.full(M, -1, dtype=np.int32)
        cf_t[:n_tok], cm_t[:n_tok], mk_t[:n_tok], cont_ids[:n_tok] = (
            cf[tokens],
            cmeta[tokens],
            mask[tokens],
            tokens,
        )
        cf, cmeta, mask = cf_t, cm_t, mk_t
        env.stats["tokens"] = env.stats.get("tokens", 0.0) + n_tok
    return {
        "cont": cf,
        "cont_meta": cmeta,
        "slot": sf,
        "slot_meta": smeta,
        "glob": gf,
        "mask": mask,
        "stage": np.int16(env.stage),
        "cont_ids": cont_ids,  # token index -> container id (identity for token_scope=all)
    }
