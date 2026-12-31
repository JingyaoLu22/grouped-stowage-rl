"""Fixed-sequence, single-crane STOW with stack mass limits and active reefers.

`cargo.sequencer` selects the loading order (group_assign/sequencer.py: layer, layer-side, column,
column-side, mixed or file:<path>; default layer). All attributes are generated in the default order and belong to containers
and vessel slots, so for one seed every sequencer gets the same yard, cargo and vessel.

Each action is still a current yard coordinate. Only legal candidates have nonzero
observation rows. This is a local policy observation, not the hidden feasible plan.
"""

import gymnasium as gym
import numpy as np
from group_assign.cargo import CargoMask, synthetic_data
from group_assign.cargo_chain import ChainCargoMask
from group_assign.cargo_rules import synthetic_rules
from group_assign.instance import StowageInstance
from group_assign.sequencer import OrderedSequencer, make_sequencer, validate_sequence

from .stowage_size import OCC, SizedStowageEnv

FEATURES = (
    "available",
    "above",
    "below",
    "above_overlapping",
    "below_overlapping",
    "forty_ft",
    "mass",
    "active_reefer",
    "powered_slot",
    "capacity_left",
    "progress",
)


class CargoStowageEnv(SizedStowageEnv):
    def __init__(self, config, render_mode=None):
        super().__init__(config, render_mode)
        if not config.get("container_sizes") or not self.size_lookahead or self.action_mask != "default":
            raise ValueError("Cargo requires container_sizes, lookahead and the default action mask")
        self.show_cargo = config.get("cargo_features", True)
        self.show_size = config.get("size_features", True)
        self.limit_t = config["cargo"]["stack_limit_t"]
        self.n_powered = config["cargo"]["powered_slots"]
        self.n_active = config["cargo"].get("active_reefers", 5)
        self.rules_cfg = config["cargo"].get("rules") or None
        mode = config["cargo"].get("mask", "triples")
        if mode in ("bay", "triples"):
            # "triples" is the original S2 spelling. The same algorithm now handles four tiers.
            self.mask_type = CargoMask
        elif mode == "chain" and self.rules_cfg:
            # Classes crossing bays require one completion test across the linked stacks.
            from group_assign.cargo_general import GeneralCargoMask

            self.mask_type = GeneralCargoMask
        elif mode == "chain":
            self.mask_type = ChainCargoMask
        else:
            raise ValueError(f"Unknown cargo mask: {mode}")
        self.sequencer = make_sequencer(config["cargo"].get("sequencer", "layer"))
        self.inst = None
        if (
            self.limit_t < 18 * self.vessel_shape[2]
            or not 0 <= self.n_active <= self.n_powered <= self.num_containers
        ):
            raise ValueError(
                "The synthetic plan requires at least 18 t per tier and a plug for each active reefer"
            )
        self.observation_space = gym.spaces.Box(
            0.0, 1.0, (self.total_yard_coords, len(FEATURES)), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        # StowageEnv.reset does not initialize Gym's generator itself.
        gym.Env.reset(self, seed=seed)
        if seed is not None:
            self.seed = int(seed)
        return super().reset()

    def _reset(self):
        self.inst = None  # the base class picks its own first slot until the sequence is known
        super()._reset()
        inst = StowageInstance.from_env(self, OrderedSequencer().plan(self))
        self.rules = self.hc_room = None
        if self.rules_cfg:
            self.mass_t, self.needs_power, rank, _, ref = synthetic_data(
                inst, self.seed, self.n_active, return_plan=True
            )
            self.rules, self.mass_t = synthetic_rules(inst, ref, self.mass_t, self.seed, self.rules_cfg)
            if self.rules.hc_cap is not None:
                self.hc_room = self.rules.hc_cap.copy()
        else:
            self.mass_t, self.needs_power, rank, _ = synthetic_data(inst, self.seed, self.n_active)
        self.powered = rank < self.n_powered
        if not self.sequencer.matches_env_internal:
            inst = self._resequence(inst)
        self.inst = inst
        self.current_vessel_slot = self._get_next_vessel_slot()
        self.stack_remaining_t = np.full(self.n_vessel_stacks, self.limit_t)
        extra = {} if self.rules is None else {"rules": self.rules}
        self.cargo_mask = self.mask_type(
            inst, self.mass_t, self.needs_power, self.powered, self.limit_t, **extra
        )
        self.yard_ids = np.full(self.total_yard_coords, -1, dtype=int)
        self.yard_ids[self.yard_state[:, OCC] == 1] = np.arange(inst.n_containers)
        self._valid = None
        # A pair whose demand windows cannot overlap contributes a fixed cost
        # regardless of the retrieval policy. Expose both raw and overlapping counts.
        fits = inst.group[:, None] == inst.slot_group
        if self.show_cargo:
            fits &= ~self.needs_power[:, None] | self.powered
        self._first = fits.argmax(axis=1)
        self._last = inst.horizon - 1 - fits[:, ::-1].argmax(axis=1)

    def _resequence(self, inst):
        """Put the loading order of `self.sequencer` on the finished instance."""
        seq = self.sequencer.plan(self)
        problems = validate_sequence(self, seq)
        if sorted(seq) != sorted(inst.slot_sequence):
            problems.append(f"{len(set(seq))} of {inst.horizon} slots are covered")
        if problems:
            raise ValueError(f"invalid sequence from {self.sequencer.name}: {problems[:3]}")
        position = {slot: t for t, slot in enumerate(inst.slot_sequence)}
        order = np.array([position[slot] for slot in seq])
        self.powered = self.powered[order]
        if self.rules is not None:
            self.rules = self.rules.reorder(order)
        return StowageInstance.from_env(self, seq)

    def _get_next_vessel_slot(self):
        if self.inst is None or self.sequencer.matches_env_internal:
            return super()._get_next_vessel_slot()
        t = self.vessel_slots_filled
        return self.inst.slot_sequence[t] if t < self.inst.horizon else None

    def _get_valid_yard_actions(self):
        if self.current_vessel_slot is None:
            return np.empty(0, dtype=int)
        if self._valid is None:
            t = self.vessel_slots_filled
            if self.current_vessel_slot != self.inst.slot_sequence[t]:
                raise ValueError("The current slot differs from the fixed slot sequence")
            candidates = self.cargo_mask.allowed(t)
            self._valid = np.flatnonzero(np.isin(self.yard_ids, candidates))
            if not self._valid.size:
                raise RuntimeError(f"No feasible continuation at seed {self.seed}, step {t}")
        return self._valid

    def action_masks(self):
        mask = np.zeros(self.total_yard_coords, dtype=bool)
        mask[self._get_valid_yard_actions()] = True
        return mask

    def _process_shifters(self, action, vessel_slot):
        t = self.vessel_slots_filled
        c = int(self.yard_ids[action])
        shifters = super()._process_shifters(action, vessel_slot)
        # Yard coordinates are contiguous in ascending tier order within each stack.
        top = action + shifters
        self.yard_ids[action:top] = self.yard_ids[action + 1 : top + 1]
        self.yard_ids[top] = -1
        self.stack_remaining_t[self.inst.slot_stack[t]] -= self.mass_t[c]
        if self.hc_room is not None and self.rules.high_cube[c] and not self.rules.deck[t]:
            self.hc_room[self.inst.slot_stack[t]] -= 1
        self.cargo_mask.place(t, c)
        self._valid = None
        return shifters

    def _create_observation(self):
        obs = np.zeros(self.observation_space.shape, np.float32)
        t = self.vessel_slots_filled
        tiers = self.yard_shape[2]

        def overlapping(ids, c):
            # Can another box be requested before this candidate's last slot?
            return np.count_nonzero(np.maximum(self._first[ids], t + 1) < self._last[c])

        for a in self._get_valid_yard_actions():
            c = self.yard_ids[a]
            base = a - a % tiers
            below = self.yard_ids[base:a]
            above = self.yard_ids[a + 1 : base + tiers]
            above = above[above >= 0]
            obs[a] = (
                1,
                len(above) / tiers,
                len(below) / tiers,
                overlapping(above, c) / tiers,
                overlapping(below, c) / tiers,
                self.inst.size[c],
                self.mass_t[c] / 26,
                self.needs_power[c],
                self.powered[t],
                self.stack_remaining_t[self.inst.slot_stack[t]] / self.limit_t,
                t / self.inst.horizon,
            )
        if not self.show_cargo:
            obs[:, FEATURES.index("mass") : FEATURES.index("progress")] = 0
        if not self.show_size:
            obs[:, FEATURES.index("forty_ft")] = 0
        return obs
