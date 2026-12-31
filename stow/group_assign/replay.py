"""Replay buffer of internal decision steps.

Each stored observation includes its own action mask, so the bootstrap target
of transition t always uses the mask of s_{t+1}. (The existing
`algorithms/DQN.py` evaluates next-state Q-values with the mask of s_t, because
`MaskableReplayBuffer` stores only one mask per transition. That baseline is
left unchanged; this buffer does not share the issue.)

Decision steps of one environment are written contiguously, so the next
observation of slot i is slot i+1. Transition i becomes sampleable once slot
i+1 has been written, or immediately if it is terminal.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


class StageReplay:
    def __init__(self, capacity: int, example_obs: Dict[str, np.ndarray], float_dtype=np.float16):
        self.capacity = int(capacity)
        self.obs = {}
        for k, v in example_obs.items():
            v = np.asarray(v)
            dt = float_dtype if v.dtype.kind == "f" else v.dtype
            self.obs[k] = np.zeros((self.capacity,) + v.shape, dtype=dt)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.discount = np.zeros(self.capacity, dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=bool)
        self.valid = np.zeros(self.capacity, dtype=bool)
        self.ptr = 0
        self.size = 0
        self._pending_prev = False  # previous slot is waiting for its next observation

    def add(
        self, obs: Dict[str, np.ndarray], action: int, reward: float, discount: float, done: bool
    ) -> None:
        i = self.ptr
        prev = (i - 1) % self.capacity
        if self._pending_prev:
            self.valid[prev] = True  # its next observation is the one written now
        for k, arr in self.obs.items():
            arr[i] = obs[k]
        self.action[i] = action
        self.reward[i] = reward
        self.discount[i] = discount
        self.done[i] = done
        # Slot i+1 still holds an older observation, so transition i waits for the next add.
        # Older transitions (j, j+1) not touched by this write remain consistent pairs.
        self.valid[i] = bool(done)
        self._pending_prev = not done
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def end_episode_without_terminal(self) -> None:
        """Call when an episode is abandoned mid-way (e.g. end of training); drops the pending link."""
        self._pending_prev = False

    def sample(self, batch_size: int, rng: np.random.Generator):
        candidates = np.flatnonzero(self.valid[: self.size])
        idx = candidates[rng.integers(0, len(candidates), size=batch_size)]
        nxt = (idx + 1) % self.capacity
        obs = {k: v[idx] for k, v in self.obs.items()}
        next_obs = {k: v[nxt] for k, v in self.obs.items()}
        return obs, self.action[idx], self.reward[idx], self.discount[idx], self.done[idx], next_obs

    @property
    def n_sampleable(self) -> int:
        return int(self.valid[: self.size].sum())
