"""Ring buffer of group transitions (s, a, r, discount, done); s' is the next stored entry."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .group_state import obs_keys


class GroupReplay:
    """Consecutive transitions are stored consecutively, so s' of entry i is the state of entry
    i + 1 unless i is terminal. The newest entry is only sampled if it is terminal (its successor
    has not been written yet)."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.data: Dict[str, np.ndarray] = {}
        self.size = 0
        self.head = 0  # next write position

    def __len__(self) -> int:
        return self.size

    def add(self, obs: Dict[str, np.ndarray], sel: np.ndarray, reward: float, discount: float, done: bool):
        if not self.data:
            self.keys = obs_keys(obs)
            for k in self.keys:
                if k == "joint":
                    # Store only real feasible tuples, without worst-case padding.
                    self.data[k] = np.empty(self.capacity, dtype=object)
                    continue
                v = np.asarray(obs[k])
                dt = np.float16 if v.dtype == np.float32 else v.dtype
                self.data[k] = np.zeros((self.capacity,) + v.shape, dtype=dt)
            self.data["sel"] = np.zeros((self.capacity, len(sel)), dtype=np.int16)
            self.data["reward"] = np.zeros(self.capacity, dtype=np.float32)
            self.data["discount"] = np.zeros(self.capacity, dtype=np.float32)
            self.data["done"] = np.zeros(self.capacity, dtype=bool)
        i = self.head
        for k in self.keys:
            self.data[k][i] = obs[k]
        self.data["sel"][i], self.data["reward"][i] = sel, reward
        self.data["discount"][i], self.data["done"][i] = discount, done
        self.head = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _valid_indices(self, rng: np.random.Generator, n: int) -> np.ndarray:
        newest = (self.head - 1) % self.capacity
        if self.data["done"][newest]:
            return rng.integers(0, self.size, size=n)
        if self.size < 2:
            raise RuntimeError("no complete transition stored yet")
        off = rng.integers(0, self.size - 1, size=n)  # offsets from the oldest, newest excluded
        oldest = (self.head - self.size) % self.capacity
        return (oldest + off) % self.capacity

    def sample(self, rng: np.random.Generator, n: int) -> Dict[str, Dict[str, np.ndarray] | np.ndarray]:
        idx = self._valid_indices(rng, n)
        nxt = (idx + 1) % self.capacity
        get = lambda i: {k: self._cast(self.data[k][i]) for k in self.keys}  # noqa: E731
        return {
            "obs": get(idx),
            "next_obs": get(nxt),
            "sel": self.data["sel"][idx].astype(np.int64),
            "reward": self.data["reward"][idx],
            "discount": self.data["discount"][idx],
            "done": self.data["done"][idx],
        }

    @staticmethod
    def _cast(v: np.ndarray) -> np.ndarray:
        return v.astype(np.float32) if v.dtype == np.float16 else v

    # ------------------------------------------------------------------ checkpointing
    def state_dict(self) -> Dict:
        return {
            "capacity": self.capacity,
            "size": self.size,
            "head": self.head,
            "data": {k: v[: self.size].copy() for k, v in self.data.items()},
        }

    def load_state_dict(self, st: Optional[Dict]):
        self.capacity, self.size, self.head = st["capacity"], st["size"], st["head"]
        self.data = {}
        for k, v in st["data"].items():
            full = np.zeros((self.capacity,) + v.shape[1:], dtype=v.dtype)
            full[: self.size] = v
            self.data[k] = full
        self.keys = obs_keys(self.data)
