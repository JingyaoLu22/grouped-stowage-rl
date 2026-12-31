"""YAML experiment configs and instance-seed samplers.

Instances: `StowageEnv` builds the yard layout from `config["seed"]` on every
reset (`np.random.RandomState(self.seed)` in `_initialize_containers`), so the
original pipeline trains and evaluates on a single fixed instance. Here the
instance seed is set per episode via `GroupAssignmentEnv.reset(instance_seed)`
(and `ReseedOnReset` for SB3 baselines), which only assigns `env.seed` before
the unchanged `StowageEnv.reset`.

    instances:
      train: {mode: fixed, seeds: [4307]}            # original single-instance protocol
      train: {mode: range, start: 0, count: 5000}    # uniform over a finite pool
      train: {mode: random, low: 0, high: 1000000}   # fresh instance each episode
      eval:  {mode: range, start: 1000000, count: 50}
"""

from __future__ import annotations

import copy
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "group"


def deep_update(base: Dict, upd: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _normalize_shapes(cfg: Dict) -> Dict:
    env = cfg.get("environment", {})
    for k in ("vessel_shape", "yard_shape"):
        if k in env:
            env[k] = tuple(env[k])
    return cfg


def compose_config(paths: list[str], overrides: list[str]) -> dict:
    """Merge YAML files from left to right, then apply command-line overrides."""
    config = {}
    for path in paths:
        config = deep_update(config, load_config(path))
    return apply_overrides(config, overrides)


def build_config(cls, values: dict):
    """Report unknown settings before constructing a configuration dataclass."""
    unknown = set(values) - {field.name for field in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        path = CONFIG_DIR / path
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base = cfg.pop("base")
        sibling = path.parent / base
        parent = load_config(sibling if sibling.is_file() else base)
        cfg = deep_update(parent, cfg)
    return _normalize_shapes(cfg)


def apply_overrides(cfg: Dict, overrides: List[str]) -> Dict:
    """`a.b.c=value` overrides; value parsed as YAML."""
    for item in overrides or []:
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return _normalize_shapes(cfg)


def seed_list(spec: Dict) -> List[int]:
    mode = spec.get("mode", "fixed")
    if mode == "fixed":
        return [int(s) for s in spec["seeds"]]
    if mode == "range":
        return list(range(int(spec["start"]), int(spec["start"]) + int(spec["count"])))
    raise ValueError(f"seed_list needs mode fixed|range, got {mode}")


def make_seed_sampler(spec: Dict, rng: np.random.Generator) -> Callable[[], int]:
    mode = spec.get("mode", "fixed")
    if mode == "random":
        lo, hi = int(spec.get("low", 0)), int(spec.get("high", 2**31 - 1))
        return lambda: int(rng.integers(lo, hi))
    pool = seed_list(spec)
    if spec.get("cycle", False):
        state = {"i": 0}

        def nxt():
            s = pool[state["i"] % len(pool)]
            state["i"] += 1
            return s

        return nxt
    return lambda: int(pool[rng.integers(0, len(pool))])


def check_disjoint(train_spec: Dict, eval_seeds: List[int]) -> str:
    """Return a warning string when train and eval instances overlap."""
    mode = train_spec.get("mode", "fixed")
    if mode == "random":
        lo, hi = int(train_spec.get("low", 0)), int(train_spec.get("high", 2**31 - 1))
        n = sum(lo <= s < hi for s in eval_seeds)
        return f"{n} eval seeds lie inside the random training range" if n else ""
    overlap = set(seed_list(train_spec)) & set(eval_seeds)
    return f"{len(overlap)} eval instances are also training instances" if overlap else ""
