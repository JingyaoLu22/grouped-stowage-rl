"""Combinatorial-optimisation layer f(theta, s): maximum-weight bipartite matching.

    max  sum_{c, i} theta[c, i] x[c, i]
    s.t. sum_c x[c, i] = 1   for every slot i of the current group
         sum_i x[c, i] <= 1  for every container c
         x[c, i] <= compat[c, i],  x binary

For independent slot constraints this is a bipartite assignment problem (totally unimodular),
so `scipy.optimize.linear_sum_assignment` is exact. The layer maximizes learned scores over
the feasible assignments supplied by the environment. It never uses relocation costs.

Why a feasible matching is enough for sequential execution: in `StowageEnv` every container
in the yard can always be retrieved (containers above it cost relocations but never forbid
the move, and they slide down inside the same stack), and the slot sequence does not depend
on the actions. Retrieving container a therefore never makes container b unavailable.

With container sizes a vessel stack holds one size, so the slots of a group cannot choose freely. The
layer then solves one matching per allowed joint size of the slots (`size_ok`, usually 1 or 2) and
keeps the best, which is still the exact maximum over all feasible actions. `size` = (cont_size
[B, N], size_ok [B, 2^K]), see `group_state.py`.

For cargo, individual slot compatibility cannot express all shared resource constraints.
`size=JointActions(plans)` supplies the exact feasible assignments for a small group.
The same list is used for every perturbation of a state's scores.

An action is stored compactly as `sel[K]`: the container (token) index chosen for every slot,
-1 for padded slots of a smaller final group. `sel_to_matrix` gives the binary x[c, i].
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import permutations
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


class InfeasibleGroupError(RuntimeError):
    """No assignment fills every slot of the group with a distinct compatible container."""


@dataclass
class SolverStats:
    calls: int = 0
    seconds: float = 0.0


@dataclass
class JointActions:
    """Feasible [A, K] arrays, one per batch item for solve_batch or a single array for check_action."""

    plans: np.ndarray | list[np.ndarray | None]


AssignmentRule = tuple[np.ndarray, np.ndarray] | JointActions | None


def solve_assignment(theta: np.ndarray, compat: np.ndarray) -> np.ndarray:
    """Exact argmax for one state. theta, compat: [N, K]; columns without any `True` in a
    padded slot must be removed by the caller (see `solve_batch`). Returns sel [K]."""
    n, k = theta.shape
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    if n < k:
        raise InfeasibleGroupError(f"{k} slots but only {n} containers")
    cost = np.where(compat, -theta, np.inf).T  # [K, N], every row (slot) is matched
    try:
        rows, cols = linear_sum_assignment(cost)
    except ValueError as e:
        if "infeasible" in str(e):
            raise InfeasibleGroupError("no feasible matching for the current group") from e
        raise
    sel = np.empty(k, dtype=np.int64)
    sel[rows] = cols
    return sel


def solve_batch(
    theta: np.ndarray,
    compat: np.ndarray,
    slot_valid: np.ndarray,
    stats: Optional[SolverStats] = None,
    size: AssignmentRule = None,
) -> np.ndarray:
    """theta [B, M, N, K] (M scores per state), compat [B, N, K], slot_valid [B, K] -> sel [B, M, K].

    Valid slots must be a prefix (they are: a group is a run of consecutive slots), and only
    containers compatible with at least one slot of the group enter the solver.
    """
    t0 = time.perf_counter()
    B, M, _, K = theta.shape
    out = np.full((B, M, K), -1, dtype=np.int64)
    n_valid = slot_valid.sum(axis=1)
    for b in range(B):
        k = int(n_valid[b])
        if not slot_valid[b, :k].all():
            raise ValueError("padded slots must come last")
        if k == 0:
            continue
        if isinstance(size, JointActions):
            plans = size.plans[b]
            if plans is None or len(plans) == 0:
                raise InfeasibleGroupError("no feasible joint assignment")
            # [M, A, k] -> [M, A]. Ignore the padding so -1 never indexes a container.
            scores = theta[b][:, plans[:, :k], np.arange(k)].sum(axis=-1)
            out[b] = plans[scores.argmax(axis=1)]
            if stats is not None:
                stats.calls += M
            continue
        if size is not None:
            joint = np.flatnonzero(size[1][b])
            if len(joint) == 0:
                raise InfeasibleGroupError("no allowed joint size")
            if len(joint) > 1:  # otherwise `compat` already contains the only allowed sizes
                out[b, :, :k] = _best_over_sizes(theta[b, :, :, :k], compat[b, :, :k], size[0][b], joint)
                if stats is not None:
                    stats.calls += M * len(joint)
                continue
        rows = np.flatnonzero(compat[b, :, :k].any(axis=1))
        comp = compat[b, rows, :k]
        if len(rows) < k:
            raise InfeasibleGroupError(f"{k} slots but only {len(rows)} compatible containers")
        base = np.where(comp.T, 0.0, np.inf)
        if k == 1:  # argmax; identical to the assignment solution
            out[b, :, 0] = rows[np.argmax(theta[b][:, rows, 0], axis=1)]
            if stats is not None:
                stats.calls += M
            continue
        for m in range(M):
            try:
                _, cols = linear_sum_assignment(base - theta[b, m, rows, :k].T)
            except ValueError as e:
                if "infeasible" in str(e):
                    raise InfeasibleGroupError("no feasible matching for the current group") from e
                raise
            out[b, m, :k] = rows[cols]
        if stats is not None:
            stats.calls += M
    if stats is not None:
        stats.seconds += time.perf_counter() - t0
    return out


def _best_over_sizes(
    theta: np.ndarray, compat: np.ndarray, cont_size: np.ndarray, joint: np.ndarray
) -> np.ndarray:
    """One state: theta [M, N, K], compat [N, K], allowed joint sizes as bit codes -> sel [M, K]."""
    M, _, k = theta.shape
    best, out = np.full(M, -np.inf), np.empty((M, k), dtype=np.int64)
    for code in joint:
        comp = compat & (cont_size[:, None] == (code >> np.arange(k)) & 1)
        rows = np.flatnonzero(comp.any(axis=1))
        base = np.where(comp[rows].T, 0.0, np.inf)
        for m in range(M):
            th = theta[m, rows].T
            r, c = linear_sum_assignment(base - th)
            value = th[r, c].sum()
            if value > best[m]:
                best[m], out[m] = value, rows[c]
    return out


def sel_to_matrix(sel: np.ndarray, n: int) -> np.ndarray:
    """sel [..., K] -> binary x [..., N, K]."""
    K = sel.shape[-1]
    flat = sel.reshape(-1, K)
    x = np.zeros((len(flat), n, K), dtype=np.float32)
    r, k = np.nonzero(flat >= 0)
    x[r, flat[r, k], k] = 1.0
    return x.reshape(*sel.shape[:-1], n, K)


def check_action(
    sel: np.ndarray,
    compat: np.ndarray,
    slot_valid: np.ndarray,
    size: AssignmentRule = None,
) -> bool:
    """Check distinct compatible assignments, padding and any joint feasibility rule."""
    k = int(slot_valid.sum())
    s = sel[:k]
    ok = (
        np.all(sel[k:] == -1)
        and np.all(s >= 0)
        and np.all(s < compat.shape[0])
        and len(set(s.tolist())) == k
        and compat[s, np.arange(k)].all()
    )
    if ok and isinstance(size, JointActions):
        return bool(np.all(size.plans == sel, axis=1).any())
    if ok and size is not None:
        ok = size[1][int((size[0][s].astype(int) << np.arange(k)).sum())]
    return bool(ok)


def brute_force(theta: np.ndarray, compat: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
    """Exhaustive enumeration (tests / tiny instances only)."""
    n, k = theta.shape
    best, best_val = None, -np.inf
    for perm in permutations(range(n), k):
        if all(compat[c, i] for i, c in enumerate(perm)):
            v = float(sum(theta[c, i] for i, c in enumerate(perm)))
            if v > best_val:
                best, best_val = np.array(perm, dtype=np.int64), v
    return best, best_val


def enumerate_actions(compat: np.ndarray, limit: int = 1_000_000) -> np.ndarray:
    """All feasible actions [A, K] of a small state (analysis of the critic / target quality)."""
    n, k = compat.shape
    out = []

    def rec(i, used):
        if len(out) > limit:
            raise RuntimeError("too many feasible actions to enumerate")
        if i == k:
            out.append(list(used))
            return
        for c in np.flatnonzero(compat[:, i]):
            if c not in used:
                rec(i + 1, used + [int(c)])

    rec(0, [])
    return np.array(out, dtype=np.int64).reshape(-1, k)


def solve_chain(theta, compat, mask, start):
    """Exact inference without materializing every feasible tuple.

    A bipartite matching ignoring inter-slot capacity conflicts bounds the score
    of all completions. Branch on its first pick, then exclude that pick and
    repeat until the bound cannot improve the best complete assignment.
    """
    k = theta.shape[1]
    positions = np.arange(k)
    scores = theta.astype(np.float64)
    best, action = -np.inf, None

    def visit(i, state, prefix, value):
        nonlocal best, action
        edges = compat[:, i:].copy()
        if i:
            edges[:, 0] = False
            edges[state.allowed(start + i), 0] = True
            edges[list(prefix), :] = False
        while edges[:, 0].any():
            try:
                proposal = solve_assignment(scores[:, i:], edges)
            except InfeasibleGroupError:
                return
            upper = value + scores[proposal, positions[i:]].sum()
            if upper <= best:
                return
            c = int(proposal[0])
            if i + 1 == k:
                best, action = upper, prefix + (c,)
                return
            visit(i + 1, state.branch(start + i, c), prefix + (c,), value + scores[c, i])
            if best >= upper:
                return
            edges[c, 0] = False

    visit(0, mask, (), 0.0)
    if action is None:
        raise InfeasibleGroupError("No complete cargo assignment")
    return np.asarray(action, dtype=np.int64)
