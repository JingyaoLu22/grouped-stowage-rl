"""Masked discrete diffusion over the feasible actions of one group.

With the linear schedule alpha_n = 1 - n / N, the reverse step n = N..1 reveals each masked slot with
probability 1 / n and draws its box from the denoiser. Step 1 reveals every slot that is still masked.
N = K is the setting of the paper for multi-agent actions, one step per slot on average.

`joint` holds all group actions that leave a complete vessel loading possible (`SRLGroupEnv`). A masked
slot may only take a box that occurs in one of these actions together with the slots revealed so far.
Every sample is therefore feasible and no repair is needed. Slots revealed in the same step are drawn
one after another under this rule, whereas the ELBO treats them as independent given x^n, as in the
paper. The ELBO is then a surrogate for the log-likelihood of the sampler instead of a strict bound.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from group_assign.nets import to_torch
from srl_assign.group_state import stack_group_obs

from .denoiser import MASK, PAD


def alive_plans(plans: np.ndarray, x: np.ndarray) -> np.ndarray:
    """plans [A, K], x [M, K] -> [M, A]: does the plan agree with every revealed slot of x?"""
    return ((x[:, None] == MASK) | (x[:, None] == plans[None])).all(-1)


def allowed_boxes(joint: List[np.ndarray], x: np.ndarray, n_boxes: int) -> np.ndarray:
    """x [B, M, K] -> [B, M, K, N]: boxes of the feasible actions that agree with x."""
    B, M, K = x.shape
    out = np.zeros((B, M, K, n_boxes), dtype=bool)
    for b, plans in enumerate(joint):
        k = int((x[b, 0] != PAD).sum())
        if k == 0:  # unwritten successor of a terminal transition in the replay buffer
            continue
        m, a = np.nonzero(alive_plans(plans, x[b]))
        out[b, m[:, None], np.arange(k), plans[a, :k]] = True
    return out


@torch.no_grad()
def sample(
    actor, ctx: Dict, joint: List[np.ndarray], slot_valid, M: int, steps: int, rng=None
) -> Tuple[np.ndarray, np.ndarray]:
    """M actions per state -> (sel [B, M, K], step [B, M, K]), the box and the reverse step of each slot.

    Without `rng` the decoding is greedy: step n reveals the 1 / n most confident masked slots and
    takes the best feasible box of each.
    """
    (B, K), N = slot_valid.shape, ctx["h_c"].shape[1]
    device = ctx["h_c"].device
    x = np.repeat(np.where(slot_valid, MASK, PAD)[:, None], M, axis=1)
    step = np.zeros_like(x)
    for n in range(steps, 0, -1):
        masked = x == MASK
        if not masked.any():
            break
        allowed = torch.as_tensor(allowed_boxes(joint, x, N), device=device)
        t = torch.full((B, M), n / steps, device=device)
        logits = actor.logits(ctx, torch.as_tensor(x, device=device), t, allowed)
        logp = torch.log_softmax(logits, -1).cpu().numpy()
        order = np.broadcast_to(np.arange(K), x.shape)
        if rng is None:
            order = np.argsort(np.where(masked, -logp.max(-1), np.inf), axis=-1, kind="stable")
            count = np.maximum(np.round(masked.sum(-1, keepdims=True) / n), 1)
            reveal = masked & (np.argsort(order, axis=-1) < count)
        else:
            reveal = masked & (rng.random(x.shape) < 1 / n)
            logp = logp + rng.gumbel(size=logp.shape)
        step[reveal] = n
        for b, plans in enumerate(joint):
            if reveal[b].any():
                _fill(x[b], logp[b], reveal[b], order[b], plans)
    return x, step


def _fill(x, score, reveal, order, plans) -> None:
    """One state: fill the slots in `reveal` in the given order, each with its best feasible box."""
    alive = alive_plans(plans, x)
    for r in range(x.shape[1]):
        m = np.flatnonzero(reveal[np.arange(len(x)), order[:, r]])
        if len(m) == 0:
            continue
        j = order[m, r]
        # best plan row by the score of its box in slot j, among the rows still alive
        value = np.where(alive[m], score[m[:, None], j[:, None], plans[:, j].T], -np.inf)
        x[m, j] = plans[value.argmax(1), j]
        alive[m] &= plans[:, j].T == x[m, j][:, None]


def elbo(actor, ctx: Dict, joint, sel: np.ndarray, step: Optional[np.ndarray], steps: int, rng):
    """One-sample estimate of the ELBO of the actions sel [B, M, K] -> [B, M].

    With `step` (from `sample`) x^n is the state that the reverse process itself went through
    (on-policy diffusion training, Sec. 4.2 of the paper). Without it x^n comes from the forward process.
    """
    B, M, K = sel.shape
    device = ctx["h_c"].device
    n = rng.integers(1, steps + 1, size=(B, M))
    if step is None:
        hidden = rng.random(sel.shape) < (n / steps)[..., None]
    else:
        hidden = step <= n[..., None]
    hidden &= sel != PAD
    x = np.where(hidden, MASK, sel)
    allowed = torch.as_tensor(allowed_boxes(joint, x, ctx["h_c"].shape[1]), device=device)
    t = torch.as_tensor(n / steps, dtype=torch.float32, device=device)
    logp = torch.log_softmax(actor.logits(ctx, torch.as_tensor(x, device=device), t, allowed), -1)
    logp = logp.gather(-1, torch.as_tensor(sel, device=device).clamp(min=0)[..., None]).squeeze(-1)
    weight = torch.as_tensor(steps / n, dtype=torch.float32, device=device)  # N * abar_n, abar_n = 1 / n
    return weight * (logp * torch.as_tensor(hidden, device=device)).sum(-1)


def _greedy_chain(actor, ctx, slot_valid, state, start) -> np.ndarray:
    """Decode one action with a completion mask instead of materialising all feasible tuples."""
    device = ctx["h_c"].device
    x = np.where(slot_valid, MASK, PAD)
    # With K reverse steps and at most K real slots, sample's greedy schedule reveals
    # exactly one slot per step. A short last group still starts at noise level 1.
    for n in range(actor.K, 0, -1):
        masked = np.flatnonzero(x == MASK)
        if not len(masked):
            break
        allowed = np.zeros((actor.K, ctx["h_c"].shape[1]), dtype=bool)
        revealed = np.flatnonzero(x >= 0)
        allowed[revealed, x[revealed]] = True
        for i in masked:
            choices = state.allowed(start + int(i))
            if not len(choices):
                raise RuntimeError(f"No feasible continuation at slot {start + i}")
            allowed[i, choices] = True
        t = torch.full((1, 1), n / actor.K, device=device)
        logits = actor.logits(
            ctx,
            torch.as_tensor(x[None, None], device=device),
            t,
            torch.as_tensor(allowed[None, None], device=device),
        )
        logp = torch.log_softmax(logits[0, 0], -1).cpu().numpy()
        scores = np.where(allowed, logp, -np.inf)
        i = int(masked[scores[masked].max(-1).argmax()])
        x[i] = scores[i].argmax()
        # A later slot can be more confident than the first. Condition every
        # remaining slot on this choice without mutating the simulator's mask.
        state = state.branch(start + i, int(x[i]))
    return x


def greedy_action(actor, obs: Dict[str, np.ndarray], device, stats=None) -> np.ndarray:
    """Deterministic action for one state, same signature as `srl_assign.evaluation.greedy_action`."""
    batch = stack_group_obs([obs])
    with torch.no_grad():
        ctx = actor.context(to_torch(batch, device))
        if "chain" in obs:
            return _greedy_chain(actor, ctx, obs["slot_valid"], *obs["chain"])
    return sample(actor, ctx, batch["joint"], batch["slot_valid"], 1, actor.K)[0][0, 0]
