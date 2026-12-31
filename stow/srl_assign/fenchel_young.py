"""Perturbation, softmax target action and Fenchel-Young loss of SRL (Section 3.1 of the paper).

Three Gaussian perturbations of the score matrix theta, distinguished by their std:

    sigma_f  forward exploration: one perturbed vector, its action is executed in training
    sigma_b  candidate generation: m perturbed vectors -> candidate actions for the target
    eps      smoothing inside the Fenchel-Young loss: an independent second perturbation

Target action (Eq. "target_action" of the paper), with a_0 = f(theta) always included as in
the reference code, and repeated candidates kept with multiplicity:

    a_hat = sum_j w_j a_j,   w = softmax(Q(s, a_j) / tau)

a_hat is a point of the moment polytope conv(A(s)); it is generally fractional and is never
executed. Perturbed Fenchel-Young loss (Berthet et al. 2020; Eq. of Section 3.1):

    L(theta; a_hat) = E_Z[ max_{a in A(s)} <theta + eps Z, a> ] - <theta, a_hat>   (+ const)
    grad_theta L    = E_Z[ f(theta + eps Z) ] - a_hat

`size` is passed through to the CO-layer (container sizes, see `co_layer.py`).

The argmax is never differentiated. The gradient above is computed outside autograd and fed
into the network through the surrogate <theta, stop_grad(grad)>, whose derivative with
respect to theta equals it exactly. This is NOT a mean-squared error between scores and
assignment matrices.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .co_layer import SolverStats, sel_to_matrix, solve_batch


def perturb(theta: np.ndarray, sigma: float, m: int, rng: np.random.Generator) -> np.ndarray:
    """theta [B, N, K] -> [B, m, N, K] with i.i.d. N(theta, sigma^2) entries (std, as in the paper)."""
    noise = rng.standard_normal((theta.shape[0], m) + theta.shape[1:], dtype=np.float32)
    return theta[:, None] + sigma * noise


def sample_candidates(
    theta: np.ndarray,
    compat: np.ndarray,
    slot_valid: np.ndarray,
    sigma_b: float,
    m: int,
    rng: np.random.Generator,
    include_unperturbed: bool = True,
    stats: Optional[SolverStats] = None,
    size=None,
) -> np.ndarray:
    """Candidate actions [B, m, K]; index 0 is f(theta) when `include_unperturbed`."""
    if include_unperturbed:
        eta = np.concatenate([theta[:, None], perturb(theta, sigma_b, m - 1, rng)], axis=1)
    else:
        eta = perturb(theta, sigma_b, m, rng)
    return solve_batch(eta, compat, slot_valid, stats, size)


def softmax_weights(q: np.ndarray, tau: float) -> np.ndarray:
    z = (q - q.max(axis=1, keepdims=True)) / tau
    w = np.exp(z)
    return w / w.sum(axis=1, keepdims=True)


def target_action(candidates: np.ndarray, q: np.ndarray, tau: float, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """candidates [B, m, K], q [B, m] -> (a_hat [B, N, K], weights [B, m])."""
    w = softmax_weights(q, tau)
    x = sel_to_matrix(candidates, n)
    return np.einsum("bm,bmnk->bnk", w.astype(np.float32), x), w


def expected_prediction(
    theta: np.ndarray,
    compat: np.ndarray,
    slot_valid: np.ndarray,
    eps: float,
    n_samples: int,
    rng: np.random.Generator,
    stats: Optional[SolverStats] = None,
    size=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Monte-Carlo E_Z[f(theta + eps Z)] [B, N, K] and E_Z[max <theta + eps Z, a>] [B]."""
    eta = perturb(theta, eps, n_samples, rng)
    sel = solve_batch(eta, compat, slot_valid, stats, size)
    x = sel_to_matrix(sel, theta.shape[1])
    value = np.einsum("bmnk,bmnk->bm", eta, x).mean(axis=1)
    return x.mean(axis=1), value


def fenchel_young(
    theta: np.ndarray,
    a_hat: np.ndarray,
    compat: np.ndarray,
    slot_valid: np.ndarray,
    eps: float,
    n_samples: int,
    rng: np.random.Generator,
    stats: Optional[SolverStats] = None,
    size=None,
) -> Dict[str, np.ndarray]:
    """Per-state FY loss value (without the constant Omega(a_hat)) and its gradient w.r.t. theta."""
    pred, value = expected_prediction(theta, compat, slot_valid, eps, n_samples, rng, stats, size)
    return {"loss": value - np.einsum("bnk,bnk->b", theta, a_hat), "grad": pred - a_hat, "prediction": pred}


def candidate_diversity(candidates: np.ndarray) -> np.ndarray:
    """Number of distinct candidate actions per state [B]."""
    return np.array([len(np.unique(c, axis=0)) for c in candidates])


def effective_sample_size(w: np.ndarray) -> np.ndarray:
    return 1.0 / np.square(w).sum(axis=1)
