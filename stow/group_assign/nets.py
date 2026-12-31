"""Shared relation-aware encoder with candidate-level, stage-conditioned heads.

Tokens: one global token, S context-slot tokens (the K group slots, filled or
pending, plus optional look-ahead slots) and N container tokens (one per
container id, padded out once loaded).

Permutation structure vs. physical structure: self-attention is equivariant to
reordering container tokens, but no spatial information is discarded. Every
token carries its bay/row/tier coordinates as input features, and each
attention head gets a learned additive bias per *relation* between two tokens:

    0 self                 1 global <-> any
    2/3 same stack, key above query   (different/same group)
    4/5 same stack, key below query   (different/same group)
    6/7 different stack                (different/same group)
    8/9 slot <-> container             (different/same group)
    10 slot <-> slot

so "who blocks whom" (the only interaction that creates shifters) is explicit.

Stage conditioning (how stage j of the group is distinguished):
    shared     one head for all stages, stage visible only through features
               (closest to the paper's U-sharing, applied to the head only)
    embedding  one head + learned stage embedding
    heads      one small head per stage, no cross-stage sharing (the paper's K separate
               phase networks, heads only; NOT I-sharing -- I-sharing corresponds to the
               container-equivariant encoder, i.e. weights shared across containers)
    psharing   per-stage heads with the paper's progressive sharing schedule
The encoder itself is always shared across stages; we never allocate K global
encoders.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from envs.stowage_size import OPEN

from .group_env import feature_dims

N_REL = 11
NEG = -1e9


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class RelBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff: int):
        super().__init__()
        self.h = n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = mlp(d, ff, d)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(a.transpose(1, 2).reshape(B, L, D))
        return x + self.ff(self.ln2(x))


def progressive_boundaries(K: int, level: int) -> List[int]:
    """Block starts of the authors' P-sharing schedule (selectmdp/train.py, NETWORK=PROGRESSIVE)."""
    bounds = [0, K]
    for _ in range(level):
        new = set(bounds)
        for a, b in zip(bounds[:-1], bounds[1:]):
            new.add(int(math.floor((a + b + 1) / 2)))
        bounds = sorted(new)
    return bounds[:-1]


def psharing_levels(K: int) -> int:
    return int(math.ceil(math.log2(K))) if K > 1 else 0


class GroupNet(nn.Module):
    def __init__(
        self,
        group_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff: int = 128,
        stage_conditioning: str = "heads",
        value_head: bool = False,
        sizes: bool = False,
        cargo: bool = False,
    ):
        super().__init__()
        assert stage_conditioning in ("shared", "embedding", "heads", "psharing")
        assert d_model % n_heads == 0
        self.K = group_size
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.stage_conditioning = stage_conditioning
        d = d_model
        n_cont, n_slot, n_glob = feature_dims(sizes, cargo)
        self.cont_in = mlp(n_cont, d, d)
        self.slot_in = mlp(n_slot, d, d)
        self.glob_in = mlp(n_glob, d, d)
        self.type_emb = nn.Embedding(3, d)
        self.rel_bias = nn.Embedding(N_REL, n_heads * n_layers)
        nn.init.zeros_(self.rel_bias.weight)
        self.blocks = nn.ModuleList(RelBlock(d, n_heads, ff) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.stage_emb = nn.Embedding(group_size, d) if stage_conditioning == "embedding" else None
        n_out_heads = group_size if stage_conditioning in ("heads", "psharing") else 1
        self.heads = nn.ModuleList(mlp(3 * d, d, 1) for _ in range(n_out_heads))
        self.value = mlp(2 * d, d, 1) if value_head else None
        stage_to_head = torch.zeros(group_size, dtype=torch.long)
        if stage_conditioning == "heads":
            stage_to_head = torch.arange(group_size)
        self.register_buffer("stage_to_head", stage_to_head)
        self.psharing_level = 0

    # ------------------------------------------------------------------ progressive sharing
    def set_psharing_level(self, level: int) -> List[Tuple[int, int]]:
        """Activate more per-stage parameter sets. Returns (new_head, parent_head) pairs (params copied)."""
        assert self.stage_conditioning == "psharing"
        level = min(level, psharing_levels(self.K))
        if level <= self.psharing_level:
            return []
        old_map = self.stage_to_head.clone()
        starts = progressive_boundaries(self.K, level)
        new_map = torch.zeros_like(old_map)
        for j in range(self.K):
            new_map[j] = max(s for s in starts if s <= j)
        copies = []
        for s in sorted(set(new_map.tolist()) - set(old_map.tolist())):
            parent = int(old_map[s])
            self.heads[s].load_state_dict(self.heads[parent].state_dict())
            copies.append((s, parent))
        self.stage_to_head.copy_(new_map)
        self.psharing_level = level
        return copies

    def n_parameter_sets(self) -> int:
        return len(set(self.stage_to_head.tolist()))

    def parameter_counts(self) -> Dict[str, int]:
        enc = sum(p.numel() for n, p in self.named_parameters() if not n.startswith(("heads.", "value.")))
        head = sum(p.numel() for p in self.heads[0].parameters())
        active = (
            enc
            + head * self.n_parameter_sets()
            + (sum(p.numel() for p in self.value.parameters()) if self.value else 0)
        )
        return {
            "encoder": enc,
            "per_head": head,
            "heads_allocated": head * len(self.heads),
            "active_parameter_sets": self.n_parameter_sets(),
            "total_allocated": sum(p.numel() for p in self.parameters()),
            "total_active": active,
        }

    # ------------------------------------------------------------------ forward
    def _relations(self, cmeta: torch.Tensor, smeta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = cmeta.shape
        S = smeta.shape[1]
        L = 1 + S + N
        dev = cmeta.device
        stack = cmeta[..., 0].long()
        level = cmeta[..., 1].long()
        cgroup = cmeta[..., 2].long()
        sgroup = smeta[..., 0].long()
        rel = torch.full((B, L, L), 10, dtype=torch.long, device=dev)
        # container-container
        same_stack = stack[:, :, None] == stack[:, None, :]
        same_group_cc = cgroup[:, :, None] == cgroup[:, None, :]
        same_group_sc = sgroup[:, :, None] == cgroup[:, None, :]
        if cmeta.shape[-1] > 3:  # with container sizes "same group" also means a fitting size
            csize, ssize = cmeta[..., 3].long(), smeta[..., 2].long()
            same_group_cc = same_group_cc & (csize[:, :, None] == csize[:, None, :])
            same_group_sc = same_group_sc & (
                (ssize[:, :, None] == OPEN) | (ssize[:, :, None] == csize[:, None, :])
            )
        same_group_cc = same_group_cc.long()
        above = same_stack & (level[:, None, :] > level[:, :, None])
        below = same_stack & (level[:, None, :] < level[:, :, None])
        cc = torch.where(above, 2 + same_group_cc, torch.where(below, 4 + same_group_cc, 6 + same_group_cc))
        rel[:, 1 + S :, 1 + S :] = cc
        # slot-container (both directions)
        sc = 8 + same_group_sc.long()
        rel[:, 1 : 1 + S, 1 + S :] = sc
        rel[:, 1 + S :, 1 : 1 + S] = sc.transpose(1, 2)
        rel[:, 0, :] = 1
        rel[:, :, 0] = 1
        idx = torch.arange(L, device=dev)
        rel[:, idx, idx] = 0
        key_valid = torch.cat(
            [torch.ones(B, 1, dtype=torch.bool, device=dev), sgroup >= 0, level >= 0], dim=1
        )
        return rel, key_valid

    def encode(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cont, slot, glob = obs["cont"], obs["slot"], obs["glob"]
        B, N, _ = cont.shape
        S = slot.shape[1]
        rel, key_valid = self._relations(obs["cont_meta"], obs["slot_meta"])
        x = torch.cat(
            [
                (self.glob_in(glob) + self.type_emb.weight[2]).unsqueeze(1),
                self.slot_in(slot) + self.type_emb.weight[1],
                self.cont_in(cont) + self.type_emb.weight[0],
            ],
            dim=1,
        )
        bias_all = self.rel_bias(rel)  # [B, L, L, H*layers]
        pad = torch.where(key_valid, 0.0, NEG).to(x.dtype)[:, None, None, :]
        for li, blk in enumerate(self.blocks):
            b = bias_all[..., li * self.n_heads : (li + 1) * self.n_heads].permute(0, 3, 1, 2) + pad
            x = blk(x, b)
        x = self.ln_f(x)
        stage = obs["stage"].long()
        h_glob = x[:, 0]
        h_cur = x[torch.arange(B, device=x.device), 1 + stage]
        if self.stage_emb is not None:
            h_glob = h_glob + self.stage_emb(stage)
        return x[:, 1 + S :], h_glob, h_cur

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (masked candidate scores [B, N], value [B] or None)."""
        h_c, h_glob, h_cur = self.encode(obs)
        B, N, D = h_c.shape
        z = torch.cat([h_c, h_glob[:, None].expand(B, N, D), h_cur[:, None].expand(B, N, D)], dim=-1)
        head_idx = self.stage_to_head[obs["stage"].long()]
        scores = torch.zeros(B, N, device=h_c.device, dtype=h_c.dtype)
        for h in torch.unique(head_idx).tolist():
            sel = head_idx == h
            scores[sel] = self.heads[h](z[sel]).squeeze(-1)
        scores = scores.masked_fill(~obs["mask"], NEG)
        value = self.value(torch.cat([h_glob, h_cur], dim=-1)).squeeze(-1) if self.value is not None else None
        return scores, value


def to_torch(batch: Dict[str, "np.ndarray"], device: torch.device) -> Dict[str, torch.Tensor]:  # noqa: F821
    out = {}
    for k, v in batch.items():
        if k == "joint":  # Ragged feasible action sets are used only by the CPU solver.
            continue
        t = torch.as_tensor(v, device=device)
        if t.dtype == torch.float16:
            t = t.float()
        out[k] = t
    return out


def stack_obs(obs_list: List[Dict]) -> Dict:
    import numpy as np

    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
