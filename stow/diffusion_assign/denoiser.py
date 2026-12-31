"""Denoising network of the diffusion policy.

Input: a group state s, a partly masked group action x^n (a box index per revealed slot, MASK for a
masked slot, PAD for a padded slot) and the noise level n / N. Output: logits [K, N] over the boxes.

The state encoder is the one of the SRL actor and of the group DQN. It runs once per state. Each
denoising step then refines one query per slot with self-attention between the slots and
cross-attention to the boxes. The pair features tell slot j how many boxes above box c leave earlier
or later in the same group. The group DQN sees the same information through its virtual yard.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from group_assign.nets import NEG, mlp
from srl_assign.nets import TokenEncoder

MASK, PAD = -2, -1
N_PAIR = 6


class DenoiseBlock(nn.Module):
    def __init__(self, d: int, h: int, ff: int):
        super().__init__()
        self.h = h
        self.ln1, self.qkv, self.out1 = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln2, self.ln_keys = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q2, self.kv2, self.out2 = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ln3, self.ff = nn.LayerNorm(d), mlp(d, ff, d)

    def forward(self, v, keys, slot_bias, box_bias):
        R, K, D = v.shape
        shape = (self.h, D // self.h)
        q, k, w = self.qkv(self.ln1(v)).view(R, K, 3, *shape).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, w, attn_mask=slot_bias)
        v = v + self.out1(a.transpose(1, 2).reshape(R, K, D))
        q = self.q2(self.ln2(v)).view(R, K, *shape).transpose(1, 2)
        k, w = self.kv2(self.ln_keys(keys)).view(R, keys.shape[1], 2, *shape).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, w, attn_mask=box_bias)
        v = v + self.out2(a.transpose(1, 2).reshape(R, K, D))
        return v + self.ff(self.ln3(v))


class DiffusionActor(nn.Module):
    def __init__(
        self,
        group_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff: int = 128,
        den_layers: int = 1,
        sizes: bool = False,
        cargo: int = 0,
    ):
        super().__init__()
        d = d_model
        self.K, self.h, self.L = group_size, n_heads, den_layers
        self.enc = TokenEncoder(group_size, d, n_heads, n_layers, ff, sizes=sizes, cargo=cargo)
        self.mask_emb = nn.Parameter(torch.zeros(d))
        self.rev_proj, self.taken_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.time_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.order_bias = nn.Embedding(3, n_heads * den_layers)  # same, earlier, later slot
        self.pair_bias = nn.Linear(N_PAIR, n_heads * den_layers)
        for p in (self.order_bias.weight, self.pair_bias.weight, self.pair_bias.bias):
            nn.init.zeros_(p)
        self.blocks = nn.ModuleList(DenoiseBlock(d, n_heads, ff) for _ in range(den_layers))
        self.ln_out = nn.LayerNorm(d)
        self.q_out, self.k_out = nn.Linear(d, d), nn.Linear(d, d)
        self.pair_logit = mlp(N_PAIR, 32, 1)

    def context(self, obs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Everything that does not depend on x^n, shared by all samples and denoising steps."""
        h_c, h_s, h_g = self.enc.tokens(obs)
        stack, level = obs["cont_meta"][..., 0].long(), obs["cont_meta"][..., 1].long()
        present = level >= 0
        above = (stack[:, :, None] == stack[:, None, :]) & (level[:, None, :] > level[:, :, None])
        above &= present[:, :, None] & present[:, None, :]  # [b, c, c2]: c2 lies above c
        # h_s also holds look-ahead slots. The encoder has already used them as context.
        return {"h_c": h_c, "h_s": h_s[:, : self.K], "h_g": h_g, "above": above.float(), "present": present}

    @staticmethod
    def _pair_features(above, chosen):
        """above [B, N, N], chosen [B, M, K, N] one-hot of the revealed boxes -> [B, M, K, N, N_PAIR]."""
        B, M, K, N = chosen.shape
        ones = torch.ones(K, K, device=chosen.device)
        earlier = torch.einsum("jk,bmkn->bmjn", ones.tril(-1), chosen).reshape(B, M * K, N)
        later = torch.einsum("jk,bmkn->bmjn", ones.triu(1), chosen).reshape(B, M * K, N)
        total = above.sum(2)[:, None].expand(B, M * K, N)
        above_t = above.transpose(1, 2)
        gone = earlier @ above_t
        features = (total, total - gone, gone, later @ above_t, earlier @ above, later @ above)
        return (torch.stack(features, -1) / 4).view(B, M, K, N, N_PAIR)

    def logits(self, ctx, x: torch.Tensor, t: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        """x [B, M, K], t [B, M], allowed [B, M, K, N] -> logits [B, M, K, N], NEG where not allowed."""
        h_c, h_s, h_g = ctx["h_c"], ctx["h_s"], ctx["h_g"]
        (B, M, K), (_, N, d) = x.shape, h_c.shape
        R = B * M
        revealed = x >= 0
        chosen = F.one_hot(x.clamp(min=0), N).float() * revealed[..., None]  # [B, M, K, N]
        boxes = h_c[:, None] + torch.einsum("bmkn,bkd->bmnd", chosen, self.taken_proj(h_s))
        v = h_s[:, None] + torch.einsum("bmkn,bnd->bmkd", chosen, self.rev_proj(h_c))
        v = v + (x == MASK)[..., None] * self.mask_emb + self.time_mlp(t[..., None])[:, :, None]

        order = torch.arange(K, device=x.device)
        order = (order[None] < order[:, None]) + 2 * (order[None] > order[:, None])
        slot_bias = self.order_bias(order).view(1, K, K, self.L, self.h).permute(3, 0, 4, 1, 2)
        slot_pad = torch.where(x == PAD, NEG, 0.0).view(R, 1, 1, K)
        pair = self._pair_features(ctx["above"], chosen)
        box_bias = self.pair_bias(pair).view(R, K, N, self.L, self.h).permute(3, 0, 4, 1, 2)
        box_pad = torch.where(ctx["present"], 0.0, NEG)[:, None].expand(B, M, N).reshape(R, 1, 1, N)
        keys = torch.cat([h_g[:, None, None].expand(B, M, 1, d), boxes], 2).view(R, N + 1, d)
        v = v.reshape(R, K, d)
        for i, block in enumerate(self.blocks):
            v = block(v, keys, slot_bias[i] + slot_pad, F.pad(box_bias[i] + box_pad, (1, 0)))
        score = self.q_out(self.ln_out(v)) @ self.k_out(boxes.view(R, N, d)).transpose(1, 2)
        out = score.view(B, M, K, N) / math.sqrt(d) + self.pair_logit(pair).squeeze(-1)
        return out.masked_fill(~allowed, NEG)
