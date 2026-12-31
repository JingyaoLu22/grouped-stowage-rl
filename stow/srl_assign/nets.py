"""Actors theta = phi_w(s) in R^{N x K} and joint critics Q(s, whole group action).

Actors (objective coefficients of the CO-layer, real-valued, not probabilities)
    mlp   theta[c, i] = MLP(container features, slot features, global features); no interaction
          between containers except through the existing hand-made stack features
    rel   the relation-aware encoder of the existing group DQN followed by the same scorer,
          evaluated for all slots at once: theta[c, i] = head([h_c; h_glob; h_slot_i]).
          Same modules and parameter count as `GroupNet(stage_conditioning="shared")`.

Critics (one scalar for the whole group; no sum over container-slot pairs is assumed)
    mlp   concatenation of the selected container and slot features of all K slots, the global
          features and the mean features of the yard -> MLP
    rel   the same encoder (own weights) plus an attention block over the K selected pairs whose
          bias depends on the physical relation and on the retrieval order ("key is above me in
          my stack and is taken later", ...), so blocking inside the group is representable
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from group_assign.group_env import feature_dims
from group_assign.nets import NEG, GroupNet, RelBlock

Obs = Dict[str, torch.Tensor]
N_ACT_REL = 8


def deep_mlp(i: int, h: int, o: int, layers: int = 2) -> nn.Sequential:
    mods: List[nn.Module] = []
    for _ in range(layers):
        mods += [nn.Linear(i, h), nn.ReLU()]
        i = h
    return nn.Sequential(*mods, nn.Linear(i, o))


class TokenEncoder(GroupNet):
    """`GroupNet` encoder returning all container, slot and global tokens of a group state."""

    def __init__(
        self,
        group_size: int,
        d_model=64,
        n_heads=4,
        n_layers=2,
        ff=128,
        keep_head=False,
        sizes=False,
        cargo=False,
    ):
        super().__init__(
            group_size, d_model, n_heads, n_layers, ff, stage_conditioning="shared", sizes=sizes, cargo=cargo
        )
        self.d = d_model
        if not keep_head:
            self.heads = nn.ModuleList()

    def tokens(self, obs: Obs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cont, slot, glob = obs["cont"], obs["slot"], obs["glob"]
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
        bias_all = self.rel_bias(rel)
        pad = torch.where(key_valid, 0.0, NEG).to(x.dtype)[:, None, None, :]
        for li, blk in enumerate(self.blocks):
            b = bias_all[..., li * self.n_heads : (li + 1) * self.n_heads].permute(0, 3, 1, 2) + pad
            x = blk(x, b)
        x = self.ln_f(x)
        return x[:, 1 + S :], x[:, 1 : 1 + S], x[:, 0]


# ------------------------------------------------------------------------------------- actors
class MLPActor(nn.Module):
    def __init__(
        self, group_size: int, hidden: int = 128, layers: int = 2, sizes: bool = False, cargo: bool = False
    ):
        super().__init__()
        self.K = group_size
        self.net = deep_mlp(sum(feature_dims(sizes, cargo)), hidden, 1, layers)

    def forward(self, obs: Obs) -> torch.Tensor:
        compat = obs["compat"]
        theta = torch.zeros(compat.shape, device=compat.device)
        b, c, i = compat.nonzero(as_tuple=True)
        theta[b, c, i] = self.net(
            torch.cat([obs["cont"][b, c], obs["slot"][b, i], obs["glob"][b]], -1)
        ).squeeze(-1)
        return theta


class RelActor(nn.Module):
    def __init__(self, group_size: int, **enc):
        super().__init__()
        self.K = group_size
        self.enc = TokenEncoder(group_size, keep_head=True, **enc)

    def forward(self, obs: Obs) -> torch.Tensor:
        h_c, h_s, h_g = self.enc.tokens(obs)
        compat = obs["compat"]
        theta = torch.zeros(compat.shape, device=compat.device)
        b, c, i = compat.nonzero(as_tuple=True)
        theta[b, c, i] = self.enc.heads[0](torch.cat([h_c[b, c], h_g[b], h_s[b, i]], -1)).squeeze(-1)
        return theta


# ------------------------------------------------------------------------------------- critics
class MLPCritic(nn.Module):
    def __init__(
        self, group_size: int, hidden: int = 256, layers: int = 2, sizes: bool = False, cargo: bool = False
    ):
        super().__init__()
        self.K = group_size
        n_cont, n_slot, n_glob = feature_dims(sizes, cargo)
        self.net = deep_mlp(group_size * (n_cont + n_slot) + n_glob + n_cont, hidden, 1, layers)

    def encode(self, obs: Obs):
        present = (obs["cont_meta"][..., 1] >= 0).float()
        mean = (obs["cont"] * present[..., None]).sum(1) / present.sum(1, keepdim=True).clamp(min=1)
        return torch.cat([obs["glob"], mean], -1)

    def q(self, ctx, obs: Obs, sel: torch.Tensor) -> torch.Tensor:
        B, M, K = sel.shape
        valid = (sel >= 0).float()[..., None]
        b = torch.arange(B, device=sel.device)[:, None, None]
        cont = obs["cont"][b, sel.clamp(min=0)] * valid
        slot = obs["slot"][:, None, :K].expand(B, M, K, -1) * valid
        x = torch.cat([torch.cat([cont, slot], -1).flatten(2), ctx[:, None].expand(B, M, ctx.shape[-1])], -1)
        return self.net(x).squeeze(-1)


def action_relations(cont_meta: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """Relation of key pair j to query pair i of the same action, [B, M, K, K].

    0 self | different stack: 1 earlier, 2 later | same stack: key above 3 earlier (already gone),
    4 later (blocks me) | key below 5 earlier, 6 later | 7 padded slot
    """
    B, M, K = sel.shape
    b = torch.arange(B, device=sel.device)[:, None, None]
    s = sel.clamp(min=0)
    stack, level = cont_meta[b, s, 0].long(), cont_meta[b, s, 1].long()
    same = stack[..., :, None] == stack[..., None, :]
    above = level[..., None, :] > level[..., :, None]
    order = torch.arange(K, device=sel.device)
    later = (order[None, :] > order[:, None]).long().expand(B, M, K, K)
    rel = torch.where(same, torch.where(above, 3 + later, 5 + later), 1 + later)
    rel = torch.where(torch.eye(K, dtype=torch.bool, device=sel.device), torch.zeros_like(rel), rel)
    invalid = sel < 0
    return torch.where(invalid[..., :, None] | invalid[..., None, :], torch.full_like(rel, 7), rel)


class RelCritic(nn.Module):
    def __init__(self, group_size: int, action_layers: int = 1, out_init: float = 1.0, **enc):
        """out_init < 1 shrinks the output layers so that Q starts near 0 instead of at +-10 relocations."""
        super().__init__()
        self.K = group_size
        self.enc = TokenEncoder(group_size, **enc)
        d, h = self.enc.d, self.enc.n_heads
        self.h, self.n_act = h, action_layers
        self.pair_in = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, d))
        self.act_bias = nn.Embedding(N_ACT_REL, h * action_layers)
        nn.init.zeros_(self.act_bias.weight)
        self.act_blocks = nn.ModuleList(RelBlock(d, h, 2 * d) for _ in range(action_layers))
        self.ln = nn.LayerNorm(d)
        self.token_out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.joint_out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        with torch.no_grad():
            for lin in (self.token_out[-1], self.joint_out[-1]):
                lin.weight.mul_(out_init)
                lin.bias.mul_(out_init)

    def encode(self, obs: Obs):
        return self.enc.tokens(obs)

    def q(self, ctx, obs: Obs, sel: torch.Tensor) -> torch.Tensor:
        h_c, h_s, h_g = ctx
        B, M, K = sel.shape
        d = h_c.shape[-1]
        valid = (sel >= 0).float()[..., None]
        b = torch.arange(B, device=sel.device)[:, None, None]
        z = torch.cat([h_c[b, sel.clamp(min=0)], h_s[:, None, :K].expand(B, M, K, d)], -1)
        x = (self.pair_in(z) * valid).view(B * M, K, d)
        bias = self.act_bias(action_relations(obs["cont_meta"], sel)).view(B * M, K, K, -1)
        pad = torch.where(sel >= 0, 0.0, NEG).to(x.dtype).view(B * M, 1, 1, K)
        for li, blk in enumerate(self.act_blocks):
            x = blk(x, bias[..., li * self.h : (li + 1) * self.h].permute(0, 3, 1, 2) + pad)
        x = self.ln(x).view(B, M, K, d)
        mean = (x * valid).sum(2) / valid.sum(2).clamp(min=1)
        joint = self.joint_out(torch.cat([mean, h_g[:, None].expand(B, M, d)], -1)).squeeze(-1)
        return joint + (self.token_out(x) * valid).sum(2).squeeze(-1)


class Critics(nn.Module):
    """One or several independent critics; the paper averages two in hard environments."""

    def __init__(self, members: List[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def encode(self, obs: Obs):
        return [m.encode(obs) for m in self.members]

    def q_all(self, ctx, obs: Obs, sel: torch.Tensor) -> torch.Tensor:
        return torch.stack([m.q(c, obs, sel) for m, c in zip(self.members, ctx)])  # [n, B, M]

    def q(self, obs: Obs, sel: torch.Tensor) -> torch.Tensor:
        return self.q_all(self.encode(obs), obs, sel).mean(0)


def make_actor(group_size: int, spec: Dict, sizes: bool = False, cargo: bool = False) -> nn.Module:
    spec = dict(spec)
    return {"mlp": MLPActor, "rel": RelActor}[spec.pop("type")](group_size, sizes=sizes, cargo=cargo, **spec)


def make_critics(group_size: int, spec: Dict, sizes: bool = False, cargo: bool = False) -> Critics:
    spec = dict(spec)
    cls, n = {"mlp": MLPCritic, "rel": RelCritic}[spec.pop("type")], spec.pop("n_critics", 1)
    return Critics([cls(group_size, sizes=sizes, cargo=cargo, **spec) for _ in range(n)])


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
