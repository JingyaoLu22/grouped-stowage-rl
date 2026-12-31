"""Single-layer `RelActor` inference for large yards.

Only the global, slot and candidate rows reach the pair scorer, and one attention layer does
not need the other query rows to compute them. Every container remains a key and a value, so
the scores equal the full model's up to floating-point summation order, while the attention
matrix shrinks from N x N to candidates x N.
"""

import torch
from envs.stowage_size import OPEN
from group_assign.nets import NEG
from torch.nn.functional import scaled_dot_product_attention


def _relations(cont, slot, ids, rows):
    """The selected rows of `GroupNet._relations`, with the same relation IDs and key mask."""
    offset = 1 + slot.shape[0]
    stack, level, group, size = cont.unbind(1)
    slot_group, _, slot_size = slot.unbind(1)
    same_stack = stack[ids, None] == stack
    same_kind = (group[ids, None] == group) & (size[ids, None] == size)
    above = same_stack & (level[ids, None] < level)
    below = same_stack & (level[ids, None] > level)
    fits = (slot_group[:, None] == group) & ((slot_size[:, None] == OPEN) | (slot_size[:, None] == size))
    rel = torch.full((len(rows), len(cont) + offset), 10, dtype=torch.long, device=cont.device)
    rel[offset:, offset:] = torch.where(above, 2, torch.where(below, 4, 6)) + same_kind
    rel[1:offset, offset:] = 8 + fits
    rel[offset:, 1:offset] = 8 + fits[:, ids].T
    rel[0, :] = 1
    rel[:, 0] = 1
    rel[torch.arange(len(rows), device=cont.device), rows] = 0
    valid = torch.cat((slot_group.new_ones(1, dtype=torch.bool), slot_group >= 0, level >= 0))
    return rel, valid


def wrap(actor):
    """Return a callable that replaces `actor` in `srl_assign.evaluation.greedy_action` (batch size one)."""
    enc = actor.enc
    if len(enc.blocks) != 1 or actor.training:
        raise ValueError("Expected a frozen single-layer RelActor in eval mode")
    block = enc.blocks[0]

    @torch.no_grad()
    def infer(obs):
        compat = obs["compat"]
        if compat.shape[0] != 1 or obs["cont_meta"].shape[-1] != 4:
            return actor(obs)
        offset = 1 + obs["slot"].shape[1]
        ids = compat[0].any(1).nonzero(as_tuple=True)[0]
        rows = torch.cat((torch.arange(offset, device=ids.device), offset + ids))
        rel, valid = _relations(obs["cont_meta"][0], obs["slot_meta"][0], ids, rows)
        x = torch.cat(
            (
                (enc.glob_in(obs["glob"]) + enc.type_emb.weight[2]).unsqueeze(1),
                enc.slot_in(obs["slot"]) + enc.type_emb.weight[1],
                enc.cont_in(obs["cont"]) + enc.type_emb.weight[0],
            ),
            dim=1,
        )
        bias = enc.rel_bias(rel).permute(2, 0, 1)[None] + torch.where(valid, 0.0, NEG).to(x.dtype)
        _, length, d = x.shape
        q, k, v = block.qkv(block.ln1(x)).view(1, length, 3, block.h, d // block.h).permute(2, 0, 3, 1, 4)
        a = scaled_dot_product_attention(q[:, :, rows, :], k, v, attn_mask=bias)
        x = x[:, rows] + block.out(a.transpose(1, 2).reshape(1, len(rows), d))
        x = enc.ln_f(x + block.ff(block.ln2(x)))
        theta = torch.zeros(compat.shape, device=compat.device)
        b, c, i = compat.nonzero(as_tuple=True)
        cand = x[b, offset + torch.searchsorted(ids, c.contiguous())]
        theta[b, c, i] = enc.heads[0](torch.cat((cand, x[b, 0], x[b, 1 + i]), -1)).squeeze(-1)
        return theta

    return infer
