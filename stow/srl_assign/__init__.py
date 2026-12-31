"""Structured Reinforcement Learning (SRL) for group-based container-slot assignment.

Adaptation of Hoppe, Baty, Bouvier, Parmentier & Schiffer, "Structured Reinforcement
Learning for Combinatorial Decision-Making" (NeurIPS 2025, arXiv 2505.19053) to the
group-assignment problem implemented in `group_assign`. Nothing in `group_assign` or
`envs` is modified; this package only imports from them.

    co_layer.py        maximum-weight bipartite matching f(theta, s)
    fenchel_young.py   Gaussian perturbation, softmax target action, FY loss and gradient
    group_state.py     group-level view of `GroupAssignmentEnv` (one state = one whole group)
    nets.py            actors (theta[c, i]) and joint critics (Q(s, whole group action))
    replay.py          replay buffer of group transitions
    agent.py           training loop (Algorithm 1 of the paper), logging, checkpoints
    evaluation.py      deterministic evaluation on held-out instances
"""
