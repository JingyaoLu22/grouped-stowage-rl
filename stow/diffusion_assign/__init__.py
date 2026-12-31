"""RL-D2 for group assignment: a masked discrete diffusion policy trained by policy mirror descent.

Ma et al., "Reinforcement Learning with Discrete Diffusion Policies for Combinatorial Action Spaces",
ICML 2026. This package implements the forward-KL variant (RL-D2 FKL).

    denoiser.py    network f(s, x^n, n), logits over the boxes for every slot of the group
    diffusion.py   reverse process restricted to the feasible group actions, and the ELBO
    agent.py       policy mirror descent target, temperature dual and weighted ELBO loss

Simulator, reward, replay, critic and training loop are those of `srl_assign`.
"""
