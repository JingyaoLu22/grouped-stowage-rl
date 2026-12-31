"""One learned score per legal yard action, with weights shared across coordinates."""

from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn


class CandidatePolicy(MaskableActorCriticPolicy):
    """Reuse MaskablePPO's distributions and losses with a permutation-equivariant actor."""

    def _build(self, lr_schedule):
        actions, width = self.observation_space.shape
        if actions != self.action_space.n:
            raise ValueError("CandidatePolicy expects an observation row per action")
        # SB3 flattens observations. Keep the critic global and score each row independently.
        self.mlp_extractor = MlpExtractor(self.features_dim, dict(pi=[], vf=[32]), nn.Tanh)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.action_net = nn.Sequential(
            nn.Unflatten(1, (actions, width)),
            nn.Linear(width, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
            nn.Flatten(1),
        )
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        # Many identical empty rows can push float32 softmax outside Torch's
        # simplex tolerance before SB3 applies the mask. Only promote the logits.
        return self.action_dist.proba_distribution(action_logits=self.action_net(latent_pi).double())
