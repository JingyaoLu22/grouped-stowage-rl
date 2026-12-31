"""Train a masked reinforcement learning policy on an SPGE environment."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import wandb
from spge import NAME_TO_ALGO, NAME_TO_ENV, experiment_parser, load_config
from torch.nn import ReLU, Tanh
from wandb.integration.sb3 import WandbCallback


class EvaluationCallback(WandbCallback):
    """Report episode averages, including elapsed time for crane environments."""

    def __init__(self, env_class, config):
        super().__init__()
        self.env_class = env_class
        self.env_config = config["environment"]
        self.frequency = config["general"]["n_eval_freq"]
        self.episodes = config["general"]["n_evaluations"]

    def _on_step(self) -> bool:
        if not super()._on_step():
            return False
        if self.num_timesteps != 1 and self.num_timesteps % self.frequency:
            return True

        metrics = defaultdict(list)
        for _ in range(self.episodes):
            env = self.env_class(self.env_config)
            try:
                obs, _ = env.reset()
                reward_sum = 0.0
                steps = 0
                while True:
                    action, _ = self.model.predict(
                        obs, deterministic=True, action_masks=np.expand_dims(env.action_masks(), axis=0)
                    )
                    obs, reward, terminated, truncated, info = env.step(int(np.asarray(action).item()))
                    reward_sum += reward
                    steps += 1
                    if terminated or truncated:
                        break
                metrics["mean_reward"].append(reward_sum)
                metrics["ep_len"].append(steps)
                metrics["mean_shifters"].append(info["total_shifters"])
                if info.get("current_time") is not None:
                    metrics["mean_time"].append(info["current_time"])
            finally:
                env.close()

        for key, values in metrics.items():
            self.logger.record(f"eval/{key}", np.mean(values))
        self.logger.dump(self.num_timesteps)
        return True


def get_argparser():
    return experiment_parser(__doc__, "spge.ppo.yaml")


def main():
    args = get_argparser().parse_args()
    config = load_config(args.config)
    general = config["general"]
    general["env_name"] = args.env_name or general["env_name"]
    general["algorithm"] = args.algo or general["algorithm"]
    env_class = NAME_TO_ENV[general["env_name"]]
    algorithm = NAME_TO_ALGO[general["algorithm"]]
    kwargs = config.get("hyperparameters") or {}
    policy = kwargs.get("policy_kwargs", {})
    if "activation_fn" in policy:
        policy["activation_fn"] = {"tanh": Tanh, "relu": ReLU}[policy["activation_fn"]]

    output = Path("runs/spge")
    output.mkdir(parents=True, exist_ok=True)
    for _ in range(general["n_repetition"]):
        train_env = env_class(config["environment"])
        try:
            train_env.reset()
            with wandb.init(
                project=config["logging"]["wandb_project"],
                config=config,
                notes=args.notes,
                sync_tensorboard=True,
                dir=str(output),
            ) as run:
                model = algorithm(
                    "MlpPolicy", train_env, verbose=1, tensorboard_log=str(output / run.id), **kwargs
                )
                model.learn(
                    total_timesteps=general["n_timesteps"], callback=EvaluationCallback(env_class, config)
                )
        finally:
            train_env.close()


if __name__ == "__main__":
    main()
