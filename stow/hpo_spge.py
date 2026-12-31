"""Tune an SPGE policy with Optuna."""

from pathlib import Path
from typing import Any, Dict

import gymnasium as gym
import numpy as np
import optuna
import torch
import torch.nn as nn
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from spge import NAME_TO_ALGO, NAME_TO_ENV, experiment_parser, load_config
from stable_baselines3.common.monitor import Monitor

DEFAULT_HYPERPARAMS = {"policy": "MlpPolicy"}


def sample_ac_params(trial: optuna.Trial) -> Dict[str, Any]:
    gae_lambda = trial.suggest_float("gae_lambda", 0.8, 1, log=True)
    n_steps = 2 ** trial.suggest_int("exponent_n_steps", 3, 10)
    net_arch = trial.suggest_categorical("net_arch", ["tiny", "small"])
    net_arch = {"pi": [64], "vf": [64]} if net_arch == "tiny" else {"pi": [64, 64], "vf": [64, 64]}
    trial.set_user_attr("gae_lambda_", gae_lambda)
    trial.set_user_attr("n_steps", n_steps)
    return {
        "gae_lambda": gae_lambda,
        "n_steps": n_steps,
        "policy_kwargs": {
            "net_arch": net_arch,
        },
    }


def sample_a2c_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Sampler for A2C hyperparameters."""
    kwargs = sample_ac_params(trial)
    ortho_init = trial.suggest_categorical("ortho_init", [False, True])
    kwargs["policy_kwargs"].update({"ortho_init": ortho_init})
    kwargs.update(
        {
            "gae_lambda": 1,
            "n_steps": 5,
            "learning_rate": 7e-4,
        }
    )
    trial.set_user_attr("gae_lambda_", 1)  # A2C does not use gae_lambda
    trial.set_user_attr("n_steps", 5)
    trial.set_user_attr("learning_rate", 7e-4)
    return kwargs


def sample_ppo_params(trial: optuna.Trial) -> Dict[str, Any]:
    kwargs = sample_ac_params(trial)
    max_grad_norm = trial.suggest_float("max_grad_norm", 0.3, 5.0, log=True)
    ent_coef = trial.suggest_float("ent_coef", 0.00000001, 0.1, log=True)

    kwargs.update(
        {
            "ent_coef": ent_coef,
            "max_grad_norm": max_grad_norm,
        }
    )
    return kwargs


def sample_trpo_params(trial: optuna.Trial) -> Dict[str, Any]:
    kwargs = sample_ac_params(trial)
    cg_damping = trial.suggest_float("cg_damping", 0.001, 0.1, log=True)
    target_kl = trial.suggest_float("target_kl", 0.005, 0.01, log=True)
    kwargs.update(
        {
            "cg_damping": cg_damping,
            "target_kl": target_kl,
        }
    )
    return kwargs


def sample_dqn_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Sampler for DQN hyperparameters."""
    learning_starts = trial.suggest_int("learning_starts", 20, 200)
    update_type = trial.suggest_categorical("update_type", ["soft", "hard"])
    if update_type == "hard":
        tau = 1.0
        target_update_interval = trial.suggest_int("target_update_interval", 100, 10000, log=True)
    else:
        tau = trial.suggest_float("tau", 0.001, 0.1, log=True)
        target_update_interval = 1
    trial.set_user_attr("tau", tau)
    trial.set_user_attr("target_update_interval", target_update_interval)

    return {
        "tau": tau,
        "learning_starts": learning_starts,
        "target_update_interval": target_update_interval,
    }


def sample_qrdqn_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Sampler for QRDQN hyperparameters."""
    kwargs = sample_dqn_params(trial)
    exploration_fraction = trial.suggest_float("exploration_fraction", 0.0001, 0.1, log=True)
    exploration_final_eps = trial.suggest_float("exploration_final_eps", 0.0001, 0.05, log=True)
    kwargs.update(
        {
            "exploration_fraction": exploration_fraction,
            "exploration_final_eps": exploration_final_eps,
        }
    )
    return kwargs


NAME_TO_HYPERPARAMS = {
    "ppo": sample_ppo_params,
    "a2c": sample_a2c_params,
    "trpo": sample_trpo_params,
    "dqn": sample_dqn_params,
    "qrdqn": sample_qrdqn_params,
}


class TrialEvalCallback(MaskableEvalCallback):
    """Callback used for evaluating and reporting a trial."""

    def __init__(
        self,
        eval_env: gym.Env,
        trial: optuna.Trial,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        deterministic: bool = True,
        verbose: int = 0,
    ):
        super().__init__(
            eval_env=eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=eval_freq,
            deterministic=deterministic,
            verbose=verbose,
        )
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            super()._on_step()
            self.eval_idx += 1
            self.trial.report(self.last_mean_reward, self.eval_idx)
            # Prune trial if need.
            if self.trial.should_prune():
                self.is_pruned = True
                return False
        return True


def objective(trial: optuna.Trial) -> float:
    kwargs = DEFAULT_HYPERPARAMS.copy()
    # Sample global hyperparameters.
    gamma = trial.suggest_float("gamma", 0.2, 0.9999, log=True)
    learning_rate = trial.suggest_float("lr", 1e-5, 1, log=True)
    activation_fn = trial.suggest_categorical("activation_fn", ["tanh", "relu"])
    activation_fn = {"tanh": nn.Tanh, "relu": nn.ReLU}[activation_fn]
    policy_kwargs = {"activation_fn": activation_fn}
    kwargs.update(
        {
            "gamma": gamma,
            "learning_rate": learning_rate,
            "policy_kwargs": policy_kwargs,
        }
    )

    # Sample algorithm specific hyperparameters.
    algo_params = algo_hyperparams(trial)
    if "policy_kwargs" in algo_params:
        kwargs["policy_kwargs"].update(algo_params["policy_kwargs"])
        del algo_params["policy_kwargs"]
    kwargs.update(algo_params)

    # Create the RL model.
    train_env = NAME_TO_ENV[env_name](config=config["environment"])
    model = algorithm(env=train_env, **kwargs)
    # Create env used for evaluation.
    eval_env = Monitor(NAME_TO_ENV[env_name](config["environment"]))
    # Create the callback that will periodically evaluate and report the performance.
    eval_callback = TrialEvalCallback(
        eval_env, trial, n_eval_episodes=N_EVAL_EPISODES, eval_freq=EVAL_FREQ, deterministic=True
    )

    nan_encountered = False
    try:
        model.learn(N_TIMESTEPS, callback=eval_callback)
    except AssertionError as e:
        # Sometimes, random hyperparams can generate NaN.
        print(e)
        nan_encountered = True
    finally:
        # Free memory.
        model.env.close()
        eval_env.close()

    # Tell the optimizer that the trial failed.
    if nan_encountered:
        return float("nan")

    if eval_callback.is_pruned:
        raise optuna.exceptions.TrialPruned()

    return eval_callback.last_mean_reward


def get_argparser():
    parser = experiment_parser(__doc__, "spge.sb3hpo.yaml")
    parser.add_argument("--storage_file", help="Path to the Optuna journal")
    return parser


if __name__ == "__main__":
    np.seterr(all="raise")
    args = get_argparser().parse_args()
    config = load_config(args.config)
    env_name = args.env_name or config["general"]["env_name"]
    config["general"]["algorithm"] = args.algo or config["general"]["algorithm"]
    notes = args.notes or config["general"]["notes"]

    # Load HPO related parameters
    N_EVAL_EPISODES = config["general"]["n_eval_episodes"]
    N_TIMESTEPS = config["general"]["n_timesteps"]
    N_STARTUP_TRIALS = config["general"]["n_startup_trials"]
    N_EVALUATIONS = config["general"]["n_evaluations"]
    N_TRIALS = config["general"]["n_trials"]
    EVAL_FREQ = int(N_TIMESTEPS / N_EVALUATIONS)
    TIMEOUT = config["general"]["timeout"]
    storage_file = args.storage_file or config["general"]["storage_file"]
    Path(storage_file).parent.mkdir(parents=True, exist_ok=True)

    # Load the algorithm
    algorithm = NAME_TO_ALGO[config["general"]["algorithm"]]
    algo_hyperparams = NAME_TO_HYPERPARAMS[config["general"]["algorithm"]]
    print("Algorithm: ", config["general"]["algorithm"], "Scenario: ", env_name)

    torch.set_num_threads(1)

    sampler = TPESampler(n_startup_trials=N_STARTUP_TRIALS)
    # Do not prune before 1/3 of the max budget is used.
    pruner = MedianPruner(n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=N_EVALUATIONS // 3)
    study_name = "{}-{}-{}".format(config["general"]["algorithm"], env_name, notes)

    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(storage_file),
    )
    study = optuna.create_study(
        sampler=sampler,
        pruner=pruner,
        direction="maximize",
        storage=storage,
        study_name=study_name,
        load_if_exists=True,
    )

    try:
        with np.errstate(under="ignore"):  # Ignore underflow warnings
            study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT)
    except KeyboardInterrupt:
        pass

    print("Number of finished trials: ", len(study.trials))

    print("Best trial for {}:".format(config["general"]["algorithm"]))
    trial = study.best_trial

    print("  Value: ", trial.value)

    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))

    print("  User attrs:")
    for key, value in trial.user_attrs.items():
        print("    {}: {}".format(key, value))
