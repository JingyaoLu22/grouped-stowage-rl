"""Shared algorithms, environments and YAML configuration for SPGE experiments."""

import argparse
from pathlib import Path

import yaml
from algorithms.A2C import MaskableA2C
from algorithms.DQN import MaskableDQN
from algorithms.QRDQN import MaskableQRDQN
from algorithms.TRPO import MaskableTRPO
from envs.stowage_aec import StowageAEC
from envs.stowage_crane_gym import MultiCraneStowageEnv
from envs.stowage_gym import StowageEnv
from sb3_contrib import MaskablePPO

NAME_TO_ALGO = {
    "ppo": MaskablePPO,
    "a2c": MaskableA2C,
    "trpo": MaskableTRPO,
    "dqn": MaskableDQN,
    "qrdqn": MaskableQRDQN,
}
NAME_TO_ENV = {
    "SPGE": StowageEnv,
    "SPAEC": StowageAEC,
    "SPGE-MC": MultiCraneStowageEnv,
}


def load_config(config_name: str) -> dict:
    """Accept an explicit path or a file name under stow/configs."""
    path = Path(config_name)
    if not path.is_file():
        path = Path(__file__).parent / "configs" / path
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    for key in ("vessel_shape", "yard_shape"):
        config["environment"][key] = tuple(config["environment"][key])
    return config


def experiment_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=default_config, help="YAML path or file name under stow/configs")
    parser.add_argument("--env_name", choices=NAME_TO_ENV)
    parser.add_argument("--algo", choices=NAME_TO_ALGO)
    parser.add_argument("--notes", help="Notes for this run")
    return parser
