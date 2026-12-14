"""Saving and loading policies with the config they were trained with."""

from dataclasses import asdict
from pathlib import Path

import torch

from slither_gym.config import ArenaConfig, GameConstants, ObservationConfig, PPOConfig, RewardConfig, TrainConfig
from slither_gym.network import ActorCritic


def config_from_dict(data: dict) -> TrainConfig:
    def tuples(section: dict) -> dict:
        return {key: tuple(value) if isinstance(value, list) else value for key, value in section.items()}

    return TrainConfig(
        game=GameConstants(**tuples(data.get("game", {}))),
        arena=ArenaConfig(**tuples(data["arena"])),
        observation=ObservationConfig(**tuples(data["observation"])),
        reward=RewardConfig(**tuples(data["reward"])),
        ppo=PPOConfig(**tuples(data["ppo"])),
    )


def config_to_dict(config: TrainConfig) -> dict:
    return asdict(config)


def build_policy(config: TrainConfig) -> ActorCritic:
    return ActorCritic(config.observation.grid_size)


def load_policy(path: str | Path, device: torch.device | str) -> tuple[ActorCritic, TrainConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = config_from_dict(checkpoint["config"])
    policy = build_policy(config).to(device)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    return policy, config
