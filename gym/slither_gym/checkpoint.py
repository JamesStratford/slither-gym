"""Saving and loading policies with the config they were trained with."""

from dataclasses import asdict
from pathlib import Path

import torch

from slither_gym.config import ArenaConfig, GameConstants, ObservationConfig, PPOConfig, RewardConfig, TrainConfig
from slither_gym.network import ActorCritic
from slither_gym.observation import observation_channels

# Fields added after checkpoints already existed, with the value that reproduces what those
# checkpoints were trained with (new runs get the dataclass default instead).
_LEGACY_DEFAULTS = {
    "observation": {"fine_view_radius": 0.0},
    "reward": {"growth_per_log_score": 0.0, "kill_bonus_per_log_victim_score": 0.0, "corpse_food_per_score": 0.0},
}


def config_from_dict(data: dict) -> TrainConfig:
    def section(name: str) -> dict:
        values = {**_LEGACY_DEFAULTS.get(name, {}), **data.get(name, {})}
        return {key: tuple(value) if isinstance(value, list) else value for key, value in values.items()}

    return TrainConfig(
        game=GameConstants(**section("game")),
        arena=ArenaConfig(**section("arena")),
        observation=ObservationConfig(**section("observation")),
        reward=RewardConfig(**section("reward")),
        ppo=PPOConfig(**section("ppo")),
    )


def config_to_dict(config: TrainConfig) -> dict:
    return asdict(config)


def build_policy(config: TrainConfig) -> ActorCritic:
    return ActorCritic(config.observation.grid_size, observation_channels(config.observation))


def load_policy(path: str | Path, device: torch.device | str) -> tuple[ActorCritic, TrainConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = config_from_dict(checkpoint["config"])
    policy = build_policy(config).to(device)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    return policy, config
