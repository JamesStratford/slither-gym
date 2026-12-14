"""Saving and loading policies with the config they were trained with."""

from dataclasses import asdict, replace
from pathlib import Path

import torch

from slither_gym.config import (
    ArenaConfig, GameConstants, NetworkConfig, ObservationConfig, PPOConfig, RewardConfig, TrainConfig,
)
from slither_gym.network import ActorCritic
from slither_gym.observation import channels_per_view, num_views, observation_channels

INPUT_WEIGHT = "cnn.0.conv.weight"  # the only weight whose shape depends on the observation

# Fields added after checkpoints already existed, with the value that reproduces what those
# checkpoints were trained with (new runs get the dataclass default instead).
_LEGACY_DEFAULTS = {
    "observation": {"fine_view_radius": 0.0, "motion_channels": False},
    "network": {"memory_size": 0},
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
        network=NetworkConfig(**section("network")),
        reward=RewardConfig(**section("reward")),
        ppo=PPOConfig(**section("ppo")),
    )


def config_to_dict(config: TrainConfig) -> dict:
    return asdict(config)


def build_policy(config: TrainConfig) -> ActorCritic:
    return ActorCritic(config.observation.grid_size, observation_channels(config.observation),
                       memory_size=config.network.memory_size)


def input_channel_map(saved: ObservationConfig, wanted: ObservationConfig) -> list[int]:
    """Where each of a checkpoint's input channels sits in a policy that also sees motion.

    Only motion channels can be added: any other observation change alters what the existing
    channels mean, and the trained weights would no longer fit them.
    """
    if replace(saved, motion_channels=wanted.motion_channels) != wanted:
        raise ValueError("a resumed checkpoint can gain motion channels, but its other observation "
                         "settings must stay as trained")
    if saved.motion_channels and not wanted.motion_channels:
        raise ValueError("a checkpoint trained with motion channels can't drop them")
    wanted_layout = _channel_layout(wanted)
    return [wanted_layout.index(channel) for channel in _channel_layout(saved)]


def expand_input_channels(tensor: torch.Tensor, channel_map: list[int], channels: int,
                          fill: float = 0.0) -> torch.Tensor:
    """Widen an (out, in, ...) tensor to `channels` inputs, placing the old ones by `channel_map`."""
    widened = tensor.new_full((tensor.shape[0], channels, *tensor.shape[2:]), fill)
    widened[:, channel_map] = tensor
    return widened


def adapt_policy_state(state: dict, saved: ObservationConfig, wanted: ObservationConfig) -> dict:
    """Carry trained weights into a policy that also sees motion channels.

    The new inputs get zero weights, so the adapted policy acts exactly like the checkpoint
    until training teaches it to use them.
    """
    channel_map = input_channel_map(saved, wanted)
    widened = expand_input_channels(state[INPUT_WEIGHT], channel_map, observation_channels(wanted))
    return {**state, INPUT_WEIGHT: widened}


def _channel_layout(config: ObservationConfig) -> list[tuple[int, int]]:
    """(view, channel kind) for each input channel, in order."""
    return [(view, kind) for view in range(num_views(config)) for kind in range(channels_per_view(config))]


def load_policy(path: str | Path, device: torch.device | str) -> tuple[ActorCritic, TrainConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = config_from_dict(checkpoint["config"])
    policy = build_policy(config).to(device)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    return policy, config
