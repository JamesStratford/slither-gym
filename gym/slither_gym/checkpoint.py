"""Saving and loading policies with the config they were trained with."""

from dataclasses import asdict, replace
from pathlib import Path

import torch

from slither_gym.config import (
    ArenaConfig, ExploiterConfig, GameConstants, NetworkConfig, ObservationConfig, PPOConfig, RewardConfig,
    TrainConfig,
)
from slither_gym.env import scalar_count, scalar_layout
from slither_gym import prediction
from slither_gym.network import ActorCritic
from slither_gym.observation import channel_names, num_views, observation_channels

# Layers that were replaced: saved weights for them are dropped on loading, and the layers
# replacing them start fresh. Only auxiliary outputs, which play never uses, are listed here.
OBSOLETE_LAYERS = ("prediction_head.",)
AUXILIARY_LAYERS = ("prediction_decoder.",)  # trained alongside the policy, never used to act


def without_obsolete_layers(state: dict) -> dict:
    return {key: value for key, value in state.items() if not key.startswith(OBSOLETE_LAYERS)}


# The weights whose input width depends on the observation.
INPUT_WEIGHT = "cnn.0.conv.weight"
SCALAR_WEIGHT = "scalar_encoder.0.weight"

# Fields added after checkpoints already existed, with the value that reproduces what those
# checkpoints were trained with (new runs get the dataclass default instead).
_LEGACY_DEFAULTS = {
    "observation": {"fine_view_radius": 0.0, "motion_channels": False, "previous_action": False,
                    "enclosure": False, "teammates": False,
                    "teammate_bodies": False},
    "arena": {"action_delay_max": 0},
    "network": {"memory_size": 0, "blocks_per_stage": 2, "opponent_prediction": False},
    "exploiter": {"worlds": 0},
    "reward": {"growth_per_log_score": 0.0, "kill_bonus_per_log_victim_score": 0.0, "corpse_food_per_score": 0.0,
               "entrapped_penalty": 0.0, "entrapping_reward": 0.0},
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
        exploiter=ExploiterConfig(**section("exploiter")),
    )


def config_to_dict(config: TrainConfig) -> dict:
    return asdict(config)


def build_policy(config: TrainConfig) -> ActorCritic:
    return ActorCritic(config.observation.grid_size, observation_channels(config.observation),
                       memory_size=config.network.memory_size, scalar_size=scalar_count(config.observation),
                       blocks_per_stage=config.network.blocks_per_stage,
                       prediction_grid=prediction.GRID if config.network.opponent_prediction else 0)


def input_widenings(saved: ObservationConfig, wanted: ObservationConfig) -> dict[str, tuple[list[int], int]]:
    """For each input weight a resumed checkpoint must widen: where its old inputs go, and the new width.

    Only inputs can be added (motion channels, the previous action, enclosure): any other
    observation change alters what the existing inputs mean, and the trained weights would no
    longer fit.
    """
    added = ("motion_channels", "previous_action", "enclosure", "teammates", "teammate_bodies")
    if replace(saved, **{name: getattr(wanted, name) for name in added}) != wanted:
        raise ValueError("a resumed checkpoint can gain inputs, but its other observation settings must stay as trained")
    if any(getattr(saved, name) and not getattr(wanted, name) for name in added):
        raise ValueError("a resumed checkpoint can't drop inputs it was trained with")
    widenings = {}
    for name, saved_layout, wanted_layout in (
        (INPUT_WEIGHT, _channel_layout(saved), _channel_layout(wanted)),
        (SCALAR_WEIGHT, scalar_layout(saved), scalar_layout(wanted)),
    ):
        if saved_layout != wanted_layout:
            widenings[name] = ([wanted_layout.index(entry) for entry in saved_layout], len(wanted_layout))
    return widenings


def expand_input_channels(tensor: torch.Tensor, channel_map: list[int], channels: int,
                          fill: float = 0.0) -> torch.Tensor:
    """Widen an (out, in, ...) tensor to `channels` inputs, placing the old ones by `channel_map`."""
    widened = tensor.new_full((tensor.shape[0], channels, *tensor.shape[2:]), fill)
    widened[:, channel_map] = tensor
    return widened


def adapt_policy_state(state: dict, saved: ObservationConfig, wanted: ObservationConfig) -> dict:
    """Carry trained weights into a policy with more inputs.

    The new inputs get zero weights, so the adapted policy acts exactly like the checkpoint
    until training teaches it to use them.
    """
    adapted = dict(state)
    for name, (input_map, width) in input_widenings(saved, wanted).items():
        adapted[name] = expand_input_channels(state[name], input_map, width)
    return adapted


def _channel_layout(config: ObservationConfig) -> list[tuple[int, int]]:
    """(view, channel kind) for each input channel, in order."""
    return [(view, name) for view in range(num_views(config)) for name in channel_names(config)]


def load_policy(path: str | Path, device: torch.device | str) -> tuple[ActorCritic, TrainConfig]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = config_from_dict(checkpoint["config"])
    policy = build_policy(config).to(device)
    # Replaced auxiliary layers are skipped, and their replacements left fresh: play never uses them.
    missing, unexpected = policy.load_state_dict(without_obsolete_layers(checkpoint["model"]), strict=False)
    if unexpected or any(not key.startswith(AUXILIARY_LAYERS) for key in missing):
        raise RuntimeError(f"checkpoint doesn't fit its own config: missing {missing}, unexpected {unexpected}")
    policy.eval()
    return policy, config
