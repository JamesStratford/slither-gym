import os

import torch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from slither_gym.config import ObservationConfig, TrainConfig  # noqa: E402
from slither_gym.env import SelfPlayArena  # noqa: E402
from slither_gym.checkpoint import build_policy  # noqa: E402
from slither_gym.watch import Viewer  # noqa: E402

from conftest import small_arena_config  # noqa: E402


def make_viewer(with_policy: bool) -> Viewer:
    learners = 2 if with_policy else 0
    arena = small_arena_config(num_worlds=1, learner_snakes_per_world=learners)
    observation = ObservationConfig(grid_size=32)
    env = SelfPlayArena(TrainConfig(arena=arena, observation=observation))
    policy = build_policy(TrainConfig(observation=observation)).eval() if with_policy else None
    return Viewer(env, policy, torch.device("cpu"), decisions_per_second=30.0)


def test_viewer_steps_and_draws_with_policy_and_bots_only():
    for with_policy in (True, False):
        viewer = make_viewer(with_policy)
        observation = viewer.env.reset()
        for _ in range(5):
            observation = viewer._step(observation)
            viewer._draw(observation)
