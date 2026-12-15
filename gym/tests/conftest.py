import math

import pytest
import torch

from slither_gym.config import ArenaConfig
from slither_gym.sim import Arena


def small_arena_config(**overrides) -> ArenaConfig:
    defaults = dict(
        num_worlds=2, snakes_per_world=3, learner_snakes_per_world=2, opponent_snakes_per_world=0,
        max_segments=64, natural_food_slots=16, dynamic_food_slots=256,
        arena_radius_range=(5000.0, 5000.0), big_spawn_prob=0.0, sticky_action_prob=0.0, behemoths_per_world=0,
    )
    defaults.update(overrides)
    return ArenaConfig(**defaults)


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


@pytest.fixture
def empty_arena() -> Arena:
    """Arena with every snake dead and no food, ready for hand-placed scenarios."""
    arena = Arena(small_arena_config())
    arena.reset()
    arena.alive.zero_()
    arena.food_alive.zero_()
    arena.config.natural_food_respawn_prob = 0.0
    return arena


def place_snake(arena: Arena, world: int, slot: int, head_xy, heading: float, score: float = 10.0) -> None:
    """Place a live snake whose body trails in a straight line behind its head."""
    direction = torch.tensor([math.cos(heading), math.sin(heading)])
    head = torch.tensor(head_xy, dtype=torch.float32)
    age = torch.arange(arena.num_segments, dtype=torch.float32)
    points = head - direction * age[:, None] * arena.game.segment_spacing
    ring_index = torch.remainder(-torch.arange(arena.num_segments), arena.num_segments)
    arena.trail[world, slot, ring_index] = points
    arena.newest_point[world, slot] = 0
    arena.head_xy[world, slot] = head
    arena.heading[world, slot] = heading
    arena.target_heading[world, slot] = heading
    arena.score[world, slot] = score
    arena.distance_since_point[world, slot] = 0.0
    arena.boost_food_debt[world, slot] = 0.0
    arena.alive[world, slot] = True


def place_food(arena: Arena, world: int, slot: int, xy, value: float) -> None:
    arena.food_xy[world, slot] = torch.tensor(xy, dtype=torch.float32)
    arena.food_value[world, slot] = value
    arena.food_alive[world, slot] = True
