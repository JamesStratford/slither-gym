import math

import torch

from slither_gym.config import ObservationConfig
from slither_gym.observation import FOOD, NUM_SCALARS, OTHER_BODY, OTHER_HEAD, OUTSIDE, OWN_BODY, ObservationEncoder

from conftest import place_food, place_snake

CONFIG = ObservationConfig(grid_size=32, view_radius=800.0)


def encode_for_slot_zero(arena):
    encoder = ObservationEncoder(CONFIG, arena.config.boost_min_score)
    grid, scalars = encoder.encode(arena.snapshot(), torch.tensor([0]))
    return grid[0, 0].float() / 255.0, scalars[0, 0]


def occupied_cells(channel: torch.Tensor) -> torch.Tensor:
    return channel.nonzero().float()


def test_food_ahead_appears_above_center_regardless_of_heading(empty_arena):
    for heading in (0.0, 1.0, -2.5):
        empty_arena.food_alive.zero_()
        place_snake(empty_arena, 0, 0, (100.0, 100.0), heading=heading)
        ahead = (100.0 + 400.0 * math.cos(heading), 100.0 + 400.0 * math.sin(heading))
        place_food(empty_arena, 0, 0, ahead, value=3.0)
        grid, _ = encode_for_slot_zero(empty_arena)
        (row, col), = occupied_cells(grid[FOOD]).tolist()
        assert row < CONFIG.grid_size / 2 - 2
        assert abs(col - (CONFIG.grid_size / 2 - 0.5)) <= 1


def test_food_to_the_right_appears_right_of_center(empty_arena):
    # Lateral axis is +90 degrees from heading, matching the game's screen coordinates (y down).
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_food(empty_arena, 0, 0, (0.0, 400.0), value=3.0)
    grid, _ = encode_for_slot_zero(empty_arena)
    (row, col), = occupied_cells(grid[FOOD]).tolist()
    assert col > CONFIG.grid_size / 2 + 2
    assert abs(row - (CONFIG.grid_size / 2 - 0.5)) <= 1


def test_own_body_trails_below_and_other_snakes_are_separate_channels(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=300.0)
    place_snake(empty_arena, 0, 1, (300.0, -200.0), heading=math.pi / 2, score=100.0)
    grid, _ = encode_for_slot_zero(empty_arena)
    own_rows = occupied_cells(grid[OWN_BODY])[:, 0]
    assert own_rows.min() >= CONFIG.grid_size / 2 - 1
    assert grid[OTHER_BODY].sum() > 0 and grid[OTHER_HEAD].sum() > 0
    assert (grid[OWN_BODY] * grid[OTHER_BODY]).sum() == 0


def test_arena_edge_is_marked_outside(empty_arena):
    radius = empty_arena.arena_radius[0].item()
    place_snake(empty_arena, 0, 0, (radius - 300.0, 0.0), heading=0.0)
    grid, scalars = encode_for_slot_zero(empty_arena)
    assert grid[OUTSIDE, 0].mean() > 0.9  # top row is beyond the edge
    assert grid[OUTSIDE, -1].mean() == 0.0
    assert scalars.shape == (NUM_SCALARS,)
    assert 0.0 < scalars[4].item() < 0.5  # border distance
