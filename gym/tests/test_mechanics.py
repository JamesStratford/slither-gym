import math

import torch

from slither_gym import mechanics
from slither_gym.config import GameConstants

MECHANICS = mechanics.Mechanics(GameConstants(), max_segments=411)


def test_starting_score_maps_to_two_segments():
    assert MECHANICS.segment_count(torch.tensor([10.0])).item() == 2
    assert abs(MECHANICS.score_for_segments(2) - 10.0) < 0.2


def test_segment_count_grows_with_score_and_respects_cap():
    capped = mechanics.Mechanics(GameConstants(), max_segments=100)
    counts = capped.segment_count(torch.tensor([10.0, 100.0, 1000.0, 1e6]))
    assert torch.all(counts[1:] >= counts[:-1])
    assert counts[-1].item() == 100


def test_speeds_follow_client_formula():
    constants = GameConstants()
    small = MECHANICS.cruise_speed(torch.tensor(1.0)).item()
    expected = (constants.base_speed + constants.speed_per_scale) / 4 * 125
    assert abs(small - expected) < 1e-3
    assert MECHANICS.boost_speed > MECHANICS.cruise_speed(torch.tensor(mechanics.MAX_SCALE)).item()


def test_big_snakes_turn_slower():
    small, big = torch.tensor(1.0), torch.tensor(mechanics.MAX_SCALE)
    speed = torch.tensor(MECHANICS.boost_speed)
    assert MECHANICS.turn_rate(big, speed) < MECHANICS.turn_rate(small, speed)
    assert abs(MECHANICS.turn_rate(small, speed).item() - 0.033 * 125) < 1e-4


def test_slow_snakes_turn_proportionally_slower():
    scale = torch.tensor(1.0)
    divisor_speed = mechanics.client_speed_to_units_per_second(GameConstants().turn_speed_divisor)
    full = MECHANICS.turn_rate(scale, torch.tensor(divisor_speed))
    half = MECHANICS.turn_rate(scale, torch.tensor(divisor_speed / 2))
    assert abs(half.item() - full.item() / 2) < 1e-5


def test_heading_is_quantised_to_client_steering_directions():
    step = 2 * math.pi / 251
    quantised = MECHANICS.quantize_heading(torch.tensor([0.0, 1.5 * step, -0.5 * step, 2 * math.pi - 1e-4]))
    assert torch.allclose(quantised, torch.tensor([0.0, step, 2 * math.pi - step, 250 * step]), atol=1e-5)


def test_camera_zooms_out_as_snake_grows():
    zoom = mechanics.camera_zoom(torch.tensor([2, 20, 40, 100, 411]))
    assert abs(zoom[0].item() - mechanics.SMALLEST_ZOOM) < 1e-6
    assert zoom[1] == zoom[0]  # flat until 20 segments
    assert torch.all(zoom[2:] < zoom[1:-1])
    assert mechanics.SMALLEST_ZOOM / zoom[-1].item() > 1.6


def test_wrap_angle_stays_in_range():
    wrapped = mechanics.wrap_angle(torch.tensor([7.0, -7.0, 3.5]))
    assert torch.all(wrapped.abs() <= torch.pi)
