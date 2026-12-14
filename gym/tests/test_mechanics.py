import torch

from slither_gym import mechanics


def test_starting_score_maps_to_two_segments():
    growth = mechanics.GrowthModel(max_segments=411)
    assert growth.segment_count(torch.tensor([10.0])).item() == 2
    assert abs(growth.score_for_segments(2) - 10.0) < 0.2


def test_segment_count_grows_with_score_and_respects_cap():
    growth = mechanics.GrowthModel(max_segments=100)
    counts = growth.segment_count(torch.tensor([10.0, 100.0, 1000.0, 1e6]))
    assert torch.all(counts[1:] >= counts[:-1])
    assert counts[-1].item() == 100


def test_big_snakes_are_wider_faster_cruising_and_turn_slower():
    small, big = torch.tensor(1.0), torch.tensor(mechanics.MAX_SCALE)
    assert mechanics.body_radius(big) > mechanics.body_radius(small)
    assert mechanics.cruise_speed(big) > mechanics.cruise_speed(small)
    assert mechanics.turn_rate(big) < mechanics.turn_rate(small)
    assert mechanics.BOOST_SPEED_UNITS > mechanics.cruise_speed(big)


def test_wrap_angle_stays_in_range():
    wrapped = mechanics.wrap_angle(torch.tensor([7.0, -7.0, 3.5]))
    assert torch.all(wrapped.abs() <= torch.pi)
