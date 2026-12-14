import math

import torch

from slither_gym import bots
from slither_gym.bots import BotPersonality, Strategy
from slither_gym.sim import Arena

from conftest import place_food, place_snake, small_arena_config

BOT = torch.tensor([0])


def personality(strategy: Strategy, boldness: float = 1.0) -> BotPersonality:
    shape = (2, 1)
    return BotPersonality(
        strategy=torch.full(shape, int(strategy)), caution=torch.ones(shape),
        boldness=torch.full(shape, boldness), orbit_direction=torch.ones(shape),
        wander_offset=torch.zeros(shape),
    )


def act(arena: Arena, strategy: Strategy, boldness: float = 1.0):
    target, boost, _ = bots.heuristic_actions(arena.snapshot(), BOT, personality(strategy, boldness))
    return target[0, 0].item(), boost[0, 0].item()


def test_forager_heads_for_food(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_food(empty_arena, 0, 0, (0.0, 300.0), value=2.0)
    target, _ = act(empty_arena, Strategy.FORAGER)
    assert abs(target - math.pi / 2) < 0.05


def test_every_strategy_dodges_a_body_straight_ahead(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=100.0)
    # Heading +y with its body trailing back down through y = 0: a wall across our path at x = 100.
    place_snake(empty_arena, 0, 1, (100.0, 400.0), heading=math.pi / 2, score=2000.0)
    for strategy in Strategy:
        target, _ = act(empty_arena, strategy)
        assert abs(abs(target) - math.pi / 2) < 0.05, strategy.name


def test_hunter_cuts_ahead_of_smaller_snake_and_boosts(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=500.0)
    place_snake(empty_arena, 0, 1, (400.0, 300.0), heading=0.0, score=100.0)  # moving +x, above-right of us
    target, boost = act(empty_arena, Strategy.HUNTER)
    direct = math.atan2(300.0, 400.0)
    assert 0 < target < direct  # aims ahead of the prey's head, not at it
    assert boost


def test_hunter_ignores_much_bigger_snakes(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=100.0)
    place_snake(empty_arena, 0, 1, (400.0, 300.0), heading=0.0, score=5000.0)
    _, boost = act(empty_arena, Strategy.HUNTER)
    assert not boost


def test_cautious_bot_turns_away_from_bigger_head_and_never_boosts(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=100.0)
    place_snake(empty_arena, 0, 1, (-150.0, 200.0), heading=math.pi, score=2000.0)
    place_food(empty_arena, 0, 0, (60.0, 0.0), value=20.0)
    target, boost = act(empty_arena, Strategy.CAUTIOUS)
    away = math.atan2(-200.0, 150.0)
    assert abs(target - away) < 0.05
    assert not boost


def test_encircler_orbits_a_much_smaller_snake(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=3000.0)
    place_snake(empty_arena, 0, 1, (0.0, 600.0), heading=math.pi, score=50.0)
    target, _ = act(empty_arena, Strategy.ENCIRCLER)
    toward_prey = math.pi / 2
    assert 0.2 < abs(target - toward_prey) < math.pi / 2  # steers around, not straight at it


def test_bots_outlive_random_steering():
    """With the same arena, scripted bots should survive much longer than random steering."""
    def mean_lives(use_bots: bool) -> float:
        torch.manual_seed(1)
        arena = Arena(small_arena_config(num_worlds=8, snakes_per_world=8, arena_radius_range=(1500.0, 1500.0)))
        arena.reset()
        slots = torch.arange(8)
        state = BotPersonality.sample((8, 8), torch.tensor([0.3, 0.2, 0.1, 0.2, 0.1, 0.1]))
        deaths = 0
        for _ in range(300):
            if use_bots:
                target, boost, state = bots.heuristic_actions(arena.snapshot(), slots, state)
            else:
                target = arena.heading + (torch.rand_like(arena.heading) - 0.5) * 2.0
                boost = torch.zeros_like(arena.alive)
            events = arena.step(target, boost)
            deaths += events.died.sum().item()
            arena.respawn(events.died)
        return deaths

    assert mean_lives(use_bots=True) < 0.5 * mean_lives(use_bots=False)


def test_personalities_resample_only_where_masked():
    original = BotPersonality.sample((4, 3), torch.ones(6))
    mask = torch.zeros(4, 3, dtype=torch.bool)
    mask[2, 1] = True
    torch.manual_seed(5)
    resampled = original.resampled_where(mask, torch.tensor([0.0, 0, 0, 0, 0, 1]))
    assert resampled.strategy[2, 1].item() == Strategy.WANDERER
    assert torch.equal(resampled.caution[~mask], original.caution[~mask])
