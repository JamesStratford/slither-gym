import math

import torch

from slither_gym import mechanics
from slither_gym.sim import BORDER, NOT_KILLED, Arena

from conftest import place_food, place_snake, small_arena_config


def no_boost(arena: Arena) -> torch.Tensor:
    return torch.zeros_like(arena.alive)


def decision_seconds(arena: Arena) -> float:
    return arena.config.physics_dt * arena.config.substeps_per_decision


def decisions_in(arena: Arena, seconds: float) -> int:
    return max(1, round(seconds / decision_seconds(arena)))


def step_for(arena: Arena, seconds: float, boost: torch.Tensor):
    """Step straight ahead for about `seconds`, stopping after the first death."""
    for _ in range(decisions_in(arena, seconds)):
        events = arena.step(arena.heading.clone(), boost)
        if events.died.any():
            break
    return events


def test_reset_spawns_live_snakes_inside_the_arena():
    arena = Arena(small_arena_config(big_spawn_prob=0.5))
    arena.reset()
    assert arena.alive.all()
    assert torch.all(arena.head_xy.norm(dim=-1) < arena.arena_radius[:, None])
    assert arena.food_alive[:, : arena.config.natural_food_slots].all()


def test_snake_moves_straight_at_cruise_speed(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0)
    empty_arena.step(empty_arena.heading.clone(), no_boost(empty_arena))
    expected = empty_arena.mechanics.cruise_speed(empty_arena.scale[0, 0]) * decision_seconds(empty_arena)
    assert torch.allclose(empty_arena.head_xy[0, 0], torch.tensor([float(expected), 0.0]), atol=1e-3)


def test_turning_is_limited_by_turn_rate(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0)
    target = torch.full_like(empty_arena.heading, math.pi / 2)
    empty_arena.step(target, no_boost(empty_arena))
    scale = empty_arena.scale[0, 0]
    speed = empty_arena.mechanics.cruise_speed(scale)
    max_turn = empty_arena.mechanics.turn_rate(scale, speed) * decision_seconds(empty_arena)
    assert abs(empty_arena.heading[0, 0].item() - float(max_turn)) < 1e-4


def test_body_follows_the_head_path_without_tightening(empty_arena):
    empty_arena.game.body_tightening = 0.0
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=200.0)
    for _ in range(30):
        empty_arena.step(empty_arena.heading.clone(), no_boost(empty_arena))
    body, valid = empty_arena.body_points()
    spacing = (body[0, 0, :-1] - body[0, 0, 1:]).norm(dim=-1)[valid[0, 0, 1:]]
    assert torch.allclose(spacing, torch.full_like(spacing, empty_arena.game.segment_spacing), atol=1e-2)
    assert torch.all(body[0, 0, valid[0, 0], 1].abs() < 1e-3)


def test_head_into_body_kills_and_credits_killer(empty_arena):
    # Snake 1 lies along the x axis heading +x; snake 0 drives straight down into it.
    place_snake(empty_arena, 0, 1, (500.0, 0.0), heading=0.0, score=500.0)
    place_snake(empty_arena, 0, 0, (300.0, 40.0), heading=-math.pi / 2)
    events = step_for(empty_arena, seconds=0.25, boost=no_boost(empty_arena))
    assert events.died[0, 0] and not events.died[0, 1]
    assert events.killed_by[0, 0].item() == 1
    assert events.kills[0, 1].item() == 1.0
    assert events.killed_by[0, 1].item() == NOT_KILLED


def test_death_turns_body_into_food(empty_arena):
    place_snake(empty_arena, 0, 1, (500.0, 0.0), heading=0.0, score=500.0)
    place_snake(empty_arena, 0, 0, (300.0, 40.0), heading=-math.pi / 2, score=500.0)
    segments = empty_arena.segment_count[0, 0].item()
    events = empty_arena.step(empty_arena.heading.clone(), no_boost(empty_arena))
    assert events.died[0, 0]
    dynamic = slice(empty_arena.config.natural_food_slots, empty_arena.trash_slot)
    dropped = empty_arena.food_value[0, dynamic][empty_arena.food_alive[0, dynamic]]
    assert dropped.numel() == segments
    expected_total = empty_arena.config.death_food_fraction * 500.0
    assert abs(dropped.sum().item() - expected_total) / expected_total < 0.05


def test_leaving_the_arena_kills(empty_arena):
    radius = empty_arena.arena_radius[0].item()
    place_snake(empty_arena, 0, 0, (radius - 5.0, 0.0), heading=0.0)
    events = empty_arena.step(empty_arena.heading.clone(), no_boost(empty_arena))
    assert events.died[0, 0]
    assert events.killed_by[0, 0].item() == BORDER


def test_eating_food_adds_its_value_and_removes_it(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_food(empty_arena, 0, 0, (30.0, 0.0), value=2.5)
    events = empty_arena.step(empty_arena.heading.clone(), no_boost(empty_arena))
    assert not empty_arena.food_alive[0, 0]
    assert abs(events.score_gain[0, 0].item() - 2.5) < 1e-4


def test_boost_is_faster_costs_score_and_drops_food(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=300.0)
    boost = no_boost(empty_arena)
    boost[0, 0] = True
    decisions = decisions_in(empty_arena, seconds=0.5)
    for _ in range(decisions):
        events = empty_arena.step(empty_arena.heading.clone(), boost)
    expected_distance = empty_arena.mechanics.boost_speed * decision_seconds(empty_arena) * decisions
    assert abs(empty_arena.head_xy[0, 0, 0].item() - expected_distance) < 1e-2
    assert empty_arena.score[0, 0] < 300.0
    assert events.score_gain[0, 0] < 0
    dynamic = slice(empty_arena.config.natural_food_slots, empty_arena.trash_slot)
    assert empty_arena.food_alive[0, dynamic].any()


def test_cannot_boost_below_minimum_score(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=10.0)
    boost = torch.ones_like(empty_arena.alive)
    empty_arena.step(empty_arena.heading.clone(), boost)
    assert not empty_arena.boosting[0, 0]
    assert empty_arena.score[0, 0].item() == 10.0


def test_respawn_only_touches_masked_snakes():
    arena = Arena(small_arena_config())
    arena.reset()
    before = arena.head_xy.clone()
    mask = torch.zeros_like(arena.alive)
    mask[1, 2] = True
    arena.respawn(mask)
    assert torch.equal(arena.head_xy[~mask], before[~mask])
    assert not torch.equal(arena.head_xy[1, 2], before[1, 2])


def test_long_random_run_keeps_state_consistent():
    arena = Arena(small_arena_config(big_spawn_prob=0.5))
    arena.reset()
    for _ in range(200):
        target = arena.heading + (torch.rand_like(arena.heading) - 0.5) * 2.0
        events = arena.step(target, torch.rand_like(arena.heading) < 0.2)
        arena.respawn(events.died)
    assert arena.alive.all()
    assert torch.isfinite(arena.head_xy).all() and torch.isfinite(arena.score).all()
    assert torch.all(arena.score > 0)
    assert not arena.food_alive[:, arena.trash_slot].any()
