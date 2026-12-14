"""Body tightening: the simulator's parallel scan must match the client's sequential loop."""

import math

import torch

from slither_gym.sim import Arena

from conftest import place_snake, small_arena_config


def client_tightening_pass(points_oldest_first: list[list[float]], tightening: float) -> list[list[float]]:
    """Direct port of the client's loop run after a new body point is pushed.

    Starting from the third-newest point, walk toward the tail; each point moves toward its
    (already moved) newer neighbour by tightening * n / 4 for the first four, then tightening.
    """
    points = [list(point) for point in points_oldest_first]
    newer_index = len(points) - 3
    if newer_index < 1:
        return points
    newer = points[newer_index]
    pull = 0.0
    for step, index in enumerate(range(newer_index - 1, -1, -1), start=1):
        if step <= 4:
            pull = tightening * step / 4
        point = points[index]
        point[0] += (newer[0] - point[0]) * pull
        point[1] += (newer[1] - point[1]) * pull
        newer = point
    return points


def test_parallel_scan_matches_client_loop_on_a_wiggly_body():
    arena = Arena(small_arena_config(num_worlds=1, snakes_per_world=1, learner_snakes_per_world=1, max_segments=40))
    arena.reset()
    arena.alive.zero_()
    torch.manual_seed(3)
    wiggly = torch.cumsum(torch.randn(40, 2) * 30.0, dim=0)  # newest first
    ring_index = torch.remainder(-torch.arange(40), 40)
    arena.trail[0, 0, ring_index] = wiggly
    arena.newest_point[0, 0] = 0
    arena.alive[0, 0] = True
    arena.score[0, 0] = 1e5  # every ring point is part of the body

    expected = client_tightening_pass(wiggly.flip(0).tolist(), arena.game.body_tightening)
    arena._tighten_bodies(torch.ones(1, 1, dtype=torch.bool))
    tightened, _ = arena.body_points()
    assert torch.allclose(tightened[0, 0].flip(0), torch.tensor(expected), atol=1e-3)


def test_tightening_only_touches_masked_snakes(empty_arena):
    place_snake(empty_arena, 0, 0, (0.0, 0.0), heading=0.0, score=300.0)
    place_snake(empty_arena, 0, 1, (0.0, 500.0), heading=1.0, score=300.0)
    before, _ = empty_arena.body_points()
    mask = torch.zeros_like(empty_arena.alive)
    mask[0, 0] = True
    empty_arena._tighten_bodies(mask)
    after, _ = empty_arena.body_points()
    assert not torch.allclose(after[0, 0], before[0, 0])
    assert torch.equal(after[0, 1], before[0, 1])


def test_straight_snake_body_settles_to_tightened_spacing(empty_arena):
    place_snake(empty_arena, 0, 0, (-2000.0, 0.0), heading=0.0, score=300.0)
    for _ in range(150):
        empty_arena.step(empty_arena.heading.clone(), torch.zeros_like(empty_arena.alive))
    body, valid = empty_arena.body_points()
    deep = body[0, 0, 10:25]
    spacing = (deep[:-1] - deep[1:]).norm(dim=-1)
    assert torch.allclose(spacing, torch.full_like(spacing, empty_arena.settled_spacing), rtol=0.03)
    assert torch.all(body[0, 0, valid[0, 0], 1].abs() < 1e-2)


def circling_body(tightening: float) -> torch.Tensor:
    arena = Arena(small_arena_config())
    arena.reset()
    arena.alive.zero_()
    arena.game.body_tightening = tightening
    place_snake(arena, 0, 0, (0.0, 0.0), heading=0.0, score=300.0)
    for _ in range(60):
        arena.step(arena.heading + math.pi / 2, torch.zeros_like(arena.alive))
    body, valid = arena.body_points()
    return body[0, 0, valid[0, 0]]


def test_tightening_pulls_a_circling_body_inside_the_head_path():
    """Same head path either way; with tightening the body sits inside the circle it traced."""
    loose, tight = circling_body(0.0), circling_body(0.43)
    deep = slice(8, 20)
    center = loose[deep].mean(dim=0)  # untightened points lie on the circle the head traced
    loose_radius = (loose[deep] - center).norm(dim=-1).mean()
    tight_radius = (tight[deep] - center).norm(dim=-1).mean()
    assert tight_radius < 0.9 * loose_radius
