import math

import pytest
import torch

from slither_gym import enclosure
from slither_gym.config import ObservationConfig, RewardConfig, TrainConfig
from slither_gym.env import SelfPlayArena
from slither_gym.sim import Snapshot

from conftest import small_arena_config

POINTS = 120


def ring(radius: float, start_degrees: float, end_degrees: float, centre=(0.0, 0.0)) -> torch.Tensor:
    """Body points along an arc from start to end (degrees, counter-clockwise), as (POINTS, 2)."""
    angles = torch.linspace(math.radians(start_degrees), math.radians(end_degrees), POINTS)
    return torch.stack((centre[0] + radius * torch.cos(angles), centre[1] + radius * torch.sin(angles)), dim=-1)


def snapshot_of(heads: list[tuple[float, float]], bodies: list[torch.Tensor | None], score: float = 100.0) -> Snapshot:
    snakes = len(heads)
    body_xy = torch.zeros(1, snakes, POINTS, 2)
    body_valid = torch.zeros(1, snakes, POINTS, dtype=torch.bool)
    for slot, body in enumerate(bodies):
        if body is not None:
            body_xy[0, slot], body_valid[0, slot] = body, True
    return Snapshot(
        head_xy=torch.tensor([heads]), heading=torch.zeros(1, snakes), radius=torch.full((1, snakes), 15.0),
        scale=torch.ones(1, snakes), score=torch.full((1, snakes), score), alive=torch.ones(1, snakes, dtype=torch.bool),
        boosting=torch.zeros(1, snakes, dtype=torch.bool), body_xy=body_xy, body_valid=body_valid,
        food_xy=torch.zeros(1, 1, 2), food_value=torch.zeros(1, 1), food_alive=torch.zeros(1, 1, dtype=torch.bool),
        arena_radius=torch.tensor([5000.0]),
    )


def test_a_closed_ring_traps_and_an_open_one_shows_the_way_out():
    closed = enclosure.measure(snapshot_of([(0.0, 0.0), (300.0, 0.0)], [None, ring(300.0, 0.0, 359.0)]))
    assert closed.blocked[0, 0] == 1.0 and closed.gap_width[0, 0] == 0.0
    assert closed.trap_level[0, 0].item() == pytest.approx(1.0)

    # The ring is open on the left (90 degrees counter-clockwise from the heading).
    open_left = enclosure.measure(snapshot_of([(0.0, 0.0), (300.0, 0.0)], [None, ring(300.0, 135.0, 405.0)]))
    assert 0.7 < open_left.blocked[0, 0] < 0.8
    assert open_left.trap_level[0, 0] == 0.0
    assert open_left.gap_angle[0, 0].item() == pytest.approx(math.pi / 2, abs=0.2)
    assert open_left.gap_width[0, 0].item() == pytest.approx(0.25, abs=0.05)


def test_own_body_and_distant_bodies_do_not_trap():
    coiled = enclosure.measure(snapshot_of([(0.0, 0.0)], [ring(200.0, 0.0, 359.0)]))
    assert coiled.blocked[0, 0] == 0.0  # its own coil, as when it wraps around prey
    distant = enclosure.measure(snapshot_of([(0.0, 0.0), (2000.0, 0.0)], [None, ring(2000.0, 0.0, 359.0)]))
    assert distant.blocked[0, 0] == 0.0


def test_two_snakes_share_credit_for_a_trap():
    halves = [None, ring(300.0, 0.0, 179.0), ring(300.0, 180.0, 359.0)]
    measured = enclosure.measure(snapshot_of([(0.0, 0.0), (300.0, 0.0), (-300.0, 0.0)], halves))
    assert measured.blocked[0, 0] == 1.0
    assert measured.shares[0, 0, 1].item() == pytest.approx(0.5, abs=0.05)
    assert measured.shares[0, 0, 2].item() == pytest.approx(0.5, abs=0.05)


def shaping_env(**reward) -> SelfPlayArena:
    arena = small_arena_config(num_worlds=1, snakes_per_world=4, learner_snakes_per_world=3)
    config = TrainConfig(arena=arena, observation=ObservationConfig(grid_size=16),
                         reward=RewardConfig(entrapped_penalty=0.5, entrapping_reward=0.5, **reward))
    env = SelfPlayArena(config)
    env.reset()
    return env


def potentials(env: SelfPlayArena, snapshot: Snapshot) -> torch.Tensor:
    env.arena.score[:] = snapshot.score
    return env._enclosure_potential(enclosure.measure(snapshot))[0][0]


def test_trapping_pays_the_hunter_and_costs_the_victim():
    env = shaping_env()
    trap = snapshot_of([(0.0, 0.0), (300.0, 0.0), (0.0, 3000.0), (0.0, -3000.0)],
                       [None, ring(300.0, 0.0, 359.0), None, None])
    potential = potentials(env, trap)
    victim_size = 1.0 + 0.5 * math.log(100.0 / env.config.start_score)
    assert potential[0].item() == pytest.approx(-0.5)
    assert potential[1].item() == pytest.approx(0.5 * victim_size)


def test_bigger_victims_and_more_of_them_pay_more():
    env = shaping_env()
    one = snapshot_of([(0.0, 0.0), (300.0, 0.0), (0.0, 3000.0), (0.0, -3000.0)],
                      [None, ring(300.0, 0.0, 359.0), None, None])
    small_victim = potentials(env, one)[1].item()
    big_victim = potentials(env, snapshot_of(one.head_xy[0].tolist(), [None, ring(300.0, 0.0, 359.0), None, None],
                                             score=1000.0))[1].item()
    assert big_victim > small_victim

    # The same hunter's body closes a ring round each of two victims at once.
    two_rings = torch.cat((ring(300.0, 0.0, 359.0)[::2], ring(300.0, 0.0, 359.0, centre=(1500.0, 0.0))[::2]))
    two = snapshot_of([(0.0, 0.0), (300.0, 0.0), (1500.0, 0.0), (0.0, -3000.0)], [None, two_rings, None, None])
    both = enclosure.measure(two)
    assert both.trap_level[0, 0].item() == pytest.approx(1.0) and both.trap_level[0, 2].item() == pytest.approx(1.0)
    two_victims = potentials(env, two)[1].item()
    assert two_victims > 2 * small_victim  # two victims, plus the bonus for the second


def test_escaping_refunds_the_penalty_and_takes_back_the_hunters_reward():
    env = shaping_env()
    heads = [(0.0, 0.0), (300.0, 0.0), (0.0, 3000.0), (0.0, -3000.0)]
    trapped = potentials(env, snapshot_of(heads, [None, ring(300.0, 0.0, 359.0), None, None]))
    escaped = potentials(env, snapshot_of(heads, [None, ring(300.0, 0.0, 200.0), None, None]))
    gamma = env.discount
    into_trap = gamma * trapped - torch.zeros_like(trapped)
    out_again = gamma * escaped - trapped
    assert into_trap[0] < 0 < out_again[0]  # the victim pays going in and gets it back getting out
    assert into_trap[1] > 0 > out_again[1]  # the hunter's reward goes back if the victim escapes
