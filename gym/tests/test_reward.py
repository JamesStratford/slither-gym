import math
from dataclasses import replace

import pytest
import torch

from slither_gym.config import ObservationConfig, RewardConfig, TrainConfig
from slither_gym.env import TURN_OFFSETS, SelfPlayArena
from slither_gym.sim import BORDER, NOT_KILLED, DecisionEvents

from conftest import small_arena_config

REWARD = RewardConfig()


def make_env() -> SelfPlayArena:
    arena = small_arena_config(num_worlds=1, snakes_per_world=4, learner_snakes_per_world=3)
    env = SelfPlayArena(TrainConfig(arena=arena, observation=ObservationConfig(grid_size=16)))
    env.reset()
    return env


def quiet_events(env: SelfPlayArena) -> DecisionEvents:
    shape = env.arena.score.shape
    return DecisionEvents(
        died=torch.zeros(shape, dtype=torch.bool), kills=torch.zeros(shape), score_gain=torch.zeros(shape),
        corpse_eaten=torch.zeros(shape), score_at_death=torch.zeros(shape), killed_by=torch.full(shape, NOT_KILLED),
    )


def kill(events: DecisionEvents, killer: int, victim: int, victim_score: float) -> None:
    events.died[0, victim] = True
    events.score_at_death[0, victim] = victim_score
    events.killed_by[0, victim] = killer
    events.kills[0, killer] += 1


def test_killing_a_big_snake_pays_more_than_a_small_one():
    env = make_env()
    env.arena.score[0, 0] = 1000.0  # as big as its victim: no giant-kill bonus here
    events = quiet_events(env)
    kill(events, killer=0, victim=2, victim_score=1000.0)
    kill(events, killer=1, victim=3, victim_score=10.0)
    reward = env._reward(events)[0]
    assert reward[0].item() == pytest.approx(REWARD.kill_bonus + REWARD.kill_bonus_per_log_victim_score * math.log(100))
    assert reward[1].item() == pytest.approx(REWARD.kill_bonus)
    assert reward[2].item() == pytest.approx(-(REWARD.death_base + REWARD.death_per_log_score * math.log(100)))


def test_border_deaths_credit_nobody():
    env = make_env()
    events = quiet_events(env)
    events.died[0, 1] = True
    events.score_at_death[0, 1] = 500.0
    events.killed_by[0, 1] = BORDER
    reward = env._reward(events)[0]
    assert reward[0].item() == 0.0 and reward[2].item() == 0.0 and reward[3].item() == 0.0


def test_growth_pays_on_a_log_scale():
    env = make_env()
    events = quiet_events(env)
    env.arena.score[0, 0], events.score_gain[0, 0] = 40.0, 20.0  # 20 -> 40
    env.arena.score[0, 1], events.score_gain[0, 1] = 4000.0, 2000.0  # 2000 -> 4000
    reward = env._reward(events)[0]
    assert reward[0].item() == pytest.approx(REWARD.growth_per_log_score * math.log(2), rel=1e-5)
    assert reward[1].item() == pytest.approx(reward[0].item(), rel=1e-5)


def test_lives_record_the_score_of_their_prey():
    env = make_env()
    events = quiet_events(env)
    kill(events, killer=0, victim=2, victim_score=300.0)
    kill(events, killer=0, victim=3, victim_score=50.0)
    env.life_prey_score += env._credit_to_killers(events, events.score_at_death)
    assert env.life_prey_score[0, 0].item() == pytest.approx(350.0)
    assert env.life_prey_score[0, 1].item() == 0.0


def test_eating_a_corpse_pays_on_top_of_growth():
    env = make_env()
    events = quiet_events(env)
    env.arena.score[0, 0], events.score_gain[0, 0] = 1000.0, 500.0
    env.arena.score[0, 1], events.score_gain[0, 1] = 1000.0, 500.0
    events.corpse_eaten[0, 0] = 500.0
    reward = env._reward(events)[0]
    assert reward[0].item() - reward[1].item() == pytest.approx(REWARD.corpse_food_per_score * 500.0, rel=1e-5)


def test_only_dead_snakes_food_counts_as_corpse():
    env = make_env()
    arena = env.arena
    arena.boosting[0, 1] = True
    arena.boost_food_debt[0, 1] = 100.0
    arena._pay_boost_cost(arena.body_points()[0])
    died = torch.zeros_like(arena.alive)
    died[0, 2] = True
    body_xy, body_valid = arena.body_points()
    arena._turn_into_food(died, body_xy, body_valid)

    corpse_value = (arena.food_value * arena.food_alive * arena.food_from_corpse).sum().item()
    dynamic_value = (arena.food_value * arena.food_alive)[:, arena.config.natural_food_slots:].sum().item()
    assert corpse_value == pytest.approx(arena.config.death_food_fraction * arena.score[0, 2].item(), rel=1e-4)
    assert dynamic_value > corpse_value  # the boost trail is there too, but isn't corpse food


def test_eating_corpse_food_is_counted():
    env = make_env()
    arena = env.arena
    died = torch.zeros_like(arena.alive)
    died[0, 2] = True
    body_xy, body_valid = arena.body_points()
    arena._turn_into_food(died, body_xy, body_valid)
    pellet = int((arena.food_alive & arena.food_from_corpse)[0].nonzero()[0])
    arena.head_xy[0, 0] = arena.food_xy[0, pellet]
    arena.corpse_eaten = torch.zeros_like(arena.score)
    arena._eat_food()
    assert arena.corpse_eaten[0, 0].item() >= arena.food_value[0, pellet].item() > 0


def test_slots_that_are_not_deciding_keep_steering_at_their_last_target():
    env = make_env()
    turn_hard = torch.zeros(1, 3, 2, dtype=torch.long)
    turn_hard[..., 0] = 0  # the largest left turn
    env.config = replace(env.config, sticky_action_prob=0.0)
    env.advance(turn_hard)
    first_target = env.held_target.clone()
    straight = torch.full((1, 3, 2), 0, dtype=torch.long)
    straight[..., 0] = len(TURN_OFFSETS) // 2
    env.advance(straight, deciding=torch.tensor([False, True, True]))
    alive = env.arena.alive[0, 0]
    if alive:
        assert env.held_target[0, 0].item() == pytest.approx(first_target[0, 0].item())
    assert env.held_target[0, 1].item() == pytest.approx(env.arena.heading[0, 1].item(), abs=0.5)


def test_a_small_snake_killing_a_giant_earns_a_big_bonus():
    env = make_env()
    env.arena.score[0, 0] = 50.0  # the small killer
    env.arena.score[0, 1] = 5000.0  # a big killer
    events = quiet_events(env)
    kill(events, killer=0, victim=2, victim_score=5000.0)
    kill(events, killer=1, victim=3, victim_score=5000.0)
    reward = env._reward(events)[0]
    upset = REWARD.giant_kill_bonus * math.log(5000.0 / 50.0)
    assert reward[0].item() - reward[1].item() == pytest.approx(upset, rel=1e-4)  # same victim size, 100x upset
    assert env._giant_kills_by_learners(events).item() == 1  # only the small killer's counts as a giant kill


def test_behemoth_slots_always_spawn_huge():
    from slither_gym.config import ArenaConfig
    from slither_gym.sim import Arena

    arena = Arena(small_arena_config(num_worlds=8, snakes_per_world=4, behemoths_per_world=1))
    arena.reset()
    low, high = arena.config.behemoth_score_range
    assert ((arena.score[:, 3] >= low) & (arena.score[:, 3] <= high)).all()
    assert (arena.score[:, :3] < low).all()
