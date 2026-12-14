import math

import pytest
import torch

from slither_gym.config import ObservationConfig, RewardConfig, TrainConfig
from slither_gym.env import SelfPlayArena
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
        score_at_death=torch.zeros(shape), killed_by=torch.full(shape, NOT_KILLED),
    )


def kill(events: DecisionEvents, killer: int, victim: int, victim_score: float) -> None:
    events.died[0, victim] = True
    events.score_at_death[0, victim] = victim_score
    events.killed_by[0, victim] = killer
    events.kills[0, killer] += 1


def test_killing_a_big_snake_pays_more_than_a_small_one():
    env = make_env()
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
