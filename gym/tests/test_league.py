import random

import torch
from torch import nn

from slither_gym.config import PPOConfig
from slither_gym.league import MINIMUM_WEIGHT, RESULT_MEMORY, OpponentLeague, Snapshot

SETTINGS = PPOConfig(opponent_pool_size=3, archive_interval=100, archive_size=2, recent_opponent_fraction=0.0)


def league_with_updates(*updates: int) -> OpponentLeague:
    league = OpponentLeague(SETTINGS)
    for update in updates:
        league.add(nn.Linear(2, 2), update)
    return league


def test_recent_pool_follows_the_learner_and_the_archive_spans_the_run():
    league = league_with_updates(0, 25, 50, 75, 100, 125, 150, 175, 200, 225)
    assert [snapshot.update for snapshot in league.recent] == [175, 200, 225]
    assert [snapshot.update for snapshot in league.archive] == [100, 200]  # oldest dropped past archive_size
    assert [snapshot.update for snapshot in league.snapshots] == [175, 200, 225, 100]


def test_picks_favour_the_snapshots_the_learner_beats_least():
    league = league_with_updates(0, 100)
    beaten, troublesome = league.snapshots
    beaten.record(learner_kills=90.0, opponent_kills=10.0)
    troublesome.record(learner_kills=30.0, opponent_kills=70.0)
    rng = random.Random(0)
    picks = [league.pick(rng) for _ in range(2000)]
    assert picks.count(troublesome) > 10 * picks.count(beaten) > 0


def test_results_fade_so_win_rates_follow_the_learner():
    snapshot = Snapshot({}, update=0)
    snapshot.record(learner_kills=0.0, opponent_kills=RESULT_MEMORY)
    for _ in range(10):  # the learner improves and starts winning
        snapshot.record(learner_kills=RESULT_MEMORY / 8, opponent_kills=0.0)
    assert snapshot.learner_win_rate > 0.8  # the recent wins outweigh the faded losses
    assert snapshot.learner_kills + snapshot.opponent_kills <= RESULT_MEMORY


def test_league_round_trips_and_checks_architecture():
    league = league_with_updates(0, 100, 125)
    league.snapshots[0].record(5.0, 3.0)
    restored = OpponentLeague(SETTINGS)
    restored.load_state_dict(league.state_dict())
    assert [snapshot.update for snapshot in restored.recent] == [0, 100, 125]
    assert [snapshot.update for snapshot in restored.archive] == [0, 100]
    assert restored.archive[1] is restored.recent[1]  # shared, not duplicated
    assert restored.snapshots[0].learner_kills == 5.0
    assert restored.fits(nn.Linear(2, 2)) and not restored.fits(nn.Linear(3, 2))


def test_every_snapshot_keeps_a_chance():
    league = league_with_updates(0)
    league.snapshots[0].record(learner_kills=RESULT_MEMORY, opponent_kills=0.0)
    assert MINIMUM_WEIGHT > 0
    assert league.pick(random.Random(0)) is league.snapshots[0]


def test_opponent_players_credit_kills_to_each_group():
    from dataclasses import replace as replace_config

    from slither_gym.checkpoint import build_policy
    from slither_gym.config import ObservationConfig, TrainConfig
    from slither_gym.opponents import OpponentPlayers
    from slither_gym.sim import NOT_KILLED, DecisionEvents

    from conftest import small_arena_config

    arena = small_arena_config(num_worlds=4, snakes_per_world=4, learner_snakes_per_world=2,
                               opponent_snakes_per_world=1)
    config = TrainConfig(arena=arena, observation=ObservationConfig(grid_size=16),
                         ppo=replace_config(PPOConfig(), opponent_groups=2))
    players = OpponentPlayers(build_policy(config), config, torch.device("cpu"))
    shape = (4, 4)
    events = DecisionEvents(
        died=torch.zeros(shape, dtype=torch.bool), kills=torch.zeros(shape), score_gain=torch.zeros(shape),
        corpse_eaten=torch.zeros(shape), score_at_death=torch.zeros(shape),
        killed_by=torch.full(shape, NOT_KILLED),
    )
    events.died[0, 2], events.killed_by[0, 2] = True, 1  # group 0: a learner kills the opponent
    events.died[3, 0], events.killed_by[3, 0] = True, 2  # group 1: the opponent kills a learner
    events.died[3, 1], events.killed_by[3, 1] = True, 3  # group 1: a bot's kill counts for neither
    players.observe(events)
    assert players.results.tolist() == [[1.0, 0.0], [0.0, 1.0]]
