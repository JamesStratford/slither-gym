import math

import pytest
import torch

from slither_gym.config import ObservationConfig, RewardConfig, TrainConfig
from slither_gym.env import SelfPlayArena, team_ids
from slither_gym.observation import TEAMMATE_FAR_VIEWS, ObservationEncoder
from slither_gym.sim import NOT_KILLED, DecisionEvents

from conftest import place_snake, small_arena_config
from test_enclosure import ring, snapshot_of

from slither_gym import enclosure

REWARD = RewardConfig()


def test_teams_group_consecutive_learners_then_opponents_and_bots_play_alone():
    assert team_ids(learners=8, opponents=3, bots=5, team_size=3) == [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 6, 7, 8]
    assert team_ids(learners=2, opponents=1, bots=1, team_size=1) == [0, 1, 2, 3]


def team_env(team_size: int = 2) -> SelfPlayArena:
    arena = small_arena_config(num_worlds=1, snakes_per_world=5, learner_snakes_per_world=4, team_size=team_size,
                               team_world_share=1.0)
    env = SelfPlayArena(TrainConfig(arena=arena, observation=ObservationConfig(grid_size=32)))
    env.reset()
    return env


def quiet_events(env: SelfPlayArena) -> DecisionEvents:
    shape = env.arena.score.shape
    return DecisionEvents(died=torch.zeros(shape, dtype=torch.bool), kills=torch.zeros(shape),
                          score_gain=torch.zeros(shape), corpse_eaten=torch.zeros(shape),
                          score_at_death=torch.zeros(shape), killed_by=torch.full(shape, NOT_KILLED))


def kill(events: DecisionEvents, killer: int, victim: int, victim_score: float = 1000.0) -> None:
    events.died[0, victim], events.score_at_death[0, victim] = True, victim_score
    events.killed_by[0, victim] = killer
    events.kills[0, killer] += 1


def test_nearby_teammates_share_a_kill_and_friendly_fire_costs_more_than_dying():
    env = team_env()  # teams: slots 0+1, slots 2+3
    worth = REWARD.kill_bonus + REWARD.kill_bonus_per_log_victim_score * math.log(1000.0 / env.config.start_score)
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)
    env.arena.score[0, 0] = 1000.0  # as big as its victims: no giant-kill bonus here

    for teammate_at, share, pack in (((500.0, 0.0), REWARD.team_kill_share, REWARD.pack_kill_multiplier),
                                     ((0.0, 3000.0), REWARD.distant_team_kill_share, REWARD.lone_kill_multiplier)):
        place_snake(env.arena, 0, 1, teammate_at, heading=0.0)
        events = quiet_events(env)
        kill(events, killer=0, victim=2)
        kills = env._kill_reward(events)[0]
        assert kills[0].item() == pytest.approx(worth * pack)  # a pack kill pays more, a lone one less
        assert kills[1].item() == pytest.approx(share * worth * pack)
        assert kills[3].item() == 0.0  # the victim's teammate gets nothing

    events = quiet_events(env)
    kill(events, killer=0, victim=1)
    friendly_cost = REWARD.friendly_fire_penalty + REWARD.friendly_fire_per_score * 1000.0  # grows with the victim
    assert env._kill_reward(events)[0, 0].item() == pytest.approx(-friendly_cost)
    best_possible_meal = 1000.0 * 0.5 * REWARD.corpse_food_per_score * REWARD.pack_kill_multiplier
    assert friendly_cost > best_possible_meal
    assert REWARD.friendly_fire_penalty > REWARD.death_base
    assert env._friendly_kills_by_learners(events).item() == 1


def test_teammates_in_range_raise_the_cohesion_potential():
    env = team_env()
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 1, (800.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 2, (0.0, 3000.0), heading=0.0)
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)
    potential = env._cohesion_potential()[0]
    assert potential[:2].tolist() == pytest.approx([REWARD.cohesion_reward] * 2)
    assert potential[2:4].tolist() == [0.0, 0.0]  # teammates 2 and 3 are 6000 apart


def test_teammates_are_marked_and_known_out_of_view():
    env = team_env()
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 1, (300.0, 0.0), heading=math.pi / 2)  # teammate, in view ahead
    place_snake(env.arena, 0, 2, (0.0, 300.0), heading=0.0)  # opponent, in view
    place_snake(env.arena, 0, 3, (0.0, -4000.0), heading=0.0)  # opponent, far out of view
    encoder = env.encoder
    grid, scalars = encoder.encode(env.snapshot(), torch.tensor([0, 2]))
    teammates = grid[0, 0, encoder.teammate_channel].float()
    assert teammates.sum() > 0  # slot 1 is drawn in slot 0's teammate channel
    assert grid[0, 1, encoder.teammate_channel].sum() == 0  # slot 2's teammate (slot 3) is out of view

    layout_start = scalars.shape[-1] - 12 - 3  # the teammate scalars, then the teammate-body ones
    first = scalars[0, 1, layout_start:layout_start + 6]
    assert first[0] == 1.0  # slot 2 knows of slot 3, far out of view
    views_away = 4000.0 / env.encoder.config.view_radius
    assert first[1].item() == pytest.approx(math.log1p(views_away) / math.log1p(TEAMMATE_FAR_VIEWS), abs=0.02)
    assert first[2].item() == pytest.approx(-1.0, abs=0.05)  # straight to its right (bearing -90 degrees)


def test_teammates_walls_are_no_trap_and_a_shared_trap_pays_the_whole_team():
    heads = [(0.0, 0.0), (300.0, 0.0), (-300.0, 0.0), (0.0, 3000.0)]
    halves = [None, ring(300.0, 0.0, 179.0), ring(300.0, 180.0, 359.0), None]
    opponents_trap = snapshot_of(heads, halves)
    opponents_trap.team = torch.tensor([[0, 1, 1, 2]])  # slots 1 and 2 are a team trapping slot 0
    measured = enclosure.measure(opponents_trap)
    assert measured.trap_level[0, 0].item() == pytest.approx(1.0)
    assert measured.team_shares[0, 0, 1].item() == pytest.approx(1.0, abs=0.01)  # each gets the team's credit
    assert measured.team_shares[0, 0, 2].item() == pytest.approx(1.0, abs=0.01)

    own_team = snapshot_of(heads, halves)
    own_team.team = torch.tensor([[0, 0, 0, 1]])  # the same walls, built by slot 0's own team
    assert enclosure.measure(own_team).blocked[0, 0].item() == 0.0


def test_training_runs_in_team_mode(tmp_path):
    from dataclasses import replace

    from slither_gym.train import PPOTrainer
    from test_training import tiny_config

    config = replace(tiny_config(), arena=replace(tiny_config().arena, snakes_per_world=5,
                                                  learner_snakes_per_world=2, team_size=2))
    trainer = PPOTrainer(config, tmp_path, torch.device("cpu"), compile=False)
    trainer.train()
    assert trainer.update == trainer.num_updates
    assert trainer.env.team_of_slot.tolist() == [[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]]  # one teamed world, one solo



def test_a_share_of_worlds_play_in_teams_and_the_rest_solo():
    from slither_gym.env import world_teams

    arena = small_arena_config(num_worlds=4, snakes_per_world=5, learner_snakes_per_world=4, team_size=2,
                               team_world_share=0.5)
    teams = world_teams(arena)
    assert teams[:2].tolist() == [[0, 0, 1, 1, 2]] * 2
    assert teams[2:].tolist() == [[0, 1, 2, 3, 4]] * 2
    assert (world_teams(small_arena_config(num_worlds=4, team_size=1)) == world_teams(
        small_arena_config(num_worlds=4, team_size=1, team_world_share=1.0))).all()  # no teams at size 1



def test_regrouping_pays_from_across_the_arena():
    env = team_env()
    place_snake(env.arena, 0, 2, (0.0, 3000.0), heading=0.0)
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    potentials = []
    for apart in (4000.0, 2000.0, 500.0):
        place_snake(env.arena, 0, 1, (apart, 0.0), heading=0.0)
        potentials.append(env._regroup_potential()[0, 0].item())
    assert potentials[0] < potentials[1] < potentials[2] < 0.0  # every step closer pays, from far out
    log_apart = lambda distance: math.log1p(distance / REWARD.regroup_scale) / math.log1p(
        REWARD.regroup_range / REWARD.regroup_scale)
    assert potentials[0] == pytest.approx(-REWARD.regroup_reward * log_apart(4000.0), rel=1e-4)
    # Log-scaled: halving the distance pays about the same far out as close in.
    assert potentials[1] - potentials[0] == pytest.approx(
        REWARD.regroup_reward * (log_apart(4000.0) - log_apart(2000.0)), rel=1e-4)
    assert REWARD.regroup_reward * (log_apart(4000.0) - log_apart(2000.0)) > 0.05
    assert env._regroup_potential()[0, 4].item() == 0.0  # the bot has no team to regroup with



def test_team_spacing_is_tallied_for_learners_with_teammates():
    env = team_env()
    env.team_tally.zero_()
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 1, (800.0, 0.0), heading=0.0)  # close teammates
    place_snake(env.arena, 0, 2, (0.0, 3000.0), heading=0.0)
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)  # 6000 apart
    env._record_team_spacing()
    teamed, distance, within = env.team_tally.tolist()
    assert teamed == 4 and distance == pytest.approx(800.0 * 2 + 6000.0 * 2) and within == 2


def test_pack_worlds_spawn_teammates_far_apart():
    from slither_gym.env import pack_worlds

    arena = small_arena_config(num_worlds=8, snakes_per_world=5, learner_snakes_per_world=4, team_size=2,
                               team_world_share=1.0, pack_world_share=0.5, arena_radius_range=(4000.0, 4000.0))
    assert pack_worlds(arena).tolist() == [True] * 4 + [False] * 4
    torch.manual_seed(0)
    env = SelfPlayArena(TrainConfig(arena=arena, observation=ObservationConfig(grid_size=16)))
    env.reset()
    apart = env._nearest_teammate_distance()[:, :4]
    pack, together = apart[:4].mean().item(), apart[4:].mean().item()
    assert pack > 1.4 * together  # packs start spread across the arena

    died = torch.zeros_like(env.arena.alive)
    died[:4, 0] = True  # slot 0 of every pack world dies and respawns away from its teammate
    env.arena.alive &= ~died
    env._start_new_lives(died)
    respawned = (env.arena.head_xy[:4, 0] - env.arena.head_xy[:4, 1]).norm(dim=-1)
    assert respawned.mean().item() > 3000.0



def test_straying_from_the_pack_costs_every_decision():
    env = team_env()
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 1, (2000.0, 0.0), heading=0.0)  # within isolation range of slot 0
    place_snake(env.arena, 0, 2, (0.0, 3000.0), heading=0.0)
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)  # slots 2 and 3 are 6000 apart
    assert env._isolated()[0, :4].tolist() == [0.0, 0.0, 1.0, 1.0]
    env.arena.alive[0, 3] = False
    assert env._isolated()[0, 2].item() == 0.0  # the last of a team isn't charged for being alone


def test_team_spirit_shares_each_teams_fortunes():
    env = team_env()  # teams: slots 0+1, slots 2+3, bot 4 alone
    reward = torch.tensor([[1.0, 0.0, 0.0, -1.0, 5.0]])
    blended = env._with_team_spirit(reward)[0]
    spirit = REWARD.team_spirit
    assert blended[0].item() == pytest.approx((1 - spirit) * 1.0 + spirit * 0.5)
    assert blended[1].item() == pytest.approx(spirit * 0.5)  # its teammate did well
    assert blended[3].item() == pytest.approx((1 - spirit) * -1.0 + spirit * -0.5)
    assert blended[4].item() == pytest.approx(5.0)  # alone: unchanged


def test_behemoths_spawn_only_in_pack_worlds_when_there_are_packs():
    arena = small_arena_config(num_worlds=8, snakes_per_world=5, learner_snakes_per_world=4, team_size=2,
                               team_world_share=1.0, pack_world_share=0.5, behemoths_per_world=1)
    env = SelfPlayArena(TrainConfig(arena=arena, observation=ObservationConfig(grid_size=16)))
    env.reset()
    low, _ = arena.behemoth_score_range
    assert (env.arena.score[:4, 4] >= low).all()  # pack worlds: the last bot is a behemoth
    assert (env.arena.score[4:, 4] < low).all()  # elsewhere, an ordinary bot

    solo = small_arena_config(num_worlds=4, behemoths_per_world=1)  # no pack worlds: behemoths everywhere
    solo_env = SelfPlayArena(TrainConfig(arena=solo, observation=ObservationConfig(grid_size=16)))
    solo_env.reset()
    assert (solo_env.arena.score[:, -1] >= low).all()


def test_corpse_food_pays_more_with_the_pack_close():
    env = team_env()
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 1, (500.0, 0.0), heading=0.0)  # slot 0's teammate, close
    place_snake(env.arena, 0, 2, (0.0, 3000.0), heading=0.0)
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)  # slot 2's teammate, far
    events = quiet_events(env)
    events.corpse_eaten[0, 0] = events.corpse_eaten[0, 2] = 1000.0
    without = quiet_events(env)
    gained = env._reward(events)[0] - env._reward(without)[0]
    base = REWARD.corpse_food_per_score * 1000.0
    assert gained[0].item() == pytest.approx(base * REWARD.pack_kill_multiplier)
    assert gained[2].item() == pytest.approx(base * REWARD.lone_kill_multiplier)



def test_eating_a_teammate_killed_by_a_teammate_costs_instead_of_paying():
    env = team_env()  # teams: slots 0+1, slots 2+3
    for slot, xy in ((0, (0.0, 0.0)), (1, (500.0, 0.0)), (2, (0.0, 3000.0)), (3, (0.0, -3000.0))):
        place_snake(env.arena, 0, slot, xy, heading=0.0)
    murder = quiet_events(env)
    kill(murder, killer=0, victim=1)  # slot 0 kills its teammate
    env._reward(murder)

    meal = quiet_events(env)
    meal.corpse_eaten[0, 0] = meal.corpse_eaten[0, 2] = 500.0
    meal.corpse_eaten_from = torch.zeros(1, 5, 5)
    meal.corpse_eaten_from[0, 0, 1] = 500.0  # slot 0 eats its murdered teammate
    meal.corpse_eaten_from[0, 2, 1] = 500.0  # an enemy eats it: fine for them
    gained = env._reward(meal)[0] - env._reward(quiet_events(env))[0]
    assert gained[0].item() == pytest.approx(-REWARD.murdered_teammate_food_cost * 500.0)
    assert gained[2].item() > 0.0


def test_corpse_food_remembers_whose_it_was():
    from slither_gym.sim import Arena

    arena = Arena(small_arena_config(num_worlds=1, snakes_per_world=3))
    arena.reset()
    died = torch.zeros_like(arena.alive)
    died[0, 1] = True
    body_xy, body_valid = arena.body_points()
    arena._turn_into_food(died, body_xy, body_valid)
    pellet = int((arena.food_alive & arena.food_from_corpse)[0].nonzero()[0])
    assert arena.food_owner[0, pellet].item() == 1
    arena.head_xy[0, 0] = arena.food_xy[0, pellet]
    arena.corpse_eaten = torch.zeros_like(arena.score)
    arena.corpse_eaten_from = torch.zeros(1, 3, 3)
    arena._eat_food()
    assert arena.corpse_eaten_from[0, 0, 1].item() == pytest.approx(arena.corpse_eaten[0, 0].item())
    assert arena.corpse_eaten_from[0, 0, 1].item() > 0



def test_the_nearest_teammate_body_is_sensed_precisely():
    from slither_gym.observation import TEAMMATE_BODY_FALLOFF, teammate_body_features, _ObserverPose

    env = team_env()
    place_snake(env.arena, 0, 0, (0.0, 0.0), heading=0.0)
    place_snake(env.arena, 0, 1, (0.0, 3000.0), heading=0.0)  # teammate, far
    place_snake(env.arena, 0, 2, (0.0, 200.0), heading=0.0)  # opponent, close: not a teammate
    place_snake(env.arena, 0, 3, (0.0, -3000.0), heading=0.0)
    snapshot = env.snapshot()
    observers = torch.tensor([0])
    pose = _ObserverPose.views_from_snapshot(snapshot, observers, env.encoder.config)[0]
    far = teammate_body_features(snapshot, observers, pose)[0, 0]
    assert 0.0 < far[0].item() < 0.01  # thousands of units away
    assert far[1].item() > 0.9  # to the left (positive bearing), where slot 1 lies

    place_snake(env.arena, 0, 1, (100.0, 0.0), heading=0.0)  # teammate right ahead, nearly touching
    near = teammate_body_features(env.snapshot(), observers, pose)[0, 0]
    assert near[0].item() > math.exp(-100.0 / TEAMMATE_BODY_FALLOFF)
    assert near[2].item() > 0.9  # straight ahead
