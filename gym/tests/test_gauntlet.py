import math
from dataclasses import replace

import pytest
import torch

from slither_gym.checkpoint import build_policy, config_from_dict, config_to_dict
from slither_gym.config import ObservationConfig, TrainConfig
from slither_gym.gauntlet import (
    BOT_ELO, Contestant, GauntletSettings, bradley_terry_elo, checkpoints_in_run, play_match, run_gauntlet,
)

TINY = GauntletSettings(worlds=2, minutes=0.05, solo_snakes=2)


def contestant(name: str, fine_view_radius: float) -> Contestant:
    observation = ObservationConfig(grid_size=32, fine_view_radius=fine_view_radius)
    return Contestant(name, build_policy(TrainConfig(observation=observation)).eval(), observation)


def test_elo_ranks_the_player_who_wins_more_and_anchors_the_bots():
    wins = torch.tensor([[0.0, 90.0], [10.0, 0.0]])  # player 0 beat player 1 nine times as often
    strong, bots = bradley_terry_elo(wins, anchor=1)
    assert bots == pytest.approx(BOT_ELO)
    # Bradley-Terry: P(win) = 1 / (1 + 10^(-diff/400)); the prior pulls the 9:1 ratio in a little.
    assert strong - bots == pytest.approx(400 * math.log10(90.5 / 10.5), rel=1e-3)


def test_elo_is_equal_for_even_records_and_finite_without_losses():
    even = bradley_terry_elo(torch.tensor([[0.0, 5.0], [5.0, 0.0]]), anchor=1)
    assert even[0] == pytest.approx(even[1])
    unbeaten = bradley_terry_elo(torch.tensor([[0.0, 20.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), anchor=2)
    assert all(math.isfinite(rating) for rating in unbeaten)
    assert unbeaten[0] > unbeaten[2] > unbeaten[1]


def test_league_mixes_checkpoints_with_different_observations():
    contestants = [contestant("two-view", 300.0), contestant("legacy", 0.0)]
    result = play_match(contestants, snakes_each=2, settings=TINY, device=torch.device("cpu"))
    assert [entry.name for entry in result.contestants] == ["two-view", "legacy"]
    assert len(result.kills) == 3  # two contestants and the bots
    for entry in result.contestants:
        assert entry.score_held > 0
        assert math.isfinite(entry.elo)


def test_league_mixes_checkpoints_that_decide_at_different_rates():
    slow = replace(contestant("slow", 300.0), substeps_per_decision=4)
    result = play_match([contestant("fast", 300.0), slow], snakes_each=2, settings=TINY, device=torch.device("cpu"))
    assert [entry.name for entry in result.contestants] == ["fast", "slow"]


def test_a_decision_rate_the_match_cannot_tick_at_is_refused():
    odd = replace(contestant("odd", 300.0), substeps_per_decision=3)
    with pytest.raises(ValueError, match="multiple"):
        play_match([odd], snakes_each=2, settings=TINY, device=torch.device("cpu"))


def test_run_gauntlet_reports_solo_and_league():
    report = run_gauntlet([contestant("a", 300.0), contestant("b", 300.0)], TINY, torch.device("cpu"))
    assert [entry["name"] for entry in report["solo"]] == ["a", "b"]
    assert {entry["name"] for entry in report["league"]["contestants"]} == {"a", "b"}


def test_checkpoints_in_run_picks_multiples_and_the_newest(tmp_path):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for update in (100, 200, 300, 400, 450):
        (folder / f"update_{update:06d}.pt").touch()
    chosen = checkpoints_in_run(tmp_path, every=200)
    assert [path.stem for path in chosen] == ["update_000200", "update_000400", "update_000450"]


def test_checkpoints_from_before_the_fine_view_load_with_it_disabled():
    saved = config_to_dict(TrainConfig())
    del saved["observation"]["fine_view_radius"]
    assert config_from_dict(saved).observation.fine_view_radius == 0.0
    assert config_from_dict(config_to_dict(TrainConfig())) == TrainConfig()


def test_team_matches_report_friendly_kills_and_keep_teams_inside_one_checkpoint():
    team_settings = replace(TINY, team_size=2)
    report = run_gauntlet([contestant("a", 300.0), contestant("b", 300.0)], team_settings, torch.device("cpu"))
    for entry in report["solo"] + report["league"]["contestants"]:
        assert entry["friendly_kills_per_minute"] >= 0.0
    from slither_gym.gauntlet import _match_config, _whole_teams
    assert _whole_teams(4, 3) == 3 and _whole_teams(2, 3) == 3 and _whole_teams(6, 2) == 6
    config = _match_config(4, team_settings)
    assert config.arena.team_size == 2 and config.arena.team_world_share == 1.0
