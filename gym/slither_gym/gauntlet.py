"""Rate checkpoints on a fixed yardstick, so progress compares within and across runs.

Scores logged during training depend on the opponent pool, which gets stronger as training
goes on, so they can fall while the policy improves. The gauntlet plays checkpoints under
fixed conditions instead:

    solo     each checkpoint alone among scripted bots. The numbers are absolute: they
             compare across gauntlet runs as long as the settings match.
    league   every checkpoint in the same worlds, plus bots. Elo ratings come from who
             killed whom (a Bradley-Terry fit), with the bots anchored at 1000.

Rates are per minute of snake life rather than per life: lives often outlast the gauntlet,
and per-life averages would only count the short ones. Minutes, not decisions, so
checkpoints that decide at different rates compare: the match ticks at the default rate,
and a checkpoint trained to decide less often keeps its last choice between decisions.

    uv run slither-gauntlet runs/a/checkpoints/update_000100.pt runs/b/checkpoints/latest.pt
    uv run slither-gauntlet --run runs/gpu-run-1 --every 200 --output gauntlet.json
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from slither_gym.checkpoint import load_policy
from slither_gym.config import ArenaConfig, ObservationConfig, TrainConfig
from slither_gym.env import SelfPlayArena, previous_action_features
from slither_gym.network import ActorCritic, Memory, forget
from slither_gym.observation import ObservationEncoder
from slither_gym.sim import DecisionEvents, Snapshot

BOT_ELO = 1000.0
MAX_LEAGUE_SNAKES = 12  # of 16 slots, so at least 4 bots remain as the rating anchor


@dataclass
class Contestant:
    name: str
    policy: ActorCritic
    observation: ObservationConfig
    substeps_per_decision: int = ArenaConfig.substeps_per_decision

    @classmethod
    def load(cls, path: Path, device: torch.device) -> "Contestant":
        policy, config = load_policy(path, device)
        return cls(_checkpoint_name(path), policy, config.observation, config.arena.substeps_per_decision)


@dataclass
class GauntletSettings:
    worlds: int = 32
    minutes: float = 10.0  # of game time per match
    solo_snakes: int = 4  # per world, for each checkpoint's solo match
    # Each checkpoint's snakes play in teams of this many (1 for solo), with team inputs and
    # rewards as in training; slots per checkpoint round down to whole teams.
    team_size: int = 1
    seed: int = 1
    deterministic: bool = False  # sampled actions are what training optimises
    compile: bool = False


@dataclass
class ContestantResult:
    name: str
    score_held: float  # mean score of its snakes over every decision: the headline number
    score_at_death: float
    kills_per_minute: float
    prey_score_per_minute: float  # total score of the snakes it killed: what a predator maximises
    deaths_per_minute: float
    friendly_kills_per_minute: float  # teammates killed: 0 means a team that never trips itself up
    elo: float


@dataclass
class MatchResult:
    contestants: list[ContestantResult]
    kills: list[list[float]]  # [killer][victim]; the last row and column are the bots


def play_match(contestants: list[Contestant], snakes_each: int, settings: GauntletSettings,
               device: torch.device) -> MatchResult:
    """Play `contestants` together, `snakes_each` slots per world each, the other slots bots."""
    torch.manual_seed(settings.seed)
    env = SelfPlayArena(_match_config(len(contestants) * snakes_each, settings), device, compile=settings.compile)
    tick_seconds = env.config.physics_dt * env.config.substeps_per_decision
    encoders = [
        ObservationEncoder(contestant.observation, env.config.boost_min_score, compile=settings.compile)
        for contestant in contestants
    ]
    periods = [_decision_period(contestant, env.config.substeps_per_decision) for contestant in contestants]
    slots = torch.arange(len(contestants) * snakes_each, device=device).view(len(contestants), snakes_each)
    tally = _Tally(len(contestants), snakes_each, env.config.snakes_per_world, device, env.team_of_slot)
    chosen: list[torch.Tensor] = [torch.empty(0)] * len(contestants)
    memories = [contestant.policy.initial_memory(settings.worlds * snakes_each, device) for contestant in contestants]

    env.reset()
    with torch.no_grad():
        for step in range(math.ceil(settings.minutes * 60.0 / tick_seconds)):
            snapshot = env.snapshot()
            deciding = [step % period == 0 for period in periods]
            for index, (contestant, encoder, contestant_slots) in enumerate(zip(contestants, encoders, slots)):
                if deciding[index]:
                    previous = env.chosen_actions[:, contestant_slots]
                    chosen[index], memories[index] = _choose_actions(
                        contestant, encoder, snapshot, contestant_slots, (previous, memories[index]),
                        settings.deterministic,
                    )
            tally.record_scores(snapshot.score, snapshot.alive)
            deciding_slots = torch.tensor(deciding, device=device).repeat_interleave(snakes_each)
            outcome = env.advance(torch.cat(chosen, dim=1), deciding_slots)
            for index, contestant_slots in enumerate(slots):
                memories[index] = forget(memories[index], outcome.events.died[:, contestant_slots].flatten())
            tally.record_events(outcome.events)
    return tally.result([contestant.name for contestant in contestants], tick_seconds)


def _decision_period(contestant: Contestant, tick_substeps: int) -> int:
    """How many match ticks pass between this contestant's decisions."""
    if contestant.substeps_per_decision % tick_substeps:
        raise ValueError(f"{contestant.name} decides every {contestant.substeps_per_decision} physics steps, "
                         f"not a multiple of the match's {tick_substeps}")
    return contestant.substeps_per_decision // tick_substeps


def run_gauntlet(contestants: list[Contestant], settings: GauntletSettings, device: torch.device,
                 solo: bool = True, league: bool = True) -> dict:
    report: dict = {"settings": asdict(settings)}
    if solo:
        report["solo"] = []
        for contestant in contestants:
            result = play_match([contestant], _whole_teams(settings.solo_snakes, settings.team_size), settings, device)
            report["solo"].append(asdict(result.contestants[0]))
            print_results(f"solo: {contestant.name}", result.contestants)
    if league and len(contestants) > 1:
        snakes_each = _whole_teams(MAX_LEAGUE_SNAKES // len(contestants), settings.team_size)
        if snakes_each > MAX_LEAGUE_SNAKES // len(contestants):
            raise ValueError(f"the league fits at most {MAX_LEAGUE_SNAKES // settings.team_size} teams of "
                             f"{settings.team_size}")
        result = play_match(contestants, snakes_each, settings, device)
        report["league"] = asdict(result)
        print_results("league", sorted(result.contestants, key=lambda entry: -entry.elo))
    return report


def _whole_teams(snakes: int, team_size: int) -> int:
    """`snakes` rounded down to whole teams, but at least one team."""
    return max(team_size, snakes // team_size * team_size)


def bradley_terry_elo(wins: torch.Tensor, anchor: int, prior: float = 0.5, iterations: int = 500) -> list[float]:
    """Elo ratings from a pairwise win matrix `wins[i, j]` (i beat j), `anchor` rated BOT_ELO.

    `prior` adds that many wins each way between every pair, so a player who never lost (or
    never met another) gets a finite rating instead of infinity.
    """
    players = wins.shape[0]
    off_diagonal = 1.0 - torch.eye(players, dtype=torch.float64)
    wins = (wins.double().cpu() + prior) * off_diagonal
    games = wins + wins.T
    strength = torch.ones(players, dtype=torch.float64)
    for _ in range(iterations):  # minorize-maximize updates (Hunter, 2004)
        strength = wins.sum(1) / (games / (strength[:, None] + strength[None, :])).sum(1)
        strength = strength / strength[anchor]
    return (BOT_ELO + 400.0 * torch.log10(strength)).tolist()


def print_results(title: str, results: list[ContestantResult]) -> None:
    width = max(len(result.name) for result in results)
    print(f"\n{title}")
    print(f"  {'checkpoint':<{width}}  {'score held':>10}  {'at death':>9}  {'kills/min':>9}  {'prey/min':>8}  "
          f"{'deaths/min':>10}  {'team kills/min':>14}  {'elo':>6}")
    for result in results:
        print(f"  {result.name:<{width}}  {result.score_held:10.0f}  {result.score_at_death:9.0f}  "
              f"{result.kills_per_minute:9.2f}  {result.prey_score_per_minute:8.0f}  {result.deaths_per_minute:10.2f}  "
              f"{result.friendly_kills_per_minute:14.2f}  "
              f"{result.elo:6.0f}", flush=True)


class _Tally:
    """Per-team sums on the GPU. Teams are the contestants in order, then the bots."""

    def __init__(self, contestants: int, snakes_each: int, snakes_per_world: int, device: torch.device,
                 game_teams: torch.Tensor):
        self.game_teams = game_teams  # (B, S) teams inside the game, which split contestants further
        self.teams = contestants + 1
        self.bots = contestants
        self.team_of_slot = torch.full((snakes_per_world,), self.bots, device=device)
        self.team_of_slot[: contestants * snakes_each] = torch.arange(contestants, device=device).repeat_interleave(
            snakes_each
        )
        zeros = lambda: torch.zeros(self.teams, device=device)
        self.snake_steps, self.score_sum = zeros(), zeros()
        self.deaths, self.score_at_death_sum, self.prey_score = zeros(), zeros(), zeros()
        self.friendly_kills = zeros()
        self.kills = torch.zeros(self.teams, self.teams, device=device)

    def record_scores(self, score: torch.Tensor, alive: torch.Tensor) -> None:
        self.snake_steps += self._per_team(alive.float())
        self.score_sum += self._per_team(score * alive)

    def record_events(self, events: DecisionEvents) -> None:
        died = events.died.float()
        self.deaths += self._per_team(died)
        self.score_at_death_sum += self._per_team(events.score_at_death * died)
        killed = (events.died & (events.killed_by >= 0)).float()
        killer_team = self.team_of_slot[events.killed_by.clamp_min(0)]
        pair = killer_team * self.teams + self.team_of_slot.expand_as(killer_team)
        self.kills += torch.bincount(pair.flatten(), killed.flatten(), self.teams**2).view(self.teams, self.teams)
        prey = (events.score_at_death * killed).flatten()
        self.prey_score += torch.bincount(killer_team.flatten(), prey, self.teams)
        same_game_team = self.game_teams.gather(1, events.killed_by.clamp_min(0)) == self.game_teams
        friendly = (killed.bool() & same_game_team).float()
        self.friendly_kills += torch.bincount(killer_team.flatten(), friendly.flatten(), self.teams)

    def _per_team(self, values: torch.Tensor) -> torch.Tensor:
        team = self.team_of_slot.expand_as(values)
        return torch.bincount(team.flatten(), values.flatten().float(), self.teams)

    def result(self, names: list[str], tick_seconds: float) -> MatchResult:
        elo = bradley_terry_elo(self.kills, anchor=self.bots)
        snake_steps = self.snake_steps.clamp_min(1.0)
        snake_minutes = snake_steps * tick_seconds / 60.0
        per_minute = lambda counts: (counts / snake_minutes).tolist()
        score_held = (self.score_sum / snake_steps).tolist()
        score_at_death = (self.score_at_death_sum / self.deaths.clamp_min(1.0)).tolist()
        kills, prey, deaths = per_minute(self.kills.sum(1)), per_minute(self.prey_score), per_minute(self.deaths)
        friendly = per_minute(self.friendly_kills)
        contestants = [
            ContestantResult(name, score_held[team], score_at_death[team], kills[team], prey[team], deaths[team],
                             friendly[team], elo[team])
            for team, name in enumerate(names)
        ]
        return MatchResult(contestants, self.kills.tolist())


def _choose_actions(contestant: Contestant, encoder: ObservationEncoder, snapshot: Snapshot,
                    slots: torch.Tensor, carried: tuple[torch.Tensor, Memory | None], deterministic: bool):
    """Actions for one contestant's slots; `carried` is their previous actions and memory."""
    previous, memory = carried
    grid, scalars = encoder.encode(snapshot, slots)
    if contestant.observation.previous_action:
        scalars = torch.cat((scalars, previous_action_features(previous)), dim=-1)
    worlds = grid.shape[0]
    device = grid.device
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        actions, _, _, memory = contestant.policy.act(grid.flatten(0, 1), scalars.flatten(0, 1), memory,
                                                      deterministic=deterministic)
    return actions.view(worlds, slots.numel(), 2), memory


def _match_config(policy_snakes: int, settings: GauntletSettings) -> TrainConfig:
    """Default game and arena rules, so results don't depend on how each checkpoint was trained."""
    config = TrainConfig()
    # No action delay or behemoths: the yardstick stays the same as for checkpoints trained before them.
    arena = replace(config.arena, num_worlds=settings.worlds, learner_snakes_per_world=policy_snakes,
                    opponent_snakes_per_world=0, action_delay_max=0, behemoths_per_world=0, team_size=settings.team_size,
                    team_world_share=1.0)
    return replace(config, arena=arena)


def _checkpoint_name(path: Path) -> str:
    if path.parent.name == "checkpoints":
        return f"{path.parent.parent.name}/{path.stem}"
    return path.stem


def checkpoints_in_run(run_dir: Path, every: int) -> list[Path]:
    """The run's update_*.pt checkpoints whose update is a multiple of `every`, plus the newest."""
    paths = sorted((run_dir / "checkpoints").glob("update_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no update_*.pt checkpoints in {run_dir / 'checkpoints'}")
    update = lambda path: int(path.stem.removeprefix("update_"))
    chosen = [path for path in paths if every <= 0 or update(path) % every == 0]
    return chosen if chosen and chosen[-1] == paths[-1] else chosen + [paths[-1]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--run", type=Path, help="add this run's checkpoints")
    parser.add_argument("--every", type=int, default=0, help="with --run: only updates that are multiples of this")
    parser.add_argument("--worlds", type=int, default=GauntletSettings.worlds)
    parser.add_argument("--minutes", type=float, default=GauntletSettings.minutes, help="game time per match")
    parser.add_argument("--team-size", type=int, default=GauntletSettings.team_size,
                        help="each checkpoint plays in teams of this many")
    parser.add_argument("--seed", type=int, default=GauntletSettings.seed)
    parser.add_argument("--deterministic", action="store_true", help="take the most likely action")
    parser.add_argument("--compile", action="store_true", help="compile the simulator (faster for long matches)")
    parser.add_argument("--no-solo", action="store_true")
    parser.add_argument("--no-league", action="store_true")
    parser.add_argument("--output", type=Path, help="also write the results as JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    paths = list(args.checkpoints) + (checkpoints_in_run(args.run, args.every) if args.run else [])
    if not paths:
        parser.error("give checkpoint paths and/or --run")
    device = torch.device(args.device)
    settings = GauntletSettings(worlds=args.worlds, minutes=args.minutes, seed=args.seed, team_size=args.team_size,
                                deterministic=args.deterministic, compile=args.compile)
    contestants = [Contestant.load(path, device) for path in paths]
    report = run_gauntlet(contestants, settings, device, solo=not args.no_solo, league=not args.no_league)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
