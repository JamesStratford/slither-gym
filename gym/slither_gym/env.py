"""Multi-agent self-play environment on top of the batched arena.

Every world's snake slots are split into three roles:
    learners   controlled by the policy being trained (these produce training data)
    opponents  controlled by a frozen past version of the policy
    bots       scripted heuristics

Actions are MultiDiscrete([NUM_TURNS, 2]): a heading offset relative to the snake's
current heading, and boost on/off. The snake turns toward that heading at its max turn
rate, like steering at the mouse cursor in the real client.
"""

import math
from dataclasses import dataclass, replace

import torch

from slither_gym import bots, enclosure
from slither_gym.config import ArenaConfig, ObservationConfig, TrainConfig
from slither_gym.observation import (
    ENCLOSURE_SCALARS, NUM_SCALARS, TEAMMATE_BODY_SCALARS, TEAMMATE_SCALARS, ObservationEncoder,
)
from slither_gym.sim import BORDER, Arena, DecisionEvents

TURN_OFFSETS = (-math.pi / 2, -math.pi / 4, -math.pi / 8, -math.pi / 16, 0.0,
                math.pi / 16, math.pi / 8, math.pi / 4, math.pi / 2)
NUM_TURNS = len(TURN_OFFSETS)
NUM_BOOST = 2
STRAIGHT_ACTION = TURN_OFFSETS.index(0.0)


PREVIOUS_ACTION_SIZE = NUM_TURNS + 1  # turn one-hot, boost
GIANT_RATIO = 5.0  # a kill counts as a giant kill when the victim was at least this much bigger


def scalar_layout(config: ObservationConfig) -> list[tuple[str, int]]:
    """(group, index) for each scalar input, in order: base, enclosure, teammates, previous action."""
    groups = [("base", NUM_SCALARS), ("enclosure", ENCLOSURE_SCALARS if config.enclosure else 0),
              ("teammates", TEAMMATE_SCALARS if config.teammates else 0),
              ("teammate bodies", TEAMMATE_BODY_SCALARS if config.teammate_bodies else 0),
              ("previous action", PREVIOUS_ACTION_SIZE if config.previous_action else 0)]
    return [(group, index) for group, size in groups for index in range(size)]


def scalar_count(config: ObservationConfig) -> int:
    return len(scalar_layout(config))


def previous_action_features(actions: torch.Tensor) -> torch.Tensor:
    """(..., 2) actions -> (..., PREVIOUS_ACTION_SIZE) floats: the turn one-hot, then boost."""
    turn = torch.nn.functional.one_hot(actions[..., 0], NUM_TURNS).float()
    return torch.cat((turn, actions[..., 1:].float()), dim=-1)


def straight_actions(*shape: int, device: torch.device | str) -> torch.Tensor:
    actions = torch.zeros(*shape, 2, dtype=torch.long, device=device)
    actions[..., 0] = STRAIGHT_ACTION
    return actions


def team_ids(learners: int, opponents: int, bots: int, team_size: int) -> list[int]:
    """Each slot's team: learners, then opponents, in teams of `team_size` consecutive slots
    (the last team of each may be smaller); every bot plays alone."""
    ids, next_team = [], 0
    for members in (learners, opponents):
        ids += [next_team + slot // team_size for slot in range(members)]
        next_team += -(-members // team_size)
    return ids + list(range(next_team, next_team + bots))


def world_teams(arena: ArenaConfig) -> torch.Tensor:
    """(B, S) team ids: the first `team_world_share` of worlds play in teams of `team_size`,
    the others solo."""
    learners, opponents, bots = (arena.learner_snakes_per_world, arena.opponent_snakes_per_world,
                                 arena.bot_snakes_per_world)
    solo = team_ids(learners, opponents, bots, team_size=1)
    teamed = team_ids(learners, opponents, bots, arena.team_size)
    team_worlds = _team_world_count(arena)
    return torch.tensor([teamed] * team_worlds + [solo] * (arena.num_worlds - team_worlds))


def pack_worlds(arena: ArenaConfig) -> torch.Tensor:
    """(B,) the first `pack_world_share` of the team worlds: there teammates spawn far apart."""
    packs = round(arena.pack_world_share * _team_world_count(arena))
    return torch.arange(arena.num_worlds) < packs


def _team_world_count(arena: ArenaConfig) -> int:
    return round(arena.team_world_share * arena.num_worlds) if arena.team_size > 1 else 0


@dataclass
class Observation:
    grid: torch.Tensor  # (B, So, C, G, G) uint8
    scalars: torch.Tensor  # (B, So, D)

    def slots(self, start: int, stop: int) -> "Observation":
        return Observation(self.grid[:, start:stop], self.scalars[:, start:stop])

    def flatten(self) -> "Observation":
        return Observation(self.grid.flatten(0, 1), self.scalars.flatten(0, 1))


@dataclass
class EpisodeStats:
    """Learner lives that ended this step: dense (B, learners) tensors, valid where `finished`."""

    finished: torch.Tensor
    final_score: torch.Tensor
    growth: torch.Tensor
    length: torch.Tensor
    kills: torch.Tensor
    prey_score: torch.Tensor  # total score of the snakes this life killed
    corpse_eaten: torch.Tensor  # value of dead snakes' food this life ate
    killed_by_role: torch.Tensor  # role index from ROLE_NAMES


@dataclass
class StepOutcome:
    reward: torch.Tensor  # (B, S)
    events: DecisionEvents  # every slot's deaths and kills, before respawning
    stats: EpisodeStats


BORDER_ROLE = 3
ROLE_NAMES = ("learner", "opponent", "bot", "border")


class SelfPlayArena:
    def __init__(self, config: TrainConfig, device: torch.device | str = "cpu", compile: bool = False):
        arena_config = config.arena
        if arena_config.bot_snakes_per_world < 0:
            raise ValueError("learner + opponent snakes exceed snakes_per_world")
        if arena_config.behemoths_per_world > arena_config.bot_snakes_per_world:
            raise ValueError("behemoths are bots: there aren't enough bot slots for them")
        self.config = arena_config
        self.reward_config = config.reward
        self.discount = config.ppo.gamma
        self.device = torch.device(device)
        self.arena = Arena(arena_config, config.game, self.device, compile=compile)
        if arena_config.behemoths_only_in_pack_worlds and pack_worlds(arena_config).any():
            self.arena.behemoth_worlds = pack_worlds(arena_config).to(self.device)
        self.encoder = ObservationEncoder(config.observation, arena_config.boost_min_score, compile=compile)

        learners, opponents = arena_config.learner_snakes_per_world, arena_config.opponent_snakes_per_world
        self.num_learners, self.num_opponents = learners, opponents
        self.policy_slots = torch.arange(learners + opponents, device=self.device)
        self.bot_slots = torch.arange(learners + opponents, arena_config.snakes_per_world, device=self.device)
        self.role_of_slot = torch.tensor(
            [0] * learners + [1] * opponents + [2] * arena_config.bot_snakes_per_world, device=self.device
        )
        self.team_of_slot = world_teams(arena_config).to(self.device)  # (B, S)
        self.is_pack_world = pack_worlds(arena_config).to(self.device)  # (B,)
        self.turn_offsets = torch.tensor(TURN_OFFSETS, device=self.device)
        self._bot_actions = torch.compile(bots.heuristic_actions) if compile else bots.heuristic_actions
        self._strategy_weights = torch.tensor(arena_config.bot_strategy_weights, device=self.device)
        self.bot_personality = bots.BotPersonality.sample(
            (arena_config.num_worlds, self.bot_slots.numel()), self._strategy_weights
        )

        shape = (arena_config.num_worlds, learners + opponents)
        self.previous_actions = straight_actions(*shape, device=self.device)  # applied, after sticky
        self.chosen_actions = straight_actions(*shape, device=self.device)  # what the policies chose
        self.held_target = torch.zeros(shape, device=self.device)
        self.held_boost = torch.zeros(shape, dtype=torch.bool, device=self.device)
        # Decided targets waiting to take effect: index d is the one decided d decisions ago.
        self.pending_target = torch.zeros(*shape, arena_config.action_delay_max + 1, device=self.device)
        self.pending_boost = torch.zeros_like(self.pending_target, dtype=torch.bool)
        self.action_delay = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.enclosure_potential = torch.zeros(arena_config.num_worlds, arena_config.snakes_per_world,
                                               device=self.device)
        self.shapes_enclosure = bool(config.reward.entrapped_penalty or config.reward.entrapping_reward
                                     or (config.reward.cohesion_reward and arena_config.team_size > 1))
        self.trap_tally = torch.zeros(3, device=self.device)  # learner-decisions: all, trapped, trapping
        self.friendly_kills = torch.zeros((), device=self.device)  # teammates killed by learners
        self.murdered = torch.zeros(arena_config.num_worlds, arena_config.snakes_per_world, dtype=torch.bool,
                                    device=self.device)  # each slot's last death was by a teammate
        self.giant_kills = torch.zeros((), device=self.device)  # snakes 5x their size killed by learners
        self.plays_in_teams = arena_config.team_size > 1
        self.team_tally = torch.zeros(3, device=self.device)  # teamed learner-decisions, distance sum, within
        self.life = torch.zeros(arena_config.num_worlds, arena_config.snakes_per_world, dtype=torch.long,
                                device=self.device)  # counts each slot's lives
        self.life_steps = torch.zeros(arena_config.num_worlds, arena_config.snakes_per_world, device=self.device)
        self.life_kills = torch.zeros_like(self.life_steps)
        self.life_prey_score = torch.zeros_like(self.life_steps)  # total score of the snakes killed
        self.life_corpse_eaten = torch.zeros_like(self.life_steps)
        self.spawn_score = torch.zeros_like(self.life_steps)

    @property
    def num_worlds(self) -> int:
        return self.config.num_worlds

    def reset(self) -> Observation:
        self.arena.reset()
        self._spread_packs()
        self.life_steps.zero_()
        self.life_kills.zero_()
        self.life_prey_score.zero_()
        self.life_corpse_eaten.zero_()
        self.spawn_score.copy_(self.arena.score)
        self.enclosure_potential.zero_()
        self._start_policy_lives(torch.ones_like(self.chosen_actions[..., 0], dtype=torch.bool))
        return self.observe()

    def observe(self) -> Observation:
        if self.policy_slots.numel() == 0:
            return self._empty_observation()
        grid, scalars = self.encoder.encode(self.snapshot(), self.policy_slots)
        if self.encoder.config.previous_action:
            scalars = torch.cat((scalars, previous_action_features(self.chosen_actions)), dim=-1)
        return Observation(grid, scalars)

    def _empty_observation(self) -> Observation:
        size = self.encoder.config.grid_size
        channels = self.encoder.num_channels
        grid = torch.zeros(self.num_worlds, 0, channels, size, size, dtype=torch.uint8, device=self.device)
        return Observation(grid, torch.zeros(self.num_worlds, 0, scalar_count(self.encoder.config), device=self.device))

    def step(self, policy_actions: torch.Tensor) -> tuple[Observation, torch.Tensor, torch.Tensor, EpisodeStats]:
        """Apply actions (B, learners + opponents, 2); return obs, reward (B, S), done (B, S), stats."""
        outcome = self.advance(policy_actions)
        return self.observe(), outcome.reward, outcome.events.died, outcome.stats

    def advance(self, policy_actions: torch.Tensor, deciding: torch.Tensor | None = None) -> "StepOutcome":
        """Like `step`, without encoding observations: for callers that encode their own.

        `deciding` (learners + opponents,) bool marks the slots that act this step; the others
        keep steering at the target they chose last, for policies that decide less often.
        """
        self.chosen_actions = policy_actions if deciding is None else torch.where(
            deciding[None, :, None], policy_actions, self.chosen_actions
        )
        policy_actions = self._apply_sticky_actions(policy_actions)
        target_heading, boost = self._targets_for_all_slots(policy_actions, deciding)
        events = self.arena.step(target_heading, boost)

        reward = self._reward(events)
        self.friendly_kills += self._friendly_kills_by_learners(events)
        self.giant_kills += self._giant_kills_by_learners(events)
        self.life_steps += 1
        self.life_kills += events.kills
        self.life_prey_score += self._credit_to_killers(events, events.score_at_death)
        self.life_corpse_eaten += events.corpse_eaten
        stats = self._finished_learner_lives(events)

        self._start_new_lives(events.died)
        if self.plays_in_teams:
            self._record_team_spacing()
        if self.shapes_enclosure:
            reward = reward + self._enclosure_shaping(events.died)
        return StepOutcome(self._with_team_spirit(reward), events, stats)

    def _enclosure_shaping(self, died: torch.Tensor) -> torch.Tensor:
        """Potential-based reward for encirclement: gamma * potential(now) - potential(before).

        Measured after respawning, so a new life's potential starts from where it spawned; a
        snake that died this decision ends its life at potential 0.
        """
        potential, trapped, trapping = self._enclosure_potential(enclosure.measure(self.snapshot()))
        potential = potential + self._cohesion_potential() + self._regroup_potential()
        shaping = self.discount * potential.masked_fill(died, 0.0) - self.enclosure_potential
        self.enclosure_potential = potential
        learners = slice(0, self.num_learners)
        self.trap_tally += torch.stack((
            torch.tensor(float(trapped[:, learners].numel()), device=self.device),
            trapped[:, learners].float().sum(), trapping[:, learners].float().sum(),
        ))
        return shaping

    def _enclosure_potential(self, measured: "enclosure.Enclosure"):
        """(B, S) potentials, and which snakes are trapped and which are trapping someone."""
        config = self.reward_config
        level = measured.trap_level  # (B, V)
        victim_size = 1.0 + 0.5 * self._log_size(self.arena.score)
        held = measured.team_shares * level[..., None]  # (B, V, J): J's team's part in trapping V
        holding = (held * victim_size[..., None]).sum(1)  # (B, J): size-weighted hold on all victims
        victims = ((held > 0) & (measured.team_shares >= enclosure.VICTIM_SHARE)).sum(1)
        bonus = 1.0 + config.entrapping_extra_victim * (victims - 1).clamp_min(0)
        potential = config.entrapping_reward * holding * bonus - config.entrapped_penalty * level
        return potential, level > 0, victims > 0

    def _apply_sticky_actions(self, actions: torch.Tensor) -> torch.Tensor:
        sticky = torch.rand(actions.shape[:2], device=self.device)
        sticky = sticky < self.config.sticky_action_prob
        actions = torch.where(sticky[..., None], self.previous_actions, actions)
        self.previous_actions = actions
        return actions

    def _targets_for_all_slots(self, policy_actions: torch.Tensor,
                               deciding: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        heading = self.arena.heading
        target = heading.clone()
        boost = torch.zeros_like(self.arena.alive)
        policy = self.policy_slots
        policy_target = heading[:, policy] + self.turn_offsets[policy_actions[..., 0]]
        policy_boost = policy_actions[..., 1] == 1
        if deciding is not None:
            policy_target = torch.where(deciding, policy_target, self.held_target)
            policy_boost = torch.where(deciding, policy_boost, self.held_boost)
        self.held_target, self.held_boost = policy_target, policy_boost
        policy_target, policy_boost = self._delayed(policy_target, policy_boost)
        target[:, policy] = policy_target
        boost[:, policy] = policy_boost
        if self.bot_slots.numel():
            bot_target, bot_boost, self.bot_personality = self._bot_actions(
                self.arena.snapshot(), self.bot_slots, self.bot_personality
            )
            target[:, self.bot_slots] = bot_target
            boost[:, self.bot_slots] = bot_boost
        return target, boost

    def _delayed(self, target: torch.Tensor, boost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Queue this decision's targets and return the ones whose delay is up."""
        self.pending_target = torch.cat((target[..., None], self.pending_target[..., :-1]), dim=-1)
        self.pending_boost = torch.cat((boost[..., None], self.pending_boost[..., :-1]), dim=-1)
        delay = self.action_delay[..., None]
        return self.pending_target.gather(-1, delay).squeeze(-1), self.pending_boost.gather(-1, delay).squeeze(-1)

    def _keep_apart(self) -> torch.Tensor | None:
        """(B, S, S) in pack worlds, each slot's teammates, whom it spawns far from."""
        if not self.is_pack_world.any():
            return None
        return self._teammates() & self.is_pack_world[:, None, None]

    def _spread_packs(self) -> None:
        """Re-place pack worlds' snakes one slot at a time, each as far from the teammates already
        placed as it can get: spawning all at once, none would see the others to keep away from."""
        keep_apart = self._keep_apart()
        if keep_apart is None:
            return
        for slot in range(self.config.snakes_per_world):
            mask = torch.zeros_like(self.arena.alive)
            mask[:, slot] = self.is_pack_world
            self.arena.alive &= ~mask
            self.arena.respawn(mask, keep_apart)

    def snapshot(self):
        """The arena's snapshot, with each slot's team."""
        snapshot = self.arena.snapshot()
        return replace(snapshot, team=self.team_of_slot)

    def _reward(self, events: DecisionEvents) -> torch.Tensor:
        config = self.reward_config
        final_score = torch.where(events.died, events.score_at_death, self.arena.score)
        reward = config.growth_per_score * events.score_gain
        reward += config.growth_per_log_score * (
            torch.log(final_score.clamp_min(1.0)) - torch.log((final_score - events.score_gain).clamp_min(1.0))
        )
        reward += self._kill_reward(events)
        self.murdered = torch.where(events.died, self._friendly(events), self.murdered)
        pack = self._pack_factor()
        tainted = self._murdered_teammate_food(events)
        reward += config.corpse_food_per_score * (events.corpse_eaten - tainted) * pack
        reward -= config.murdered_teammate_food_cost * tainted
        reward += config.alive_bonus * ~events.died
        reward -= config.isolation_cost * self._isolated()
        death_penalty = config.death_base + config.death_per_log_score * self._log_size(events.score_at_death)
        return reward - death_penalty * events.died

    def _murdered_teammate_food(self, events: DecisionEvents) -> torch.Tensor:
        """(B, S) corpse food each snake ate from teammates whose last death was at a teammate's hands."""
        if events.corpse_eaten_from is None:
            return torch.zeros_like(events.corpse_eaten)
        tainted_source = self._teammates() & self.murdered[:, None, :]
        return (events.corpse_eaten_from * tainted_source).sum(-1)

    def _pack_factor(self) -> torch.Tensor:
        """(B, S) how much each snake's kills and corpse food are worth: more with a teammate close,
        less alone, unchanged for snakes with no living teammate (solo worlds, or the last of a team)."""
        config = self.reward_config
        has_teammate = self._living_teammates().any(-1)
        packed = self._teammates_within(config.pack_radius).any(-1)
        factor = torch.where(packed, config.pack_kill_multiplier, config.lone_kill_multiplier)
        return torch.where(has_teammate, factor, torch.ones_like(factor))

    def _isolated(self) -> torch.Tensor:
        """(B, S) living snakes with a living teammate but none within `isolation_radius`."""
        near = self._teammates_within(self.reward_config.isolation_radius).any(-1)
        return (self.arena.alive & self._living_teammates().any(-1) & ~near).float()

    def _living_teammates(self) -> torch.Tensor:
        """(B, S, S) each slot's living teammates."""
        return self._teammates() & self.arena.alive[:, None, :]

    def _with_team_spirit(self, reward: torch.Tensor) -> torch.Tensor:
        """Blend each snake's reward with its team's mean: (1 - spirit) own + spirit team mean."""
        spirit = self.reward_config.team_spirit
        if not spirit:
            return reward
        teams = self.team_of_slot.shape[1]
        total = torch.zeros(self.num_worlds, teams, device=self.device).scatter_add_(1, self.team_of_slot, reward)
        members = torch.zeros_like(total).scatter_add_(1, self.team_of_slot, torch.ones_like(reward))
        team_mean = (total / members.clamp_min(1.0)).gather(1, self.team_of_slot)
        return (1.0 - spirit) * reward + spirit * team_mean

    def _size_upset(self, events: DecisionEvents) -> torch.Tensor:
        """(B, S) for each killed snake, ln(its score / its killer's score) when it was the bigger."""
        killer_score = self.arena.score.gather(1, events.killed_by.clamp_min(0)).clamp_min(self.config.start_score)
        upset = torch.log(events.score_at_death.clamp_min(1.0) / killer_score).clamp_min(0.0)
        return upset * (events.died & (events.killed_by >= 0))

    def _giant_kills_by_learners(self, events: DecisionEvents) -> torch.Tensor:
        """Kills by learners of snakes at least GIANT_RATIO times their size."""
        giant = self._size_upset(events) >= math.log(GIANT_RATIO)
        return (giant & (events.killed_by < self.num_learners)).sum()

    def _friendly(self, events: DecisionEvents) -> torch.Tensor:
        """(B, S) snakes that died to a teammate this decision."""
        killer_team = self.team_of_slot.gather(1, events.killed_by.clamp_min(0))
        return events.died & (events.killed_by >= 0) & (killer_team == self.team_of_slot)

    def _friendly_kills_by_learners(self, events: DecisionEvents) -> torch.Tensor:
        return (self._friendly(events) & (events.killed_by < self.num_learners)).sum()

    def _kill_reward(self, events: DecisionEvents) -> torch.Tensor:
        """Kill bonuses for killers, a share of them for the killers' teammates, and a penalty
        instead of a bonus for killing a teammate."""
        config = self.reward_config
        friendly = self._friendly(events)
        worth = config.kill_bonus + config.kill_bonus_per_log_victim_score * self._log_size(events.score_at_death)
        worth = worth + config.giant_kill_bonus * self._size_upset(events)
        earned = self._credit_to_killers(events, worth * ~friendly) * self._pack_factor()  # by killer
        near = self._teammates_within(config.assist_radius).float()  # (B, M, K): M near teammate K
        teammates = self._teammates().float()
        assisted = torch.einsum("bmk,bk->bm", near, earned)  # kills by teammates this snake was near
        distant = torch.einsum("bmk,bk->bm", teammates - near, earned)
        friendly_cost = config.friendly_fire_penalty + config.friendly_fire_per_score * events.score_at_death
        friendly_kills = self._credit_to_killers(events, friendly * friendly_cost)
        return earned + config.team_kill_share * assisted + config.distant_team_kill_share * distant - friendly_kills

    def _teammates(self) -> torch.Tensor:
        """(B, S, S) whether two different slots are on the same team."""
        same = self.team_of_slot[:, :, None] == self.team_of_slot[:, None, :]
        return same & ~torch.eye(same.shape[1], dtype=torch.bool, device=self.device)

    def _teammates_within(self, radius: float) -> torch.Tensor:
        """(B, S, S) living teammates whose heads are within `radius` of each other."""
        heads = self.arena.head_xy
        close = ((heads[:, :, None] - heads[:, None, :]) ** 2).sum(-1) < radius**2
        alive = self.arena.alive
        return self._teammates() & close & alive[:, :, None] & alive[:, None, :]

    def _regroup_potential(self) -> torch.Tensor:
        """(B, S) from -`regroup_reward` (nearest living teammate `regroup_range` away or more) up to 0
        (alongside it), log-scaled, for snakes with a living teammate: the pull that brings a team
        together."""
        config = self.reward_config
        if not config.regroup_reward:
            return torch.zeros_like(self.enclosure_potential)
        nearest = self._nearest_teammate_distance()
        scale = config.regroup_scale
        apart = (torch.log1p(nearest / scale) / math.log1p(config.regroup_range / scale)).clamp(max=1.0)
        return torch.where(nearest.isfinite(), -config.regroup_reward * apart, torch.zeros_like(apart))

    def _nearest_teammate_distance(self) -> torch.Tensor:
        """(B, S) distance to the nearest living teammate's head; inf without one."""
        heads = self.arena.head_xy
        distance = ((heads[:, :, None] - heads[:, None, :]) ** 2).sum(-1).sqrt()
        alive = self.arena.alive
        teammates = self._teammates() & alive[:, :, None] & alive[:, None, :]
        return distance.masked_fill(~teammates, float("inf")).amin(-1)

    def _record_team_spacing(self) -> None:
        """Tally, over learners that have a living teammate, how far the nearest one is and
        whether it's within cohesion range: whether teams are actually coming together."""
        nearest = self._nearest_teammate_distance()[:, : self.num_learners]
        teamed = nearest.isfinite()
        within = teamed & (nearest < self.reward_config.cohesion_radius)
        self.team_tally += torch.stack((teamed.float().sum(), nearest.masked_fill(~teamed, 0.0).sum(),
                                        within.float().sum()))

    def _cohesion_potential(self) -> torch.Tensor:
        """(B, S) `cohesion_reward` per teammate in range: a team that hunts close scores higher."""
        config = self.reward_config
        return config.cohesion_reward * self._teammates_within(config.cohesion_radius).float().sum(-1)

    def _log_size(self, score: torch.Tensor) -> torch.Tensor:
        """ln(score / start score), 0 for snakes at or below the starting size."""
        start = self.config.start_score
        return torch.log(score.clamp_min(start) / start)

    @staticmethod
    def _credit_to_killers(events: DecisionEvents, victim_values: torch.Tensor) -> torch.Tensor:
        """Sum `victim_values` (B, S) of each killed snake into its killer's slot."""
        killed = events.died & (events.killed_by >= 0)
        credit = torch.zeros_like(victim_values)
        return credit.scatter_add_(1, events.killed_by.clamp_min(0), victim_values * killed)

    def _finished_learner_lives(self, events: DecisionEvents) -> EpisodeStats:
        learners = slice(0, self.num_learners)
        killer_role = self.role_of_slot[events.killed_by.clamp_min(0)]
        killer_role = torch.where(events.killed_by == BORDER, BORDER_ROLE, killer_role)

        def pick(values: torch.Tensor) -> torch.Tensor:
            # Copy: life counters are reset in place when the snake respawns.
            return values[:, learners].clone()

        return EpisodeStats(
            finished=pick(events.died),
            final_score=pick(events.score_at_death),
            growth=pick(events.score_at_death - self.spawn_score),
            length=pick(self.life_steps),
            kills=pick(self.life_kills),
            prey_score=pick(self.life_prey_score),
            corpse_eaten=pick(self.life_corpse_eaten),
            killed_by_role=pick(killer_role),
        )

    def _start_policy_lives(self, starting: torch.Tensor) -> None:
        """Clear what policy snakes `starting` (B, learners + opponents) carried from a past life."""
        straight = straight_actions(*starting.shape, device=self.device)
        self.previous_actions = torch.where(starting[..., None], straight, self.previous_actions)
        self.chosen_actions = torch.where(starting[..., None], straight, self.chosen_actions)
        heading = self.arena.heading[:, self.policy_slots]
        self.held_target = torch.where(starting, heading, self.held_target)
        self.held_boost = self.held_boost & ~starting
        self.pending_target = torch.where(starting[..., None], heading[..., None], self.pending_target)
        self.pending_boost = self.pending_boost & ~starting[..., None]
        new_delay = torch.randint_like(self.action_delay, 0, self.config.action_delay_max + 1)
        self.action_delay = torch.where(starting, new_delay, self.action_delay)

    def _start_new_lives(self, died: torch.Tensor) -> None:
        self.arena.respawn(died, self._keep_apart())
        self.life += died.long()
        self.life_steps.masked_fill_(died, 0)
        self.life_kills.masked_fill_(died, 0)
        self.life_prey_score.masked_fill_(died, 0)
        self.life_corpse_eaten.masked_fill_(died, 0)
        self.spawn_score = torch.where(died, self.arena.score, self.spawn_score)
        self._start_policy_lives(died[:, : self.policy_slots.numel()])
        bot_died = died[:, self.policy_slots.numel():]
        self.bot_personality = self.bot_personality.resampled_where(bot_died, self._strategy_weights)
