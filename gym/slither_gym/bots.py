"""Scripted opponents with different play styles.

Each bot gets a personality when it spawns: a strategy plus randomised caution and
boldness, so the learner faces varied behaviour instead of one script. Every strategy is
evaluated for every bot in one batched pass, and each bot's own strategy picks the result.

Strategies:
    forager    eats the best nearby food, dodges bodies ahead
    cautious   forager that looks further ahead, keeps away from bigger heads, never boosts
    scavenger  goes for high-value food (death remains), boosting to get there first
    hunter     cuts in front of a nearby snake of similar or smaller size, boosting in
    encircler  a big snake that circles a smaller one to trap it
    wanderer   drifts randomly with occasional boosts: unpredictable traffic

All of them steer away from the arena border and (except when cornered) from bodies ahead.
"""

import math
from dataclasses import dataclass
from enum import IntEnum

import torch

from slither_gym.sim import Snapshot


class Strategy(IntEnum):
    FORAGER = 0
    CAUTIOUS = 1
    SCAVENGER = 2
    HUNTER = 3
    ENCIRCLER = 4
    WANDERER = 5


STRATEGY_NAMES = tuple(strategy.name.lower() for strategy in Strategy)

FOOD_SEARCH_RADIUS = 800.0
SCAVENGER_SEARCH_RADIUS = 1400.0
DANGER_LOOKAHEAD = 160.0
BIG_HEAD_KEEP_AWAY = 350.0
BORDER_MARGIN_FRACTION = 0.85
HUNT_RADIUS = 900.0
ENCIRCLE_RADIUS = 1200.0
ENCIRCLER_MIN_SCORE = 300.0


@dataclass
class BotPersonality:
    strategy: torch.Tensor  # (B, Sb) long
    caution: torch.Tensor  # (B, Sb) multiplies how far ahead danger is checked
    boldness: torch.Tensor  # (B, Sb) chance per decision of taking a boost opportunity
    orbit_direction: torch.Tensor  # (B, Sb) +1 / -1, which way an encircler circles
    wander_offset: torch.Tensor  # (B, Sb) wanderer's drifting heading offset

    @classmethod
    def sample(cls, shape: tuple[int, int], strategy_weights: torch.Tensor) -> "BotPersonality":
        """`strategy_weights` is a (len(Strategy),) tensor on the target device."""
        device = strategy_weights.device
        strategy = torch.multinomial(strategy_weights, shape[0] * shape[1], replacement=True).view(shape)
        return cls(
            strategy=strategy,
            caution=0.7 + 0.9 * torch.rand(shape, device=device),
            boldness=torch.rand(shape, device=device),
            orbit_direction=torch.where(torch.rand(shape, device=device) < 0.5, -1.0, 1.0),
            wander_offset=torch.zeros(shape, device=device),
        )

    def resampled_where(self, mask: torch.Tensor, strategy_weights: torch.Tensor) -> "BotPersonality":
        fresh = BotPersonality.sample(tuple(mask.shape), strategy_weights)
        pick = lambda new, old: torch.where(mask, new, old)
        return BotPersonality(
            strategy=pick(fresh.strategy, self.strategy),
            caution=pick(fresh.caution, self.caution),
            boldness=pick(fresh.boldness, self.boldness),
            orbit_direction=pick(fresh.orbit_direction, self.orbit_direction),
            wander_offset=pick(fresh.wander_offset, self.wander_offset),
        )


@dataclass
class _BotView:
    """The bots' own state, gathered once."""

    slots: torch.Tensor
    head_xy: torch.Tensor  # (B, Sb, 2)
    heading: torch.Tensor
    direction: torch.Tensor  # (B, Sb, 2)
    radius: torch.Tensor
    score: torch.Tensor


def heuristic_actions(snapshot: Snapshot, bots: torch.Tensor, personality: BotPersonality):
    """Return (target_heading, boost, updated personality) for snake slots `bots`."""
    heading = snapshot.heading[:, bots]
    me = _BotView(
        slots=bots, head_xy=snapshot.head_xy[:, bots], heading=heading,
        direction=torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1),
        radius=snapshot.radius[:, bots], score=snapshot.score[:, bots],
    )
    strategy = personality.strategy
    is_strategy = lambda kind: strategy == int(kind)
    eager = torch.rand_like(heading) < personality.boldness

    food_heading, food_value, food_distance = _best_food(snapshot, me, value_power=1.0, search=FOOD_SEARCH_RADIUS)
    feast_heading, feast_value, feast_distance = _best_food(
        snapshot, me, value_power=2.0, search=SCAVENGER_SEARCH_RADIUS
    )
    hunt_found, hunt_heading, hunt_distance = _hunt(snapshot, me)
    circle_found, circle_heading = _encircle(snapshot, me, personality.orbit_direction)
    wander_offset = (personality.wander_offset + 0.3 * torch.randn_like(heading)).clamp(-1.2, 1.2)
    wander_heading = heading + wander_offset

    target = food_heading
    target = torch.where(is_strategy(Strategy.SCAVENGER), feast_heading, target)
    target = torch.where(is_strategy(Strategy.HUNTER) & hunt_found, hunt_heading, target)
    target = torch.where(is_strategy(Strategy.ENCIRCLER) & circle_found, circle_heading, target)
    target = torch.where(is_strategy(Strategy.WANDERER), wander_heading, target)

    boost = (
        (is_strategy(Strategy.FORAGER) & (food_value > 4.0) & (food_distance < 500.0))
        | (is_strategy(Strategy.SCAVENGER) & (feast_value > 3.0) & (feast_distance < 700.0))
        | (is_strategy(Strategy.HUNTER) & hunt_found & (hunt_distance < 600.0))
        | (is_strategy(Strategy.WANDERER) & (torch.rand_like(heading) < 0.05))
    ) & eager

    caution = personality.caution * torch.where(is_strategy(Strategy.CAUTIOUS), 1.6, 1.0)
    danger, dodge_heading = _danger_ahead(snapshot, me, caution)
    big_head_near, away_heading = _bigger_head_nearby(snapshot, me)
    keep_away = is_strategy(Strategy.CAUTIOUS) & big_head_near
    near_border, center_heading = _border_escape(snapshot, me)

    target = torch.where(keep_away, away_heading, target)
    target = torch.where(danger, dodge_heading, target)
    target = torch.where(near_border, center_heading, target)
    boost = boost & ~danger & ~near_border & ~is_strategy(Strategy.CAUTIOUS)

    updated = BotPersonality(
        strategy=personality.strategy, caution=personality.caution, boldness=personality.boldness,
        orbit_direction=personality.orbit_direction, wander_offset=wander_offset,
    )
    return target, boost, updated


def _heading_to(vector: torch.Tensor) -> torch.Tensor:
    return torch.atan2(vector[..., 1], vector[..., 0])


def _best_food(snapshot: Snapshot, me: _BotView, value_power: float, search: float):
    relative = snapshot.food_xy[:, None] - me.head_xy[:, :, None]  # (B, Sb, F, 2)
    distance = relative.norm(dim=-1).clamp_min(1.0)
    alignment = (relative * me.direction[:, :, None]).sum(-1) / distance
    value = snapshot.food_value[:, None].expand_as(distance)
    attraction = value**value_power / (distance + 50.0) * (0.2 + 0.5 * (1.0 + alignment))
    usable = snapshot.food_alive[:, None] & (distance < search)
    attraction = attraction.masked_fill(~usable, -1.0)
    best = attraction.argmax(dim=-1, keepdim=True)
    has_food = torch.gather(usable, 2, best).squeeze(2)
    best_relative = torch.gather(relative, 2, best[..., None].expand(-1, -1, -1, 2)).squeeze(2)
    food_heading = torch.where(has_food, _heading_to(best_relative), me.heading)
    food_value = torch.where(has_food, torch.gather(value, 2, best).squeeze(2), 0.0)
    return food_heading, food_value, torch.gather(distance, 2, best).squeeze(2)


def _other_heads(snapshot: Snapshot, me: _BotView):
    """Relative head positions (B, Sb, S, 2), distances, and a mask of live non-self snakes."""
    relative = snapshot.head_xy[:, None] - me.head_xy[:, :, None]
    distance = relative.norm(dim=-1)
    snakes = snapshot.head_xy.shape[1]
    others = (me.slots[:, None] != torch.arange(snakes, device=me.slots.device)[None, :])[None]
    return relative, distance, others & snapshot.alive[:, None]


def _nearest(candidates: torch.Tensor, distance: torch.Tensor):
    masked = distance.masked_fill(~candidates, float("inf"))
    nearest = masked.argmin(dim=-1, keepdim=True)
    return candidates.any(dim=-1), nearest, torch.gather(masked, 2, nearest).squeeze(2)


def _hunt(snapshot: Snapshot, me: _BotView):
    """Aim ahead of the nearest snake that isn't much bigger, to cut across its path."""
    relative, distance, others = _other_heads(snapshot, me)
    prey_size_ok = snapshot.score[:, None] < 1.5 * me.score[..., None]
    found, nearest, nearest_distance = _nearest(others & prey_size_ok & (distance < HUNT_RADIUS), distance)

    target_xy = torch.gather(snapshot.head_xy[:, None].expand_as(relative), 2, nearest[..., None].expand(-1, -1, 1, 2)).squeeze(2)
    target_heading = torch.gather(snapshot.heading[:, None].expand_as(distance), 2, nearest).squeeze(2)
    target_radius = torch.gather(snapshot.radius[:, None].expand_as(distance), 2, nearest).squeeze(2)
    lead = 120.0 + 3.0 * target_radius + 0.3 * nearest_distance.clamp(max=HUNT_RADIUS)
    target_direction = torch.stack((torch.cos(target_heading), torch.sin(target_heading)), dim=-1)
    intercept = target_xy + target_direction * lead[..., None]
    return found, _heading_to(intercept - me.head_xy), nearest_distance


def _encircle(snapshot: Snapshot, me: _BotView, orbit_direction: torch.Tensor):
    """Big bots circle a much smaller snake, tightening the loop."""
    relative, distance, others = _other_heads(snapshot, me)
    small_prey = snapshot.score[:, None] < 0.5 * me.score[..., None]
    big_enough = (me.score > ENCIRCLER_MIN_SCORE)[..., None]
    found, nearest, nearest_distance = _nearest(others & small_prey & big_enough & (distance < ENCIRCLE_RADIUS), distance)

    target_xy = torch.gather(snapshot.head_xy[:, None].expand_as(relative), 2, nearest[..., None].expand(-1, -1, 1, 2)).squeeze(2)
    from_target = me.head_xy - target_xy
    orbit_radius = torch.maximum(4.0 * me.radius + 80.0, 0.85 * nearest_distance.clamp(max=ENCIRCLE_RADIUS))
    orbit_angle = _heading_to(from_target) + orbit_direction * 0.6
    waypoint = target_xy + orbit_radius[..., None] * torch.stack((torch.cos(orbit_angle), torch.sin(orbit_angle)), dim=-1)
    return found, _heading_to(waypoint - me.head_xy)


def _danger_ahead(snapshot: Snapshot, me: _BotView, caution: torch.Tensor):
    """Bodies, heads, and where heads will be shortly, inside a corridor ahead of the bot."""
    worlds, snakes, _, _ = snapshot.body_xy.shape
    stride = 2
    body = snapshot.body_xy[:, :, ::stride]
    head_direction = torch.stack((torch.cos(snapshot.heading), torch.sin(snapshot.heading)), dim=-1)
    predicted_head = snapshot.head_xy + head_direction * (2.0 * snapshot.radius + 60.0)[..., None]
    obstacles = torch.cat((body.reshape(worlds, -1, 2), snapshot.head_xy, predicted_head), dim=1)
    valid = torch.cat(
        (snapshot.body_valid[:, :, ::stride].reshape(worlds, -1), snapshot.alive, snapshot.alive), dim=1
    )
    snake_ids = torch.arange(snakes, device=body.device)
    owner = torch.cat((snake_ids.repeat_interleave(body.shape[2]), snake_ids, snake_ids))
    obstacle_radius = snapshot.radius[:, owner]

    relative = obstacles[:, None] - me.head_xy[:, :, None]  # (B, Sb, P, 2)
    cos, sin = me.direction[..., 0, None], me.direction[..., 1, None]
    forward = relative[..., 0] * cos + relative[..., 1] * sin
    lateral = -relative[..., 0] * sin + relative[..., 1] * cos
    lookahead = ((DANGER_LOOKAHEAD + 3.0 * me.radius) * caution)[..., None]
    corridor = me.radius[..., None] + obstacle_radius[:, None] + 30.0
    threatening = (
        (forward > 0) & (forward < lookahead) & (lateral.abs() < corridor)
        & valid[:, None] & (owner[None, None] != me.slots[None, :, None])
    )
    closeness = torch.where(threatening, forward, torch.full_like(forward, float("inf")))
    nearest = closeness.argmin(dim=-1, keepdim=True)
    nearest_lateral = torch.gather(lateral, 2, nearest).squeeze(2)
    turn_away = torch.where(nearest_lateral > 0, -math.pi / 2, math.pi / 2)
    return threatening.any(dim=-1), me.heading + turn_away


def _bigger_head_nearby(snapshot: Snapshot, me: _BotView):
    relative, distance, others = _other_heads(snapshot, me)
    bigger = snapshot.score[:, None] > me.score[..., None]
    found, nearest, _ = _nearest(others & bigger & (distance < BIG_HEAD_KEEP_AWAY), distance)
    threat = torch.gather(relative, 2, nearest[..., None].expand(-1, -1, 1, 2)).squeeze(2)
    return found, _heading_to(-threat)


def _border_escape(snapshot: Snapshot, me: _BotView):
    distance = me.head_xy.norm(dim=-1)
    moving_out = (me.head_xy * me.direction).sum(-1) > 0
    near_border = (distance > BORDER_MARGIN_FRACTION * snapshot.arena_radius[:, None]) & moving_out
    return near_border, _heading_to(-me.head_xy)
