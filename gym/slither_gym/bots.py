"""Scripted opponents: chase food, dodge bodies ahead, stay inside the arena.

They add behaviour the self-play population wouldn't produce by itself and give a fixed
yardstick for evaluation.
"""

import math

import torch

from slither_gym.sim import Snapshot

FOOD_SEARCH_RADIUS = 800.0
DANGER_LOOKAHEAD = 160.0
BORDER_MARGIN_FRACTION = 0.85
BOOST_FOOD_VALUE = 4.0
BOOST_FOOD_DISTANCE = 500.0


def heuristic_actions(snapshot: Snapshot, bots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (target_heading, boost) of shape (B, Sb) for snake slots `bots`."""
    head_xy = snapshot.head_xy[:, bots]
    heading = snapshot.heading[:, bots]
    direction = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)

    food_heading, food_value, food_distance = _best_food(snapshot, head_xy, direction)
    danger, dodge_heading = _danger_ahead(snapshot, bots, head_xy, heading)
    near_border, center_heading = _border_escape(snapshot, head_xy, direction)

    target = torch.where(near_border, center_heading, torch.where(danger, dodge_heading, food_heading))
    boost = (food_value > BOOST_FOOD_VALUE) & (food_distance < BOOST_FOOD_DISTANCE) & ~danger & ~near_border
    return target, boost


def _best_food(snapshot: Snapshot, head_xy, direction):
    relative = snapshot.food_xy[:, None] - head_xy[:, :, None]  # (B, Sb, F, 2)
    distance = relative.norm(dim=-1).clamp_min(1.0)
    alignment = (relative * direction[:, :, None]).sum(-1) / distance
    attraction = snapshot.food_value[:, None] / (distance + 50.0) * (0.2 + 0.5 * (1.0 + alignment))
    usable = snapshot.food_alive[:, None] & (distance < FOOD_SEARCH_RADIUS)
    attraction = attraction.masked_fill(~usable, -1.0)
    best = attraction.argmax(dim=-1, keepdim=True)
    best_relative = torch.gather(relative, 2, best[..., None].expand(-1, -1, -1, 2)).squeeze(2)
    has_food = torch.gather(usable, 2, best).squeeze(2)
    heading = torch.atan2(direction[..., 1], direction[..., 0])
    food_heading = torch.where(has_food, torch.atan2(best_relative[..., 1], best_relative[..., 0]), heading)
    food_value = torch.where(has_food, torch.gather(snapshot.food_value[:, None].expand_as(distance), 2, best).squeeze(2), 0.0)
    food_distance = torch.gather(distance, 2, best).squeeze(2)
    return food_heading, food_value, food_distance


def _danger_ahead(snapshot: Snapshot, bots, head_xy, heading):
    worlds, snakes, segments, _ = snapshot.body_xy.shape
    stride = 2
    body = snapshot.body_xy[:, :, ::stride]
    valid = snapshot.body_valid[:, :, ::stride]
    owner = torch.arange(snakes, device=body.device).repeat_interleave(body.shape[2])
    obstacles = torch.cat((body.reshape(worlds, -1, 2), snapshot.head_xy), dim=1)
    obstacle_valid = torch.cat((valid.reshape(worlds, -1), snapshot.alive), dim=1)
    owner = torch.cat((owner, torch.arange(snakes, device=body.device)))
    obstacle_radius = snapshot.radius[:, owner]

    relative = obstacles[:, None] - head_xy[:, :, None]  # (B, Sb, P, 2)
    cos, sin = torch.cos(heading)[..., None], torch.sin(heading)[..., None]
    forward = relative[..., 0] * cos + relative[..., 1] * sin
    lateral = -relative[..., 0] * sin + relative[..., 1] * cos
    own_radius = snapshot.radius[:, bots][..., None]
    lookahead = DANGER_LOOKAHEAD + 3.0 * own_radius
    corridor = own_radius + obstacle_radius[:, None] + 30.0
    threatening = (
        (forward > 0) & (forward < lookahead) & (lateral.abs() < corridor)
        & obstacle_valid[:, None] & (owner[None, None] != bots[None, :, None])
    )
    closeness = torch.where(threatening, forward, torch.full_like(forward, float("inf")))
    nearest = closeness.argmin(dim=-1, keepdim=True)
    danger = threatening.any(dim=-1)
    nearest_lateral = torch.gather(lateral, 2, nearest).squeeze(2)
    turn_away = torch.where(nearest_lateral > 0, -math.pi / 2, math.pi / 2)
    return danger, heading + turn_away


def _border_escape(snapshot: Snapshot, head_xy, direction):
    distance = head_xy.norm(dim=-1)
    moving_out = (head_xy * direction).sum(-1) > 0
    near_border = (distance > BORDER_MARGIN_FRACTION * snapshot.arena_radius[:, None]) & moving_out
    return near_border, torch.atan2(-head_xy[..., 1], -head_xy[..., 0])
