"""Egocentric grid observations: the observer's heading always points to the top of the grid.

Channels:
    0 food          log-scaled food value per cell
    1 other bodies  body radius of other snakes (thickness), max over overlaps
    2 other heads   0.5, or 1.0 while that snake boosts
    3 relative size sigmoid(log(other score / own score)) on other snakes' bodies
    4 own body
    5 outside arena
"""

import math

import torch

from slither_gym import mechanics
from slither_gym.config import ObservationConfig
from slither_gym.sim import Snapshot

FOOD, OTHER_BODY, OTHER_HEAD, RELATIVE_SIZE, OWN_BODY, OUTSIDE = range(6)
NUM_CHANNELS = 6
NUM_SCALARS = 8

_FOOD_SATURATION = math.log1p(10.0)
_SCORE_NORMALIZER = math.log(10_000.0)
_MAX_TURN_RATE = float(mechanics.turn_rate(torch.tensor(1.0)))


class ObservationEncoder:
    def __init__(self, config: ObservationConfig, boost_min_score: float, compile: bool = False):
        self.config = config
        self.boost_min_score = boost_min_score
        self.cell_size = 2.0 * config.view_radius / config.grid_size
        self._encode = torch.compile(self._encode_eager) if compile else self._encode_eager

    def encode(self, snapshot: Snapshot, observers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observations for snake slots `observers` (So,) in every world.

        Returns grid (B, So, C, G, G) uint8 and scalars (B, So, NUM_SCALARS) float32.
        """
        return self._encode(snapshot, observers)

    def _encode_eager(self, snapshot: Snapshot, observers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pose = _ObserverPose.from_snapshot(snapshot, observers)
        grid = self._empty_grid(pose)
        self._draw_food(grid, snapshot, pose)
        self._draw_snakes(grid, snapshot, pose, observers)
        grid[:, :, OUTSIDE] = self._outside_arena(snapshot, pose)
        grid_uint8 = (grid.clamp(0, 1) * 255).round().to(torch.uint8)
        return grid_uint8, self._scalars(snapshot, pose, observers)

    def _empty_grid(self, pose: "_ObserverPose") -> torch.Tensor:
        size = self.config.grid_size
        worlds, observers = pose.heading.shape
        return torch.zeros(worlds, observers, NUM_CHANNELS, size, size, device=pose.heading.device)

    def _cell_index(self, points: torch.Tensor, pose: "_ObserverPose") -> tuple[torch.Tensor, torch.Tensor]:
        """Map world points (B, P, 2) to flat cell indices (B, So, P) and an in-view mask."""
        relative = points[:, None, :, :] - pose.head_xy[:, :, None, :]
        forward = relative[..., 0] * pose.cos[..., None] + relative[..., 1] * pose.sin[..., None]
        lateral = -relative[..., 0] * pose.sin[..., None] + relative[..., 1] * pose.cos[..., None]
        view = self.config.view_radius
        row = torch.floor((view - forward) / self.cell_size).long()
        col = torch.floor((view + lateral) / self.cell_size).long()
        size = self.config.grid_size
        in_view = (row >= 0) & (row < size) & (col >= 0) & (col < size)
        return row.clamp(0, size - 1) * size + col.clamp(0, size - 1), in_view

    def _scatter(self, grid, channel, cell, value, in_view, reduce: str) -> None:
        """Write values into grid[:, :, channel] at flat cell indices (B, So, P), in place."""
        worlds, observers = grid.shape[:2]
        flat = grid.view(worlds, observers, -1)
        index = cell + channel * self.config.grid_size**2
        value = torch.where(in_view, value, torch.zeros_like(value))
        if reduce == "sum":
            flat.scatter_add_(2, index, value)
        else:
            flat.scatter_reduce_(2, index, value, reduce="amax")

    def _draw_food(self, grid, snapshot: Snapshot, pose) -> None:
        cell, in_view = self._cell_index(snapshot.food_xy, pose)
        in_view &= snapshot.food_alive[:, None, :]
        value = snapshot.food_value[:, None, :].expand_as(in_view).contiguous()
        self._scatter(grid, FOOD, cell, value, in_view, reduce="sum")
        grid[:, :, FOOD] = torch.log1p(grid[:, :, FOOD]) / _FOOD_SATURATION

    def _draw_snakes(self, grid, snapshot: Snapshot, pose, observers: torch.Tensor) -> None:
        points, valid, owner = _drawn_body_points(snapshot, self.config.body_interpolation)
        cell, in_view = self._cell_index(points, pose)
        in_view &= valid[:, None, :]
        own = owner[None, None, :] == observers[None, :, None]
        others = in_view & ~own

        radius = snapshot.radius[:, owner] / (mechanics.BODY_RADIUS_PER_SCALE * mechanics.MAX_SCALE)
        radius = radius[:, None, :].expand_as(cell).contiguous()
        self._scatter(grid, OTHER_BODY, cell, radius, others, reduce="amax")
        self._scatter(grid, OWN_BODY, cell, torch.ones_like(radius), in_view & own, reduce="amax")

        log_score = torch.log(snapshot.score.clamp_min(1.0))
        size_ratio = torch.sigmoid(log_score[:, owner][:, None, :] - pose.log_score[..., None])
        self._scatter(grid, RELATIVE_SIZE, cell, size_ratio.contiguous(), others, reduce="amax")

        head_cell, head_in_view = self._cell_index(snapshot.head_xy, pose)
        is_other = observers[None, :, None] != torch.arange(snapshot.head_xy.shape[1], device=observers.device)
        head_visible = head_in_view & snapshot.alive[:, None, :] & is_other
        head_value = (0.5 + 0.5 * snapshot.boosting.float())[:, None, :].expand_as(head_cell).contiguous()
        self._scatter(grid, OTHER_HEAD, head_cell, head_value, head_visible, reduce="amax")

    def _outside_arena(self, snapshot: Snapshot, pose) -> torch.Tensor:
        size, view, cell = self.config.grid_size, self.config.view_radius, self.cell_size
        centers = (torch.arange(size, device=pose.heading.device) + 0.5) * cell
        forward = (view - centers)[:, None]  # rows
        lateral = (centers - view)[None, :]  # cols
        cos, sin = pose.cos[..., None, None], pose.sin[..., None, None]
        world_x = pose.head_xy[..., 0, None, None] + forward * cos - lateral * sin
        world_y = pose.head_xy[..., 1, None, None] + forward * sin + lateral * cos
        distance = torch.sqrt(world_x**2 + world_y**2)
        return (distance > snapshot.arena_radius[:, None, None, None]).float()

    def _scalars(self, snapshot: Snapshot, pose, observers: torch.Tensor) -> torch.Tensor:
        score = snapshot.score[:, observers]
        scale = snapshot.scale[:, observers]
        distance_from_center = pose.head_xy.norm(dim=-1)
        border_distance = (snapshot.arena_radius[:, None] - distance_from_center) / self.config.view_radius
        angle_to_center = torch.atan2(-pose.head_xy[..., 1], -pose.head_xy[..., 0]) - pose.heading
        return torch.stack(
            (
                torch.log(score.clamp_min(1.0)) / _SCORE_NORMALIZER,
                scale / mechanics.MAX_SCALE,
                (score >= self.boost_min_score).float(),
                snapshot.boosting[:, observers].float(),
                border_distance.clamp(0.0, 2.0) / 2.0,
                torch.sin(angle_to_center),
                torch.cos(angle_to_center),
                mechanics.turn_rate(scale) / _MAX_TURN_RATE,
            ),
            dim=-1,
        )


class _ObserverPose:
    def __init__(self, head_xy, heading, log_score):
        self.head_xy = head_xy  # (B, So, 2)
        self.heading = heading  # (B, So)
        self.cos = torch.cos(heading)
        self.sin = torch.sin(heading)
        self.log_score = log_score

    @classmethod
    def from_snapshot(cls, snapshot: Snapshot, observers: torch.Tensor) -> "_ObserverPose":
        log_score = torch.log(snapshot.score[:, observers].clamp_min(1.0))
        return cls(snapshot.head_xy[:, observers], snapshot.heading[:, observers], log_score)


def _drawn_body_points(snapshot: Snapshot, interpolation: int):
    """Head + body points with `interpolation - 1` extra points per gap. Returns (B, P, 2), (B, P), (P,)."""
    worlds, snakes, segments, _ = snapshot.body_xy.shape
    chain = torch.cat((snapshot.head_xy[:, :, None], snapshot.body_xy), dim=2)  # (B, S, L+1, 2)
    chain_valid = torch.cat((snapshot.alive[:, :, None], snapshot.body_valid), dim=2)
    pieces, piece_valid = [chain], [chain_valid]
    for step in range(1, interpolation):
        t = step / interpolation
        pieces.append(chain[:, :, :-1] + (chain[:, :, 1:] - chain[:, :, :-1]) * t)
        piece_valid.append(chain_valid[:, :, :-1] & chain_valid[:, :, 1:])
    points = torch.cat(pieces, dim=2)
    valid = torch.cat(piece_valid, dim=2)
    per_snake = points.shape[2]
    owner = torch.arange(snakes, device=points.device).repeat_interleave(per_snake)
    return points.reshape(worlds, snakes * per_snake, 2), valid.reshape(worlds, -1), owner
