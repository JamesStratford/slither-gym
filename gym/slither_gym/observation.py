"""Egocentric grid observations: the observer's heading always points to the top of the grid.

Each observation stacks one or two views centred on the head: the coarse view sees far
enough to plan, the optional fine view (a zoomed-in copy of the same channels) resolves the
gaps between bodies that matter when dodging, cutting off and coiling. Channels per view:
    0 food          log-scaled food value per cell
    1 other bodies  body radius of other snakes (thickness), max over overlaps
    2 other heads   0.5, or 1.0 while that snake boosts
    3 relative size sigmoid(log(other score / own score)) on other snakes' bodies
    4 own body
    5 outside arena
    6 heading along     other heads: how much that snake heads the way I do (cos of the angle)
    7 heading across    other heads: how much it heads to my right (sin of the angle)
Channels 6-7 are on when `motion_channels` is set. A head's speed follows from its size and
boost, which the other channels already show, so its heading is the missing piece of motion.
"""

import math

import torch

from slither_gym import enclosure, mechanics
from slither_gym.config import ObservationConfig
from slither_gym.sim import Snapshot

FOOD, OTHER_BODY, OTHER_HEAD, RELATIVE_SIZE, OWN_BODY, OUTSIDE, HEADING_ALONG, HEADING_ACROSS = range(8)
BASE_CHANNEL_NAMES = ("food", "other bodies", "other heads", "relative size", "own body", "outside")
MOTION_CHANNEL_NAMES = ("heading along", "heading across")
TEAMMATE_CHANNEL_NAME = "teammates"
BASE_CHANNELS = len(BASE_CHANNEL_NAMES)
NUM_SCALARS = 8
ENCLOSURE_SCALARS = 6
SHOWN_TEAMMATES = 2
TEAMMATE_FAR_VIEWS = 40.0  # about the width of the live arena, at the starting zoom
TEAMMATE_SCALARS = 6 * SHOWN_TEAMMATES
TEAMMATE_BODY_SCALARS = 3
TEAMMATE_BODY_FALLOFF = 200.0  # units of gap over which closeness falls by a factor of e

_FOOD_SATURATION = math.log1p(10.0)
_SCORE_NORMALIZER = math.log(10_000.0)
_SPARE_CELLS = 4096


def num_views(config: ObservationConfig) -> int:
    return 2 if config.fine_view_radius > 0 else 1


def channel_names(config: ObservationConfig) -> list[str]:
    """Each view's channels, in order. Optional ones come after the base six."""
    names = list(BASE_CHANNEL_NAMES)
    if config.motion_channels:
        names += MOTION_CHANNEL_NAMES
    if config.teammates:
        names.append(TEAMMATE_CHANNEL_NAME)
    return names


def channels_per_view(config: ObservationConfig) -> int:
    return len(channel_names(config))


def observation_channels(config: ObservationConfig) -> int:
    return channels_per_view(config) * num_views(config)


class ObservationEncoder:
    def __init__(self, config: ObservationConfig, boost_min_score: float, compile: bool = False):
        self.config = config
        self.boost_min_score = boost_min_score
        names = channel_names(config)
        self.teammate_channel = names.index(TEAMMATE_CHANNEL_NAME) if config.teammates else None
        self._encode = torch.compile(self._encode_eager) if compile else self._encode_eager

    def encode(self, snapshot: Snapshot, observers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observations for snake slots `observers` (So,) in every world.

        Returns grid (B, So, C, G, G) uint8 and scalars (B, So, NUM_SCALARS) float32.
        """
        return self._encode(snapshot, observers)

    @property
    def num_channels(self) -> int:
        return observation_channels(self.config)

    def _encode_eager(self, snapshot: Snapshot, observers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        poses = _ObserverPose.views_from_snapshot(snapshot, observers, self.config)
        canvas = self._empty_canvas(poses[0])
        bodies = _drawn_body_points(snapshot, self.config.body_interpolation)
        for view, pose in enumerate(poses):
            first_channel = view * channels_per_view(self.config)
            self._draw_food(canvas, snapshot, pose, first_channel)
            self._draw_snakes(canvas, snapshot, pose, observers, bodies, first_channel)
        grid = self._grid_view(canvas)
        for view, pose in enumerate(poses):
            grid[:, :, view * channels_per_view(self.config) + OUTSIDE] = self._outside_arena(snapshot, pose)
        grid_uint8 = (grid.clamp(0, 1) * 255).round().to(torch.uint8)
        scalars = self._scalars(snapshot, poses[0], observers)
        if self.config.enclosure:
            scalars = torch.cat((scalars, enclosure_features(snapshot, observers)), dim=-1)
        if self.config.teammates:
            scalars = torch.cat((scalars, teammate_features(snapshot, observers, poses[0])), dim=-1)
        if self.config.teammate_bodies:
            scalars = torch.cat((scalars, teammate_body_features(snapshot, observers, poses[0])), dim=-1)
        return grid_uint8, scalars

    def _empty_canvas(self, pose: "_ObserverPose") -> torch.Tensor:
        """Flat (B, So, C*G*G + spare) buffer: the grid followed by spare cells that absorb
        writes from points outside the view, spread out so atomics don't pile onto one cell."""
        worlds, observers = pose.heading.shape
        cells = self.num_channels * self.config.grid_size**2 + _SPARE_CELLS
        return torch.zeros(worlds, observers, cells, device=pose.heading.device)

    def _grid_view(self, canvas: torch.Tensor) -> torch.Tensor:
        size, channels = self.config.grid_size, self.num_channels
        worlds, observers = canvas.shape[:2]
        return canvas[..., : channels * size**2].view(worlds, observers, channels, size, size)

    def _cell_index(self, points: torch.Tensor, pose: "_ObserverPose") -> tuple[torch.Tensor, torch.Tensor]:
        """Map world points (B, P, 2) to flat cell indices (B, So, P) and an in-view mask."""
        relative = points[:, None, :, :] - pose.head_xy[:, :, None, :]
        forward = relative[..., 0] * pose.cos[..., None] + relative[..., 1] * pose.sin[..., None]
        lateral = -relative[..., 0] * pose.sin[..., None] + relative[..., 1] * pose.cos[..., None]
        view, cell_size = pose.view_radius[..., None], pose.cell_size[..., None]
        row = torch.floor((view - forward) / cell_size).long()
        col = torch.floor((view + lateral) / cell_size).long()
        size = self.config.grid_size
        in_view = (row >= 0) & (row < size) & (col >= 0) & (col < size)
        return row.clamp(0, size - 1) * size + col.clamp(0, size - 1), in_view

    def _scatter(self, canvas, channel, cell, value, in_view, reduce: str) -> None:
        """Write values into the canvas at flat cell indices (B, So, P) of `channel`, in place."""
        grid_cells = self.num_channels * self.config.grid_size**2
        point = torch.arange(cell.shape[-1], device=cell.device)
        spare = grid_cells + torch.remainder(point, _SPARE_CELLS)
        index = torch.where(in_view, cell + channel * self.config.grid_size**2, spare)
        if reduce == "sum":
            canvas.scatter_add_(2, index, value)
        else:
            canvas.scatter_reduce_(2, index, value, reduce="amax")

    def _draw_food(self, canvas, snapshot: Snapshot, pose, first_channel: int) -> None:
        cell, in_view = self._cell_index(snapshot.food_xy, pose)
        in_view &= snapshot.food_alive[:, None, :]
        value = snapshot.food_value[:, None, :].expand_as(in_view).contiguous()
        self._scatter(canvas, first_channel + FOOD, cell, value, in_view, reduce="sum")
        food = self._grid_view(canvas)[:, :, first_channel + FOOD]
        food.copy_(torch.log1p(food) / _FOOD_SATURATION)

    def _draw_snakes(self, canvas, snapshot: Snapshot, pose, observers: torch.Tensor, bodies, first_channel: int) -> None:
        points, valid, owner = bodies
        cell, in_view = self._cell_index(points, pose)
        in_view &= valid[:, None, :]
        own = owner[None, None, :] == observers[None, :, None]
        others = in_view & ~own
        if self.teammate_channel is not None and snapshot.team is not None:
            teammate = snapshot.team[:, owner][:, None, :] == snapshot.team[:, observers][:, :, None]
            self._scatter(canvas, first_channel + self.teammate_channel, cell,
                          torch.ones_like(cell, dtype=torch.float32), others & teammate, reduce="sum")

        radius = snapshot.radius[:, owner] / (mechanics.BODY_RADIUS_PER_SCALE * mechanics.MAX_SCALE)
        radius = radius[:, None, :].expand_as(cell).contiguous()
        self._scatter(canvas, first_channel + OTHER_BODY, cell, radius, others, reduce="amax")
        # Occupancy only: a sum clamps to the same 1.0 and avoids slow max atomics.
        self._scatter(canvas, first_channel + OWN_BODY, cell, torch.ones_like(radius), in_view & own, reduce="sum")

        log_score = torch.log(snapshot.score.clamp_min(1.0))
        size_ratio = torch.sigmoid(log_score[:, owner][:, None, :] - pose.log_score[..., None])
        self._scatter(canvas, first_channel + RELATIVE_SIZE, cell, size_ratio.contiguous(), others, reduce="amax")

        head_cell, head_in_view = self._cell_index(snapshot.head_xy, pose)
        is_other = observers[None, :, None] != torch.arange(snapshot.head_xy.shape[1], device=observers.device)
        head_visible = head_in_view & snapshot.alive[:, None, :] & is_other
        head_value = (0.5 + 0.5 * snapshot.boosting.float())[:, None, :].expand_as(head_cell).contiguous()
        self._scatter(canvas, first_channel + OTHER_HEAD, head_cell, head_value, head_visible, reduce="amax")
        if self.config.motion_channels:
            relative_heading = snapshot.heading[:, None, :] - pose.heading[..., None]
            for channel, component in ((HEADING_ALONG, torch.cos(relative_heading)),
                                       (HEADING_ACROSS, torch.sin(relative_heading))):
                self._scatter(canvas, first_channel + channel, head_cell, _nonzero_unit(component).contiguous(),
                              head_visible, reduce="amax")

    def _outside_arena(self, snapshot: Snapshot, pose) -> torch.Tensor:
        size = self.config.grid_size
        centers = (torch.arange(size, device=pose.heading.device) + 0.5) * pose.cell_size[..., None]
        view = pose.view_radius[..., None]
        forward = (view - centers)[..., :, None]  # rows
        lateral = (centers - view)[..., None, :]  # cols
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
                mechanics.size_turn_factor(scale),
            ),
            dim=-1,
        )


class _ObserverPose:
    def __init__(self, head_xy, heading, log_score, view_radius, grid_size: int):
        self.head_xy = head_xy  # (B, So, 2)
        self.heading = heading  # (B, So)
        self.cos = torch.cos(heading)
        self.sin = torch.sin(heading)
        self.log_score = log_score
        self.view_radius = view_radius  # (B, So)
        self.cell_size = 2.0 * view_radius / grid_size

    @classmethod
    def views_from_snapshot(cls, snapshot: Snapshot, observers: torch.Tensor,
                            config: ObservationConfig) -> list["_ObserverPose"]:
        """The coarse pose, then the fine one if enabled. Both widen together as the snake grows."""
        log_score = torch.log(snapshot.score[:, observers].clamp_min(1.0))
        scale = snapshot.scale[:, observers]
        zoom_out = torch.ones_like(scale)
        if config.zoom_with_size:
            zoom_out = mechanics.SMALLEST_ZOOM / mechanics.camera_zoom(_segments_from_scale(scale))
        radii = [config.view_radius] + ([config.fine_view_radius] if num_views(config) == 2 else [])
        return [
            cls(snapshot.head_xy[:, observers], snapshot.heading[:, observers], log_score,
                radius * zoom_out, config.grid_size)
            for radius in radii
        ]


def observer_frames(snapshot: Snapshot, observers: torch.Tensor, config: ObservationConfig):
    """Each observer's coarse-view frame: head (B, So, 2), heading (B, So), view radius (B, So)."""
    coarse = _ObserverPose.views_from_snapshot(snapshot, observers, config)[0]
    return coarse.head_xy, coarse.heading, coarse.view_radius


def teammate_features(snapshot: Snapshot, observers: torch.Tensor, pose: "_ObserverPose") -> torch.Tensor:
    """(B, So, TEAMMATE_SCALARS): for up to two living teammates, lowest slot first, whether they
    exist, how far (in view radii, up to 4), their bearing and their heading relative to ours.
    Known even out of view: a team shares where its members are."""
    worlds, observer_count = pose.heading.shape
    snakes = snapshot.alive.shape[1]
    if snapshot.team is None:
        return torch.zeros(worlds, observer_count, TEAMMATE_SCALARS, device=pose.heading.device)
    slot = torch.arange(snakes, device=observers.device)
    teammate = ((snapshot.team[:, None, :] == snapshot.team[:, observers][:, :, None])
                & (slot[None, None, :] != observers[None, :, None]) & snapshot.alive[:, None, :])
    priority = teammate.float() * (snakes - slot).float()  # lowest slot first among teammates
    chosen = priority.topk(min(SHOWN_TEAMMATES, snakes), dim=-1).indices  # (B, So, k)
    present = teammate.gather(-1, chosen).float()
    relative = snapshot.head_xy[:, None].expand(-1, observer_count, -1, -1).gather(
        2, chosen[..., None].expand(-1, -1, -1, 2)) - pose.head_xy[:, :, None]
    bearing = torch.atan2(relative[..., 1], relative[..., 0]) - pose.heading[..., None]
    their_heading = snapshot.heading[:, None].expand(-1, observer_count, -1).gather(2, chosen) - pose.heading[..., None]
    # Log-scaled out to TEAMMATE_FAR_VIEWS view radii, so a teammate across the map still reads as
    # nearer or further, and closing in registers wherever it starts.
    views_away = relative.norm(dim=-1) / pose.view_radius[..., None]
    distance = (torch.log1p(views_away) / math.log1p(TEAMMATE_FAR_VIEWS)).clamp(max=1.0)
    features = torch.stack((present, distance, torch.sin(bearing), torch.cos(bearing),
                            torch.sin(their_heading), torch.cos(their_heading)), dim=-1) * present[..., None]
    features = features.flatten(2)
    missing = TEAMMATE_SCALARS - features.shape[-1]
    return torch.nn.functional.pad(features, (0, missing)) if missing else features


def teammate_body_features(snapshot: Snapshot, observers: torch.Tensor, pose: "_ObserverPose") -> torch.Tensor:
    """(B, So, TEAMMATE_BODY_SCALARS): closeness of the nearest point of any living teammate (head
    or body), exp(-gap / TEAMMATE_BODY_FALLOFF) where gap is the space between the two bodies' edges
    (1 when touching), then the sine and cosine of its bearing from our heading. Zeros without one."""
    worlds, observer_count = pose.heading.shape
    if snapshot.team is None:
        return torch.zeros(worlds, observer_count, TEAMMATE_BODY_SCALARS, device=pose.heading.device)
    snakes = snapshot.alive.shape[1]
    slot = torch.arange(snakes, device=observers.device)
    teammate = ((snapshot.team[:, None, :] == snapshot.team[:, observers][:, :, None])
                & (slot[None, None, :] != observers[None, :, None]) & snapshot.alive[:, None, :])  # (B, So, S)
    points = torch.cat((snapshot.head_xy[:, :, None], snapshot.body_xy), dim=2)  # (B, S, P, 2)
    valid = torch.cat((snapshot.alive[:, :, None], snapshot.body_valid), dim=2)
    relative = points[:, None] - pose.head_xy[:, :, None, None]  # (B, So, S, P, 2)
    distance = relative.norm(dim=-1).masked_fill(~(valid[:, None] & teammate[..., None]), float("inf"))
    nearest, flat_index = distance.flatten(2).min(dim=-1)  # (B, So)
    gap = nearest - snapshot.radius[:, observers] - snapshot.radius.gather(1, (flat_index // points.shape[2]))
    closeness = torch.exp(-gap.clamp_min(0.0) / TEAMMATE_BODY_FALLOFF).nan_to_num(0.0)
    offset = relative.flatten(2, 3).gather(2, flat_index[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    bearing = torch.atan2(offset[..., 1], offset[..., 0]) - pose.heading
    found = nearest.isfinite().float()
    return torch.stack((closeness * found, torch.sin(bearing) * found, torch.cos(bearing) * found), dim=-1)


def enclosure_features(snapshot: Snapshot, observers: torch.Tensor) -> torch.Tensor:
    """(B, So, ENCLOSURE_SCALARS): how trapped each observer is and where its way out lies, then
    how tightly it holds its best-trapped victim and how many victims it is trapping."""
    measured = enclosure.measure(snapshot)
    held = measured.team_shares * measured.blocked[..., None]  # (B, V, J): J's team's hold on V
    held_by_observer = held[:, :, observers].transpose(1, 2)  # (B, So, V)
    victims = (measured.team_shares[:, :, observers] >= enclosure.VICTIM_SHARE) & (measured.trap_level[..., None] > 0)
    return torch.stack((
        measured.blocked[:, observers],
        torch.sin(measured.gap_angle[:, observers]),
        torch.cos(measured.gap_angle[:, observers]),
        measured.gap_width[:, observers],
        held_by_observer.amax(-1),
        (victims.sum(1).float() / 4.0).clamp(max=1.0),
    ), dim=-1)


def _nonzero_unit(signed: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] onto [1/255, 1], keeping 0 for "no head here" after uint8 rounding."""
    return (1.0 + 254.0 * (signed + 1.0) / 2.0) / 255.0


def _segments_from_scale(scale: torch.Tensor) -> torch.Tensor:
    """Inverse of mechanics.body_scale (exact below the scale cap, which is past 411 segments)."""
    return (scale - 1.0) * 106.0 + 2.0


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
