"""Movement, growth and camera formulas, matching the game's browser client.

The client predicts motion in 8 ms frames using constants the server sends on join
(GameConstants); rates below are converted to per-second units. Collisions, food values
and boost cost are decided by the server and aren't in the client, so the simulator
approximates those separately (see ArenaConfig).
"""

import math

import torch

from slither_gym.config import GameConstants

CLIENT_FRAMES_PER_SECOND = 125.0  # client frame = 8 ms
MAX_SCALE = 6.0
BODY_RADIUS_PER_SCALE = 14.5  # the client draws bodies 29 * scale wide


def client_speed_to_units_per_second(client_speed):
    """The client moves sp / 4 units per frame."""
    return client_speed / 4.0 * CLIENT_FRAMES_PER_SECOND


class Mechanics:
    def __init__(self, constants: GameConstants, max_segments: int, device=None):
        self.constants = constants
        self.max_segments = min(max_segments, constants.growth_table_segments)
        self._cumulative_segment_cost = _cumulative_segment_cost(constants.growth_table_segments, device)
        self.boost_speed = client_speed_to_units_per_second(constants.boost_speed)

    def segment_count(self, score: torch.Tensor) -> torch.Tensor:
        """Invert the client's score formula: 15 * (fpsls[sct] + fam / fmlts[sct] - 1) - 5."""
        progress = (score + 5.0) / 15.0 + 1.0
        count = torch.searchsorted(self._cumulative_segment_cost, progress.contiguous(), right=True) - 1
        return count.clamp(2, self.max_segments)

    def score_for_segments(self, segments: int) -> float:
        return float(15.0 * (self._cumulative_segment_cost[segments] - 1.0) - 5.0)

    def cruise_speed(self, scale: torch.Tensor) -> torch.Tensor:
        constants = self.constants
        return client_speed_to_units_per_second(constants.base_speed + constants.speed_per_scale * scale)

    def turn_rate(self, scale: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        """Max turn rate in rad/s: slower for big snakes and for snakes below the speed divisor."""
        constants = self.constants
        client_speed = speed / client_speed_to_units_per_second(1.0)
        speed_factor = (client_speed / constants.turn_speed_divisor).clamp(max=1.0)
        return constants.turn_per_frame * CLIENT_FRAMES_PER_SECOND * size_turn_factor(scale) * speed_factor

    def quantize_heading(self, heading: torch.Tensor) -> torch.Tensor:
        """Round a wanted heading to the directions the client can send."""
        resolution = self.constants.steering_resolution
        step = 2.0 * math.pi / resolution
        return torch.floor(torch.remainder(heading, 2.0 * math.pi) / step) * step


def _cumulative_segment_cost(table_segments: int, device) -> torch.Tensor:
    """Client fpsls table: score progress needed to reach each segment count.

    fmlts[i] = (1 - i / mscps) ** 2.25 is how much one unit of food counts at length i, so
    longer snakes need more food per extra segment. Past mscps the tables stay flat.
    """
    index = torch.arange(table_segments + 1, dtype=torch.float64)
    food_multiplier = (1.0 - index / table_segments) ** 2.25
    food_multiplier[-1] = food_multiplier[-2]
    cumulative = torch.zeros(table_segments + 2, dtype=torch.float64)
    cumulative[1:] = torch.cumsum(1.0 / food_multiplier, dim=0)
    return cumulative.float().to(device)


def body_scale(segment_count: torch.Tensor) -> torch.Tensor:
    return (1.0 + (segment_count.float() - 2.0) / 106.0).clamp(max=MAX_SCALE)


def body_radius(scale: torch.Tensor) -> torch.Tensor:
    return BODY_RADIUS_PER_SCALE * scale


def size_turn_factor(scale: torch.Tensor) -> torch.Tensor:
    return 0.13 + 0.87 * ((7.0 - scale) / 6.0) ** 2


def camera_zoom(segment_count: torch.Tensor) -> torch.Tensor:
    """Client camera scale (gsc): pixels per world unit, shrinking as the snake grows."""
    return 0.64285 + 0.514285714 / ((segment_count.float() + 16.0) / 36.0).clamp(min=1.0)


SMALLEST_ZOOM = 0.64285 + 0.514285714  # camera_zoom for a starting snake


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi
