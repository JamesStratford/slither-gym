"""Movement and growth formulas, taken from the constants in the game's browser client.

Client time is measured in 8 ms frames; values below are converted to per-second units.
The server is authoritative and its exact rules aren't public, so these are close
approximations, not a bit-exact replica.
"""

import math

import torch

CLIENT_FRAMES_PER_SECOND = 125.0  # client frame = 8 ms

# Speed constants (client "sp" units; distance per frame is sp / 4).
BASE_SPEED = 5.39
SPEED_PER_SCALE = 0.4
BOOST_SPEED = 14.0

# Turn rate per frame before size scaling.
BASE_TURN_PER_FRAME = 0.033

TABLE_SEGMENT_LIMIT = 411
MAX_SCALE = 6.0
BODY_RADIUS_PER_SCALE = 14.5  # body line width is 29 * scale


def _speed_to_units_per_second(client_speed):
    return client_speed / 4.0 * CLIENT_FRAMES_PER_SECOND


BOOST_SPEED_UNITS = _speed_to_units_per_second(BOOST_SPEED)


def growth_tables(device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (food_per_segment_multiplier, cumulative_segment_cost) indexed by segment count.

    Longer snakes need more food per extra segment; the cumulative table maps a segment
    count to the score needed to reach it.
    """
    segment_index = torch.arange(TABLE_SEGMENT_LIMIT + 1, dtype=torch.float64)
    multiplier = (1.0 - segment_index / TABLE_SEGMENT_LIMIT).clamp_min(1e-6) ** 2.25
    cumulative = torch.zeros(TABLE_SEGMENT_LIMIT + 2, dtype=torch.float64)
    cumulative[1:] = torch.cumsum(1.0 / multiplier, dim=0)
    return multiplier.float().to(device), cumulative.float().to(device)


class GrowthModel:
    """Converts between score and body segment count using the client's growth tables."""

    def __init__(self, max_segments: int, device=None):
        self.max_segments = min(max_segments, TABLE_SEGMENT_LIMIT)
        _, self._cumulative = growth_tables(device)

    def segment_count(self, score: torch.Tensor) -> torch.Tensor:
        progress = (score + 5.0) / 15.0 + 1.0
        count = torch.searchsorted(self._cumulative, progress.contiguous(), right=True) - 1
        return count.clamp(2, self.max_segments)

    def score_for_segments(self, segments: int) -> float:
        return float(15.0 * (self._cumulative[segments] - 1.0) - 5.0)


def body_scale(segment_count: torch.Tensor) -> torch.Tensor:
    return (1.0 + (segment_count.float() - 2.0) / 106.0).clamp(max=MAX_SCALE)


def body_radius(scale: torch.Tensor) -> torch.Tensor:
    return BODY_RADIUS_PER_SCALE * scale


def cruise_speed(scale: torch.Tensor) -> torch.Tensor:
    return _speed_to_units_per_second(BASE_SPEED + SPEED_PER_SCALE * scale)


def turn_rate(scale: torch.Tensor) -> torch.Tensor:
    """Max turn rate in rad/s. Big snakes turn much more slowly."""
    size_factor = 0.13 + 0.87 * ((7.0 - scale) / 6.0) ** 2
    return BASE_TURN_PER_FRAME * CLIENT_FRAMES_PER_SECOND * size_factor


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi
