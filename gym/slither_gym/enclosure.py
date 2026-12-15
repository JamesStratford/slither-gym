"""How enclosed each snake is: the share of directions around its head that other bodies block.

Around every snake's head the circle is cut into BINS arcs. An arc is blocked by another snake
when any point of that snake (head or body) lies in it within reach of the head. Reach grows
with both snakes' thickness, so a big snake coiled around another counts at the distance its
coil actually sits. The snake's own body never counts: coiling around prey is what it does
when it hunts. Nor do teammates' bodies: they are walls a team builds traps from, not a trap.

From the blocked arcs come:
    blocked    the share of the circle blocked by anyone: 1.0 is a closed trap
    coverage   each other snake's share of the circle, to credit the snakes making the trap
    gap        the widest open arc: where to escape to, and how wide it still is
"""

import math
from dataclasses import dataclass

import torch

from slither_gym.sim import Snapshot

BINS = 32
REACH = 300.0  # how far out a body still closes off a direction...
REACH_PER_RADIUS = 10.0  # ...plus this much per unit of the two snakes' body radii
TRAP_START = 0.8  # enclosure below this is just being near other snakes
VICTIM_SHARE = 0.25  # a snake counts as one of a trap's makers with at least this share of the wall


@dataclass
class Enclosure:
    coverage: torch.Tensor  # (B, S, S): share of snake v's circle blocked by snake j, [b, v, j]
    blocked: torch.Tensor  # (B, S): share of each snake's circle blocked by any other snake
    gap_angle: torch.Tensor  # (B, S): centre of the widest open arc, relative to the heading
    gap_width: torch.Tensor  # (B, S): its width as a share of the circle (0 when closed)
    same_team: torch.Tensor  # (B, S, S): whether two slots are on the same team

    @property
    def trap_level(self) -> torch.Tensor:
        """(B, S) 0 up to TRAP_START blocked, rising linearly to 1 when the circle is closed."""
        return trap_level(self.blocked)

    @property
    def shares(self) -> torch.Tensor:
        """(B, S, S) each snake j's part in snake v's enclosure, [b, v, j], summing to 1 over j."""
        return self.coverage / self.coverage.sum(-1, keepdim=True).clamp_min(1e-6)

    @property
    def team_shares(self) -> torch.Tensor:
        """(B, S, S) the part j's whole team plays in v's enclosure: teammates share a trap's credit."""
        return torch.einsum("bvk,bkj->bvj", self.shares, self.same_team.float())


def trap_level(blocked: torch.Tensor) -> torch.Tensor:
    return ((blocked - TRAP_START) / (1.0 - TRAP_START)).clamp(0.0, 1.0)


def measure(snapshot: Snapshot) -> Enclosure:
    """Enclosure of every snake slot (dead ones measure as fully open)."""
    worlds, snakes = snapshot.alive.shape
    points = torch.cat((snapshot.head_xy[:, :, None], snapshot.body_xy), dim=2)  # (B, S, P, 2)
    valid = torch.cat((snapshot.alive[:, :, None], snapshot.body_valid), dim=2) & snapshot.alive[:, :, None]

    relative = points[:, None] - snapshot.head_xy[:, :, None, None]  # (B, V, J, P, 2)
    distance_sq = (relative**2).sum(-1)
    radius = snapshot.radius
    reach = REACH + REACH_PER_RADIUS * (radius[:, :, None] + radius[:, None, :])  # (B, V, J)
    others = ~torch.eye(snakes, dtype=torch.bool, device=points.device)[None]
    same_team = torch.eye(snakes, dtype=torch.bool, device=points.device)[None].expand(worlds, -1, -1)
    if snapshot.team is not None:
        same_team = snapshot.team[:, :, None] == snapshot.team[:, None, :]
        others = others & ~same_team
    observer_alive = snapshot.alive[:, :, None, None]
    inside = valid[:, None] & (distance_sq < reach[..., None] ** 2) & others[..., None] & observer_alive

    angle = torch.atan2(relative[..., 1], relative[..., 0]) - snapshot.heading[:, :, None, None]
    arc = (torch.remainder(angle, 2.0 * math.pi) * (BINS / (2.0 * math.pi))).long().clamp(0, BINS - 1)
    occupied = torch.zeros(worlds, snakes, snakes, BINS, device=points.device)
    occupied.scatter_reduce_(3, arc, inside.float(), reduce="amax")

    blocked_arcs = occupied.amax(dim=2)  # (B, V, BINS)
    gap_angle, gap_width = _widest_gap(blocked_arcs > 0)
    return Enclosure(occupied.mean(-1), blocked_arcs.mean(-1), gap_angle, gap_width, same_team)


def _widest_gap(blocked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Centre angle and width of the longest run of open arcs, going round the circle."""
    open_arcs = torch.cat((~blocked, ~blocked), dim=-1)  # twice round, so runs can wrap past arc 0
    index = torch.arange(2 * BINS, device=blocked.device).expand_as(open_arcs)
    last_blocked = torch.where(open_arcs, -1, index).cummax(dim=-1).values
    run = (index - last_blocked).clamp(max=BINS)
    length, end = run.max(dim=-1)
    centre = end.float() - (length.float() - 1.0) / 2.0 + 0.5
    angle = torch.remainder(centre * (2.0 * math.pi / BINS) + math.pi, 2.0 * math.pi) - math.pi
    # Closed (no gap) or fully open (no direction to prefer): point straight ahead.
    angle = torch.where((length > 0) & (length < BINS), angle, torch.zeros_like(angle))
    return angle, length.float() / BINS
