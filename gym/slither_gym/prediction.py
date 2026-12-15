"""Opponent prediction: an auxiliary training task, where the policy learns where other snakes go.

Alongside its actions, the network predicts where every other snake's head will be a second
from now, as a GRID x GRID map of the coarse view it sees now (heading up). The targets come
from the rollout itself: where the heads actually were `horizon` decisions later. Nothing
acts on the prediction; learning to make it forces the shared layers to model what opponents
intend (a turn to cut us off, a coil closing), which the policy then draws on. Extrapolating
straight lines would get turns and boosts wrong, so the network has to learn from the whole
scene and its memory. It costs nothing at play time: only training evaluates the head.
"""

from dataclasses import dataclass

import torch

from slither_gym.config import ObservationConfig
from slither_gym.observation import observer_frames
from slither_gym.sim import Snapshot

GRID = 16
CELLS = GRID * GRID
# About 1% of cells hold a head. Weighting those up keeps "nothing anywhere" from being a good
# enough answer, which had left the prediction stuck at that baseline.
HEAD_CELL_WEIGHT = 10.0


@dataclass
class FrameLog:
    """What each rollout step needs to build prediction targets later, all on the GPU."""

    origin: torch.Tensor  # (T, B, L, 2): each learner's head
    heading: torch.Tensor  # (T, B, L)
    view_radius: torch.Tensor  # (T, B, L): its coarse view's radius, zoom included
    heads: torch.Tensor  # (T, B, S, 2): every snake's head
    alive: torch.Tensor  # (T, B, S)
    life: torch.Tensor  # (T, B, S): which life each slot is on, to skip snakes that respawned

    @classmethod
    def allocate(cls, steps: int, worlds: int, learners: int, snakes: int, device: torch.device) -> "FrameLog":
        empty = lambda *shape, dtype=torch.float32: torch.zeros((steps, *shape), dtype=dtype, device=device)
        return cls(empty(worlds, learners, 2), empty(worlds, learners), empty(worlds, learners),
                   empty(worlds, snakes, 2), empty(worlds, snakes, dtype=torch.bool),
                   empty(worlds, snakes, dtype=torch.long))

    def record(self, step: int, snapshot: Snapshot, life: torch.Tensor, learners: torch.Tensor,
               config: ObservationConfig) -> None:
        origin, heading, view_radius = observer_frames(snapshot, learners, config)
        self.origin[step], self.heading[step], self.view_radius[step] = origin, heading, view_radius
        self.heads[step], self.alive[step], self.life[step] = snapshot.head_xy, snapshot.alive, life


def targets(log: FrameLog, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(T, N, CELLS) maps of where other snakes' heads went `horizon` steps later, and (T, N) which
    steps have one (the last `horizon` steps of a rollout don't). N is worlds x learners, flattened."""
    steps, worlds, learners = log.heading.shape
    snakes = log.heads.shape[2]
    maps = torch.zeros(steps, worlds, learners, CELLS, device=log.heads.device)
    has_target = torch.zeros(steps, worlds, learners, dtype=torch.bool, device=log.heads.device)
    is_self = torch.arange(snakes, device=log.heads.device)[None, :] == torch.arange(learners, device=log.heads.device)[:, None]
    for step in range(steps - horizon):
        later = step + horizon
        same_life = log.alive[step] & log.alive[later] & (log.life[step] == log.life[later])  # (B, S)
        relative = log.heads[later][:, None] - log.origin[step][:, :, None]  # (B, L, S, 2)
        cos, sin = torch.cos(log.heading[step])[..., None], torch.sin(log.heading[step])[..., None]
        forward = relative[..., 0] * cos + relative[..., 1] * sin
        lateral = -relative[..., 0] * sin + relative[..., 1] * cos
        radius = log.view_radius[step][..., None]
        cell_size = 2.0 * radius / GRID
        row = torch.floor((radius - forward) / cell_size).long()
        col = torch.floor((radius + lateral) / cell_size).long()
        in_view = (row >= 0) & (row < GRID) & (col >= 0) & (col < GRID) & same_life[:, None] & ~is_self[None]
        cell = row.clamp(0, GRID - 1) * GRID + col.clamp(0, GRID - 1)
        maps[step].scatter_reduce_(2, cell, in_view.float(), reduce="amax")
        has_target[step] = True
    return maps.flatten(1, 2), has_target.flatten(1, 2)


def prediction_loss(logits: torch.Tensor, target: torch.Tensor, has_target: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy per map cell, over the steps that have a target."""
    per_cell = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(), target, reduction="none", pos_weight=torch.tensor(HEAD_CELL_WEIGHT, device=logits.device)
    )
    per_step = per_cell.mean(-1)
    weight = has_target.float()
    return (per_step * weight).sum() / weight.sum().clamp_min(1.0)
