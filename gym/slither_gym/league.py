"""The opponent league: frozen past policies for the opponent slots, chosen to keep the learner honest.

Self-play against only the latest few snapshots lets a policy forget how to beat styles it
beat before, and progress turns into cycling. The league keeps two kinds of snapshot:

    recent     one every `snapshot_interval` updates, the last `opponent_pool_size` of them
    archive    one every `archive_interval` updates across the whole run
    exploiters snapshots of exploiters that beat the main policy (see exploiters.py)

Opponents are picked by prioritised fictitious self-play (as in AlphaStar): mostly the
snapshots the learner beats least often, weighted (1 - win rate)^2, plus a share drawn
uniformly from the recent pool so the learner keeps up with its current self. A "win" is a
kill: each learner kill of an opponent counts for the learner, each opponent kill of a
learner against it.
"""

import random
from dataclasses import dataclass, field

import torch
from torch import nn

from slither_gym.config import PPOConfig

# Kill counts per snapshot are halved past this total, so win rates follow the learner as it
# improves rather than averaging over its whole history.
RESULT_MEMORY = 400.0
# Floor on a snapshot's pick weight, so one the learner always beats still comes up now and then.
MINIMUM_WEIGHT = 0.02


@dataclass(eq=False)
class Snapshot:
    weights: dict[str, torch.Tensor]  # on the CPU
    update: int
    learner_kills: float = 0.0
    opponent_kills: float = 0.0

    @property
    def learner_win_rate(self) -> float:
        """The learner's share of kills between it and this snapshot, starting from 50%."""
        return (self.learner_kills + 1.0) / (self.learner_kills + self.opponent_kills + 2.0)

    def record(self, learner_kills: float, opponent_kills: float) -> None:
        self.learner_kills += learner_kills
        self.opponent_kills += opponent_kills
        total = self.learner_kills + self.opponent_kills
        if total > RESULT_MEMORY:
            self.learner_kills *= RESULT_MEMORY / (2.0 * total)
            self.opponent_kills *= RESULT_MEMORY / (2.0 * total)


@dataclass
class OpponentLeague:
    settings: PPOConfig
    recent: list[Snapshot] = field(default_factory=list)
    archive: list[Snapshot] = field(default_factory=list)
    exploiters: list[Snapshot] = field(default_factory=list)

    @property
    def snapshots(self) -> list[Snapshot]:
        """Every distinct snapshot: a recent one can also be in the archive."""
        recent_ids = {id(snapshot) for snapshot in self.recent}
        archived = [snapshot for snapshot in self.archive if id(snapshot) not in recent_ids]
        return self.recent + archived + self.exploiters

    def add(self, policy: nn.Module, update: int) -> None:
        snapshot = Snapshot({key: value.detach().cpu().clone() for key, value in policy.state_dict().items()}, update)
        self.recent = (self.recent + [snapshot])[-self.settings.opponent_pool_size:]
        if not self.archive or update - self.archive[-1].update >= self.settings.archive_interval:
            self.archive = (self.archive + [snapshot])[-self.settings.archive_size:]

    def add_exploiter(self, policy: nn.Module, update: int, capacity: int) -> None:
        snapshot = Snapshot({key: value.detach().cpu().clone() for key, value in policy.state_dict().items()}, update)
        self.exploiters = (self.exploiters + [snapshot])[-capacity:]

    def pick(self, rng: random.Random) -> Snapshot:
        if not self.recent:
            raise RuntimeError("the league is empty: add the learner before picking opponents")
        if rng.random() < self.settings.recent_opponent_fraction:
            return rng.choice(self.recent)
        candidates = self.snapshots
        weights = [max((1.0 - snapshot.learner_win_rate) ** 2, MINIMUM_WEIGHT) for snapshot in candidates]
        return rng.choices(candidates, weights)[0]

    def state_dict(self) -> dict:
        snapshots = self.snapshots
        index = {id(snapshot): position for position, snapshot in enumerate(snapshots)}
        return {
            "snapshots": [vars(snapshot).copy() for snapshot in snapshots],
            "recent": [index[id(snapshot)] for snapshot in self.recent],
            "archive": [index[id(snapshot)] for snapshot in self.archive],
            "exploiters": [index[id(snapshot)] for snapshot in self.exploiters],
        }

    def load_state_dict(self, state: dict) -> None:
        snapshots = [Snapshot(**saved) for saved in state["snapshots"]]
        self.recent = [snapshots[position] for position in state["recent"]]
        self.archive = [snapshots[position] for position in state["archive"]]
        self.exploiters = [snapshots[position] for position in state.get("exploiters", [])]

    def fits(self, policy: nn.Module) -> bool:
        """Whether every snapshot can load into `policy` (same architecture)."""
        expected = {key: value.shape for key, value in policy.state_dict().items()}
        return all({key: value.shape for key, value in snapshot.weights.items()} == expected
                   for snapshot in self.snapshots)
