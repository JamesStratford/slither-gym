"""The opponent slots during training: a different league snapshot for each group of worlds."""

import copy
import random
from collections.abc import Callable

import torch

from slither_gym.config import TrainConfig
from slither_gym.env import Observation
from slither_gym.league import OpponentLeague, Snapshot
from slither_gym.network import ActorCritic, forget
from slither_gym.sim import DecisionEvents


class OpponentPlayers:
    """Plays every world's opponent slots. Worlds are split into groups, and each group plays one
    frozen snapshot with its own network and memory, so several past styles are met at once."""

    def __init__(self, policy: ActorCritic, config: TrainConfig, device: torch.device,
                 compile_function: Callable = lambda function: function):
        arena = config.arena
        self.learners, self.per_world = arena.learner_snakes_per_world, arena.opponent_snakes_per_world
        self.groups = config.ppo.opponent_groups if self.per_world else 0
        if self.groups and arena.num_worlds % self.groups:
            raise ValueError(f"{arena.num_worlds} worlds don't split into {self.groups} opponent groups")
        self.worlds_per_group = arena.num_worlds // self.groups if self.groups else 0
        self.device = device
        self.networks = [copy.deepcopy(policy).eval() for _ in range(self.groups)]
        self._act = [compile_function(network.act) for network in self.networks]
        self.memory = [self._fresh_memory(network) for network in self.networks]
        self.playing: list[Snapshot | None] = [None] * self.groups
        self.results = torch.zeros(self.groups, 2, device=device)  # learner kills, opponent kills

    def choose(self, league: OpponentLeague, rng: random.Random) -> float | None:
        """Credit the finished matchups to their snapshots, then pick a new snapshot per group.

        Returns the learner's share of kills against the outgoing opponents, if there were any.
        """
        results = self.results.tolist()
        for group, snapshot in enumerate(self.playing):
            if snapshot is not None:
                snapshot.record(*results[group])
            incoming = league.pick(rng)
            self.networks[group].load_state_dict(incoming.weights)
            self.playing[group] = incoming
            self.memory[group] = self._fresh_memory(self.networks[group])
        self.results.zero_()
        learner_kills, opponent_kills = (sum(column) for column in zip(*results)) if results else (0.0, 0.0)
        total = learner_kills + opponent_kills
        return learner_kills / total if total else None

    def act(self, observation: Observation) -> torch.Tensor:
        """Actions (worlds, opponents per world, 2) for the opponent slots."""
        opponents = observation.slots(self.learners, self.learners + self.per_world)
        actions = []
        for group in range(self.groups):
            worlds = self._worlds(group)
            flat = Observation(opponents.grid[worlds], opponents.scalars[worlds]).flatten()
            chosen, _, _, self.memory[group] = self._act[group](flat.grid, flat.scalars, self.memory[group])
            actions.append(chosen.view(self.worlds_per_group, self.per_world, 2))
        return torch.cat(actions)

    def observe(self, events: DecisionEvents) -> None:
        """Tally kills between learners and opponents, and clear the memory of opponents that died."""
        if not self.groups:
            return
        slot = torch.arange(events.died.shape[1], device=self.device)
        is_learner = slot < self.learners
        is_opponent = (slot >= self.learners) & (slot < self.learners + self.per_world)
        killer = events.killed_by
        by_learner = (killer >= 0) & (killer < self.learners)
        by_opponent = (killer >= self.learners) & (killer < self.learners + self.per_world)
        learner_kills = (events.died & is_opponent & by_learner).sum(1)
        opponent_kills = (events.died & is_learner & by_opponent).sum(1)
        per_world = torch.stack((learner_kills, opponent_kills), dim=1).float()
        self.results += per_world.view(self.groups, self.worlds_per_group, 2).sum(1)
        opponent_died = events.died[:, self.learners:self.learners + self.per_world]
        for group in range(self.groups):
            self.memory[group] = forget(self.memory[group], opponent_died[self._worlds(group)].flatten())

    def _worlds(self, group: int) -> slice:
        return slice(group * self.worlds_per_group, (group + 1) * self.worlds_per_group)

    def _fresh_memory(self, network: ActorCritic):
        return network.initial_memory(self.worlds_per_group * self.per_world, self.device)
