"""PPO self-play training, with the environment, rollout storage and updates all on the GPU.

    uv run slither-train --run-name first-run
    uv run slither-train --arena.num_worlds 256 --ppo.learning_rate 2e-4
    uv run slither-train --resume runs/first-run/checkpoints/latest.pt
"""

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from slither_gym.checkpoint import (
    AUXILIARY_LAYERS, OBSOLETE_LAYERS, without_obsolete_layers, adapt_policy_state, build_policy, config_from_dict, config_to_dict, expand_input_channels, input_widenings,
)
from slither_gym.cli import add_config_arguments, apply_config_arguments
from slither_gym.config import TrainConfig
from slither_gym.env import ROLE_NAMES, EpisodeStats, Observation, SelfPlayArena
from slither_gym.league import OpponentLeague
from slither_gym.network import Memory, forget
from slither_gym.opponents import OpponentPlayers
from slither_gym import prediction

LEAGUE_FILE = "league.pt"  # beside the checkpoints, so update_*.pt files stay small
EXPLOITER_FILE = "exploiter.pt"


class RewardScaler:
    """Divides rewards by the running std of the discounted return (per-agent returns)."""

    def __init__(self, num_agents: int, gamma: float, device: torch.device):
        self.gamma = gamma
        self.returns = torch.zeros(num_agents, device=device)
        self.count = torch.tensor(1e-4, device=device)
        self.mean = torch.zeros((), device=device)
        self.variance = torch.ones((), device=device)

    def scale(self, reward: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        self.returns = self.returns * self.gamma + reward
        self._update_statistics(self.returns)
        self.returns = self.returns.masked_fill(done, 0.0)
        return reward / torch.sqrt(self.variance + 1e-8)

    def _update_statistics(self, batch: torch.Tensor) -> None:
        batch_mean, batch_variance, batch_count = batch.mean(), batch.var(unbiased=False), batch.numel()
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        self.variance = (self.variance * self.count + batch_variance * batch_count
                         + delta**2 * self.count * batch_count / total) / total
        self.count = total

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean, "variance": self.variance}

    def load_state_dict(self, state: dict) -> None:
        self.count, self.mean, self.variance = state["count"], state["mean"], state["variance"]


class EpisodeStatsAccumulator:
    """Sums finished-life statistics on the GPU; read them once per log interval."""

    def __init__(self, device: torch.device):
        self.device = device
        self.reset()

    def reset(self) -> None:
        zero = lambda: torch.zeros((), device=self.device)
        self.count, self.score, self.growth, self.length, self.kills = zero(), zero(), zero(), zero(), zero()
        self.prey_score, self.corpse_eaten = zero(), zero()
        self.best_score = zero()
        self.deaths_by_role = torch.zeros(len(ROLE_NAMES), device=self.device)

    def add(self, stats: EpisodeStats) -> None:
        finished = stats.finished.float()
        self.count += finished.sum()
        self.score += (stats.final_score * finished).sum()
        self.growth += (stats.growth * finished).sum()
        self.length += (stats.length * finished).sum()
        self.kills += (stats.kills * finished).sum()
        self.prey_score += (stats.prey_score * finished).sum()
        self.corpse_eaten += (stats.corpse_eaten * finished).sum()
        self.best_score = torch.maximum(self.best_score, (stats.final_score * finished).max())
        self.deaths_by_role += torch.bincount(stats.killed_by_role.flatten(), finished.flatten(), len(ROLE_NAMES))

    def summary(self) -> dict[str, float]:
        count = max(self.count.item(), 1.0)
        summary = {
            "episodes": self.count.item(),
            "episode/final_score": self.score.item() / count,
            "episode/growth": self.growth.item() / count,
            "episode/length": self.length.item() / count,
            "episode/kills": self.kills.item() / count,
            "episode/prey_score": self.prey_score.item() / count,
            "episode/corpse_eaten": self.corpse_eaten.item() / count,
            "episode/best_score": self.best_score.item(),
        }
        for role, deaths in zip(ROLE_NAMES, self.deaths_by_role.tolist()):
            summary[f"death_cause/{role}"] = deaths / count
        return summary


@dataclass
class Rollout:
    grid: torch.Tensor
    scalars: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    starts: torch.Tensor  # first decision of a new life, where memory resets
    memory: Memory | None = None  # what each learner remembered before the rollout
    prediction_target: torch.Tensor | None = None  # (T, N, cells) where other heads went next
    has_prediction_target: torch.Tensor | None = None  # (T, N)
    advantages: torch.Tensor | None = None
    returns: torch.Tensor | None = None

    @classmethod
    def allocate(cls, steps: int, agents: int, observation: Observation, device: torch.device) -> "Rollout":
        grid_shape, scalar_shape = observation.grid.shape[2:], observation.scalars.shape[2:]
        empty = lambda *shape, dtype=torch.float32: torch.zeros((steps, agents, *shape), dtype=dtype, device=device)
        return cls(
            grid=empty(*grid_shape, dtype=torch.uint8), scalars=empty(*scalar_shape),
            actions=empty(2, dtype=torch.long), log_probs=empty(), values=empty(),
            rewards=empty(), dones=empty(dtype=torch.bool), starts=empty(dtype=torch.bool),
        )

    def segments(self, sequences: bool) -> "Segments":
        """Training data cut along dim 1. With `sequences`, each learner's whole rollout is one
        segment, in order, so memory can be replayed; otherwise every decision is its own."""
        fields = (self.grid, self.scalars, self.actions, self.starts, self.log_probs, self.values,
                  self.advantages, self.returns, self.prediction_target, self.has_prediction_target)
        if sequences:
            return Segments(*fields, memory=self.memory)
        flat = lambda tensor: None if tensor is None else tensor.flatten(0, 1).unsqueeze(0)
        return Segments(*(flat(tensor) for tensor in fields), memory=None)


@dataclass
class Segments:
    """(T, N, ...) tensors: N segments of T consecutive decisions."""

    grid: torch.Tensor
    scalars: torch.Tensor
    actions: torch.Tensor
    starts: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    prediction_target: torch.Tensor | None
    has_prediction_target: torch.Tensor | None
    memory: Memory | None

    @property
    def length(self) -> int:
        return self.actions.shape[0]

    @property
    def count(self) -> int:
        return self.actions.shape[1]

    def select(self, index: torch.Tensor) -> "Segments":
        memory = None if self.memory is None else (self.memory[0][index], self.memory[1][index])
        tensors = (self.grid, self.scalars, self.actions, self.starts, self.log_probs, self.values,
                   self.advantages, self.returns, self.prediction_target, self.has_prediction_target)
        return Segments(*(None if tensor is None else tensor[:, index] for tensor in tensors), memory=memory)


class PPOTrainer:
    def __init__(self, config: TrainConfig, run_dir: Path, device: torch.device, compile: bool):
        self.config = config
        self.ppo = config.ppo
        self.run_dir = run_dir
        self.device = device

        self.env = SelfPlayArena(config, device, compile=compile)
        self.learners_per_world = config.arena.learner_snakes_per_world
        self.num_agents = config.arena.num_worlds * self.learners_per_world

        self.policy = build_policy(config).to(device).to(memory_format=torch.channels_last)
        self.uses_memory = config.network.memory_size > 0
        self.predicts_opponents = config.network.opponent_prediction
        self.learner_slots = torch.arange(config.arena.learner_snakes_per_world, device=device)
        self.learner_memory = self.policy.initial_memory(self.num_agents, device)
        self.optimizer = self._new_optimizer()
        # Static shapes: each batch size (learners, opponents, minibatch) gets specialised kernels.
        maybe_compile = (lambda fn: torch.compile(fn, dynamic=False)) if compile else (lambda fn: fn)
        self._policy_act = maybe_compile(self.policy.act)
        self._policy_evaluate = maybe_compile(self.policy.evaluate)
        self.league = OpponentLeague(self.ppo)
        self.league.add(self.policy, update=0)
        self.opponents = OpponentPlayers(self.policy, config, device, maybe_compile)
        self.league_rng = random.Random(self.ppo.seed)
        self.win_rate_against_league = float("nan")
        self.reward_scaler = RewardScaler(self.num_agents, self.ppo.gamma, device)
        self.episode_stats = EpisodeStatsAccumulator(device)

        self.steps_per_update = self.ppo.rollout_length * self.num_agents
        self.num_updates = max(1, self.ppo.total_steps // self.steps_per_update)
        self.update = 0
        self.global_step = 0
        self.writer = SummaryWriter(str(run_dir))
        self.observation: Observation | None = None
        self.exploiter = None
        if config.exploiter.worlds:
            from slither_gym.exploiters import ExploiterProgram  # it builds trainers of its own

            self.exploiter = ExploiterProgram(self, compile)

    def _new_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            self.policy.parameters(), lr=self.ppo.learning_rate, eps=1e-5, fused=self.device.type == "cuda"
        )

    def reset_optimizer(self) -> None:
        self.optimizer = self._new_optimizer()

    # ------------------------------------------------------------------ persistence

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": config_to_dict(self.config),
            "update": self.update,
            "global_step": self.global_step,
            "reward_scaler": self.reward_scaler.state_dict(),
        }, path)

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        saved = config_from_dict(checkpoint["config"])
        self._index_optimizer_state_like_this_policy(checkpoint["optimizer"], list(checkpoint["model"]))
        checkpoint["model"] = without_obsolete_layers(checkpoint["model"])
        if saved.observation != self.config.observation:
            self._adapt_to_wider_input(checkpoint, saved.observation)
        self._load_policy_weights(checkpoint["model"], grown=saved.network != self.config.network)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.update = checkpoint["update"]
        self.global_step = checkpoint["global_step"]
        self.reward_scaler.load_state_dict(checkpoint["reward_scaler"])
        self._load_league(path.parent / LEAGUE_FILE, saved)
        if self.exploiter:
            self.exploiter.restore(path.parent / EXPLOITER_FILE, saved)

    def _index_optimizer_state_like_this_policy(self, optimizer: dict, saved_names: list[str]) -> None:
        """Re-key Adam's per-parameter state from the checkpoint's parameter order (`saved_names`,
        its weights' names in order) to this policy's.

        Optimizer state is indexed by position, and layers added to a grown network (residual
        blocks, memory) shift the positions of the ones after them. Added layers start fresh;
        replaced ones (OBSOLETE_LAYERS) lose their state.
        """
        names = [name for name, _ in self.policy.named_parameters()]
        if saved_names == names:
            return
        dropped = {name for name in saved_names if name not in names and not name.startswith(OBSOLETE_LAYERS)}
        if dropped:
            raise ValueError(f"this policy lacks layers the checkpoint has: {sorted(dropped)}")
        optimizer["state"] = {names.index(saved_names[index]): state for index, state in optimizer["state"].items()
                              if saved_names[index] in names}
        optimizer["param_groups"][0]["params"] = list(range(len(names)))

    def _load_policy_weights(self, state: dict, grown: bool) -> None:
        """Load trained weights. Layers the checkpoint lacks keep this policy's fresh weights: added
        layers of a grown network start silent (zeroed residual refinements and memory output), so
        it plays as trained, and replaced auxiliary layers start afresh."""
        fresh = self.policy.state_dict()
        unexpected = set(state) - set(fresh)
        if unexpected:
            raise RuntimeError(f"checkpoint has weights this policy lacks: {sorted(unexpected)}")
        added = sorted(set(fresh) - set(state))
        if not grown and any(not key.startswith(AUXILIARY_LAYERS) for key in added):
            raise RuntimeError(f"checkpoint lacks weights this policy has: {added}")
        self.policy.load_state_dict({**fresh, **state})
        if added:
            print(f"added {len(added)} tensors ({', '.join(sorted({key.rsplit('.', 2)[0] for key in added}))}), "
                  f"starting fresh", flush=True)

    def _load_league(self, path: Path, saved: TrainConfig) -> None:
        """Restore the run's league, grown to this policy's architecture like the checkpoint itself.
        Without a saved league, start one from the learner."""
        self.league = OpponentLeague(self.ppo)
        if not path.exists():
            self.league.add(self.policy, self.update)
            return
        self.league.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        if not self.league.fits(self.policy):
            for snapshot in self.league.snapshots:
                snapshot.weights = self.grown_weights(snapshot.weights, saved)
            print("grew the league's snapshots to this policy's architecture", flush=True)
        print(f"restored a league of {len(self.league.snapshots)} snapshots", flush=True)

    def grown_weights(self, state: dict, saved: TrainConfig) -> dict:
        """Weights saved for `saved`'s architecture, adapted to this policy's: added inputs get zero
        weights and added layers start as a fresh policy's do (silent), so they act as they did."""
        state = without_obsolete_layers(state)
        if saved.observation != self.config.observation:
            state = adapt_policy_state(state, saved.observation, self.config.observation)
        fresh = build_policy(self.config).state_dict()
        unexpected = set(state) - set(fresh)
        if unexpected:
            raise RuntimeError(f"saved weights have layers this policy lacks: {sorted(unexpected)}")
        return {**fresh, **{key: value.cpu() for key, value in state.items()}}

    def _adapt_to_wider_input(self, checkpoint: dict, saved_observation) -> None:
        """Widen a checkpoint's input weights and their Adam moments in place to this run's inputs.

        New inputs' moments start at zero for the mean and at the old inputs' average for the
        variance, so their first updates are normal-sized rather than lr / eps.
        """
        wanted = self.config.observation
        checkpoint["model"] = adapt_policy_state(checkpoint["model"], saved_observation, wanted)
        names = [name for name, _ in self.policy.named_parameters()]
        for name, (input_map, width) in input_widenings(saved_observation, wanted).items():
            weight = self.policy.get_parameter(name)
            moments = checkpoint["optimizer"]["state"][names.index(name)]
            variance = moments["exp_avg_sq"]
            widened = {
                "exp_avg": expand_input_channels(moments["exp_avg"], input_map, width),
                "exp_avg_sq": expand_input_channels(variance, input_map, width, fill=variance.mean().item()),
            }
            for key, moment in widened.items():
                # Fused Adam needs each moment in its parameter's memory layout (channels_last here).
                moments[key] = torch.empty_like(weight).copy_(moment)
            print(f"widened {name} from {len(input_map)} to {width} inputs", flush=True)

    # ------------------------------------------------------------------ main loop

    def train(self) -> None:
        while self.update < self.num_updates:
            started = time.perf_counter()
            metrics = self.run_update()
            if self.exploiter:
                metrics.update(self.exploiter.step())
            metrics["time/steps_per_second"] = self.steps_per_update / (time.perf_counter() - started)
            self.record(metrics)
            self._print_progress(metrics)
            if self.update % self.ppo.checkpoint_interval == 0:
                self._save_periodic_checkpoint()
        self._save_periodic_checkpoint()
        self.writer.close()

    def run_update(self) -> dict[str, float]:
        """Collect one rollout and learn from it. Returns the update's metrics."""
        if self.observation is None:
            self.observation = self.env.reset()
            self.opponents.choose(self.league, self.league_rng)
        started = time.perf_counter()
        self._set_learning_rate()
        rollout, self.observation = self._collect_rollout(self.observation)
        rollout_seconds = time.perf_counter() - started
        metrics = self._optimize(rollout)
        self.update += 1
        self.global_step += self.steps_per_update
        metrics["time/rollout_s"] = rollout_seconds
        metrics.update(self._manage_opponents())
        metrics.update(self.episode_stats.summary())
        self.episode_stats.reset()
        return metrics

    def record(self, metrics: dict[str, float]) -> None:
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, self.global_step)

    def _set_learning_rate(self) -> None:
        fraction_left = 1.0 - self.update / self.num_updates if self.ppo.anneal_lr else 1.0
        for group in self.optimizer.param_groups:
            group["lr"] = self.ppo.learning_rate * fraction_left

    def _manage_opponents(self) -> dict[str, float]:
        if self.update % self.ppo.snapshot_interval == 0:
            self.league.add(self.policy, self.update)
        if self.update % self.ppo.opponent_refresh_interval:
            return {}
        win_rate = self.opponents.choose(self.league, self.league_rng)
        metrics = {"league/snapshots": float(len(self.league.snapshots))}
        if win_rate is not None:
            metrics["league/win_rate"] = self.win_rate_against_league = win_rate
        return metrics

    def _save_periodic_checkpoint(self) -> None:
        checkpoints = self.run_dir / "checkpoints"
        self.save_checkpoint(checkpoints / "latest.pt")
        self.save_checkpoint(checkpoints / f"update_{self.update:06d}.pt")
        torch.save(self.league.state_dict(), checkpoints / LEAGUE_FILE)
        if self.exploiter:
            torch.save(self.exploiter.state_dict(), checkpoints / EXPLOITER_FILE)

    # ------------------------------------------------------------------ rollout

    @torch.no_grad()
    def _collect_rollout(self, observation: Observation) -> tuple[Rollout, Observation]:
        learners = self.learners_per_world
        rollout = Rollout.allocate(self.ppo.rollout_length, self.num_agents, observation, self.device)
        rollout.memory = _detached_copy(self.learner_memory)
        frames = self._frame_log() if self.predicts_opponents else None
        self.policy.eval()
        for step in range(self.ppo.rollout_length):
            if frames is not None:
                frames.record(step, self.env.arena.snapshot(), self.env.life, self.learner_slots, self.config.observation)
            learner_obs = observation.slots(0, learners).flatten()
            with _autocast(self.device):
                actions, log_probs, values, self.learner_memory = self._policy_act(
                    learner_obs.grid, learner_obs.scalars, self.learner_memory
                )
                all_actions = self._with_opponent_actions(actions, observation)
            outcome = self.env.advance(all_actions)
            self.opponents.observe(outcome.events)
            next_observation, reward, done, stats = self.env.observe(), outcome.reward, outcome.events.died, outcome.stats

            learner_reward = reward[:, :learners].flatten()
            learner_done = done[:, :learners].flatten()
            self.learner_memory = forget(self.learner_memory, learner_done)
            if step + 1 < self.ppo.rollout_length:
                rollout.starts[step + 1] = learner_done
            rollout.grid[step] = learner_obs.grid
            rollout.scalars[step] = learner_obs.scalars
            rollout.actions[step] = actions
            rollout.log_probs[step] = log_probs
            rollout.values[step] = values
            rollout.rewards[step] = (
                self.reward_scaler.scale(learner_reward, learner_done) if self.ppo.normalize_rewards else learner_reward
            )
            rollout.dones[step] = learner_done
            self.episode_stats.add(stats)
            observation = next_observation

        learner_obs = observation.slots(0, learners).flatten()
        with _autocast(self.device):
            _, _, last_value, _ = self._policy_act(learner_obs.grid, learner_obs.scalars, self.learner_memory)
        self._compute_advantages(rollout, last_value)
        if frames is not None:
            rollout.prediction_target, rollout.has_prediction_target = prediction.targets(
                frames, self.ppo.prediction_horizon
            )
        return rollout, observation

    def _frame_log(self) -> "prediction.FrameLog":
        arena = self.config.arena
        return prediction.FrameLog.allocate(self.ppo.rollout_length, arena.num_worlds, self.learners_per_world,
                                            arena.snakes_per_world, self.device)

    def _with_opponent_actions(self, learner_actions: torch.Tensor, observation: Observation) -> torch.Tensor:
        worlds, learners = self.config.arena.num_worlds, self.learners_per_world
        learner_actions = learner_actions.view(worlds, learners, 2)
        if self.config.arena.opponent_snakes_per_world == 0:
            return learner_actions
        return torch.cat((learner_actions, self.opponents.act(observation)), dim=1)

    def _compute_advantages(self, rollout: Rollout, last_value: torch.Tensor) -> None:
        gamma, gae_lambda = self.ppo.gamma, self.ppo.gae_lambda
        advantages = torch.zeros_like(rollout.rewards)
        running = torch.zeros_like(last_value)
        next_value = last_value
        for step in reversed(range(self.ppo.rollout_length)):
            continuing = (~rollout.dones[step]).float()
            delta = rollout.rewards[step] + gamma * next_value * continuing - rollout.values[step]
            running = delta + gamma * gae_lambda * continuing * running
            advantages[step] = running
            next_value = rollout.values[step]
        rollout.advantages = advantages
        rollout.returns = advantages + rollout.values

    # ------------------------------------------------------------------ optimisation

    def _optimize(self, rollout: Rollout) -> dict[str, float]:
        self.policy.train()
        # With memory, minibatches hold whole learner rollouts so the LSTM replays them in order.
        segments = rollout.segments(sequences=self.uses_memory)
        segments_per_batch = max(1, self.ppo.minibatch_size // segments.length)

        totals = torch.zeros(7, device=self.device)
        minibatches = 0
        for _ in range(self.ppo.epochs):
            order = torch.randperm(segments.count, device=self.device)
            for batch in order.split(segments_per_batch):
                totals += self._optimize_minibatch(segments.select(batch))
                minibatches += 1

        policy_loss, value_loss, entropy, approx_kl, clip_fraction, grad_norm, prediction_loss = (
            totals / minibatches
        ).tolist()
        returns, old_values = rollout.returns, rollout.values
        explained_variance = 1.0 - (returns - old_values).var() / returns.var().clamp_min(1e-8)
        return {
            "loss/policy": policy_loss, "loss/value": value_loss, "loss/entropy": entropy,
            "loss/approx_kl": approx_kl, "loss/clip_fraction": clip_fraction, "loss/grad_norm": grad_norm,
            "loss/explained_variance": explained_variance.item(),
            "loss/prediction": prediction_loss,
            **self._trap_rates(),
            "rollout/reward_mean": rollout.rewards.mean().item(),
            "rollout/boost_rate": rollout.actions[..., 1].float().mean().item(),
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    def _trap_rates(self) -> dict[str, float]:
        """Share of learner decisions spent trapped (80%+ enclosed) and trapping someone, then reset."""
        decisions, trapped, trapping = self.env.trap_tally.tolist()
        friendly_kills, giant_kills = self.env.friendly_kills.item(), self.env.giant_kills.item()
        self.env.trap_tally.zero_()
        self.env.friendly_kills.zero_()
        self.env.giant_kills.zero_()
        rates = {"rollout/friendly_kills": friendly_kills, "rollout/giant_kills": giant_kills}
        if decisions:
            rates.update({"rollout/trapped": trapped / decisions, "rollout/trapping": trapping / decisions})
        teamed, distance, within = self.env.team_tally.tolist()
        self.env.team_tally.zero_()
        if teamed:
            rates.update({"rollout/teammate_distance": distance / teamed, "rollout/with_teammate": within / teamed})
        return rates

    def _optimize_minibatch(self, batch: Segments):
        ppo = self.ppo
        with _autocast(self.device):
            log_probs, entropy, values, predicted = self._policy_evaluate(
                batch.grid, batch.scalars, batch.actions, batch.starts, batch.memory
            )
        old_log_probs, old_values, returns = batch.log_probs, batch.values, batch.returns
        advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)
        log_ratio = log_probs - old_log_probs
        ratio = log_ratio.exp()
        policy_loss = torch.max(
            -advantages * ratio, -advantages * ratio.clamp(1 - ppo.clip_coef, 1 + ppo.clip_coef)
        ).mean()
        clipped_values = old_values + (values - old_values).clamp(-ppo.value_clip_coef, ppo.value_clip_coef)
        value_loss = 0.5 * torch.max((values - returns) ** 2, (clipped_values - returns) ** 2).mean()
        entropy_mean = entropy.mean()
        loss = policy_loss + ppo.value_coef * value_loss - ppo.entropy_coef * entropy_mean
        prediction_loss = torch.zeros((), device=self.device)
        if predicted is not None:
            prediction_loss = prediction.prediction_loss(predicted, batch.prediction_target,
                                                         batch.has_prediction_target)
            loss = loss + ppo.prediction_coef * prediction_loss

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), ppo.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1) - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > ppo.clip_coef).float().mean()
        return torch.stack((policy_loss, value_loss, entropy_mean, approx_kl, clip_fraction, grad_norm,
                            prediction_loss)).detach()

    # ------------------------------------------------------------------ logging

    def _print_progress(self, metrics: dict[str, float]) -> None:
        exploiter = self.exploiter.progress() if self.exploiter else ""
        if "rollout/giant_kills" in metrics:
            exploiter = f" | giant kills {metrics['rollout/giant_kills']:.0f}" + exploiter
        if "rollout/teammate_distance" in metrics:
            exploiter = (f" | teammate {metrics['rollout/teammate_distance']:.0f} away, "
                         f"{metrics['rollout/with_teammate']:.0%} close" + exploiter)
        if "rollout/trapped" in metrics:
            exploiter = (f" | trapped {metrics['rollout/trapped']:.1%} trapping {metrics['rollout/trapping']:.1%}"
                         + exploiter)
        print(
            f"update {self.update:5d} | steps {self.global_step / 1e6:8.2f}M | "
            f"sps {metrics['time/steps_per_second']:7.0f} | "
            f"score {metrics['episode/final_score']:7.1f} growth {metrics['episode/growth']:7.1f} "
            f"best {metrics['episode/best_score']:7.0f} | len {metrics['episode/length']:6.1f} | "
            f"kills {metrics['episode/kills']:.3f} prey {metrics['episode/prey_score']:6.0f} corpse {metrics['episode/corpse_eaten']:5.0f} | boost {metrics['rollout/boost_rate']:.2f} | "
            f"ent {metrics['loss/entropy']:.2f} kl {metrics['loss/approx_kl']:.4f} "
            f"ev {metrics['loss/explained_variance']:.2f} | vs league {self.win_rate_against_league:.0%}{exploiter}",
            flush=True,
        )


def _detached_copy(memory: Memory | None) -> Memory | None:
    return None if memory is None else (memory[0].detach().float().clone(), memory[1].detach().float().clone())


def _autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from (its config is the base)")
    parser.add_argument("--no-compile", action="store_true", help="run the simulator and network eagerly (slower)")
    add_config_arguments(parser)
    args = parser.parse_args(argv)

    base_config = TrainConfig()
    if args.resume:
        base_config = config_from_dict(torch.load(args.resume, map_location="cpu", weights_only=False)["config"])
    config = apply_config_arguments(args, base_config)

    torch.manual_seed(config.ppo.seed)
    random.seed(config.ppo.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device)
    trainer = PPOTrainer(config, Path(args.runs_dir) / args.run_name, device,
                         compile=device.type == "cuda" and not args.no_compile)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    print(f"{trainer.num_agents} learner agents, {trainer.steps_per_update} samples/update, "
          f"logging to {trainer.run_dir}", flush=True)
    trainer.train()


if __name__ == "__main__":
    main()
