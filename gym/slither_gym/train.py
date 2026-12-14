"""PPO self-play training, with the environment, rollout storage and updates all on the GPU.

    uv run slither-train --run-name first-run
    uv run slither-train --arena.num_worlds 256 --ppo.learning_rate 2e-4
    uv run slither-train --resume runs/first-run/checkpoints/latest.pt
"""

import argparse
import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from slither_gym.checkpoint import (
    INPUT_WEIGHT, adapt_policy_state, build_policy, config_from_dict, config_to_dict, expand_input_channels,
    input_channel_map,
)
from slither_gym.cli import add_config_arguments, apply_config_arguments
from slither_gym.config import TrainConfig
from slither_gym.env import ROLE_NAMES, EpisodeStats, Observation, SelfPlayArena
from slither_gym.network import ActorCritic
from slither_gym.observation import observation_channels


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


class OpponentPool:
    """Frozen past policies that the opponent slots play as."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.snapshots: list[dict] = []

    def add(self, policy: ActorCritic) -> None:
        self.snapshots.append({key: value.detach().cpu().clone() for key, value in policy.state_dict().items()})
        self.snapshots = self.snapshots[-self.capacity:]

    def load_random_into(self, opponent: ActorCritic) -> None:
        opponent.load_state_dict(random.choice(self.snapshots))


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
    advantages: torch.Tensor | None = None
    returns: torch.Tensor | None = None

    @classmethod
    def allocate(cls, steps: int, agents: int, observation: Observation, device: torch.device) -> "Rollout":
        grid_shape, scalar_shape = observation.grid.shape[2:], observation.scalars.shape[2:]
        empty = lambda *shape, dtype=torch.float32: torch.zeros((steps, agents, *shape), dtype=dtype, device=device)
        return cls(
            grid=empty(*grid_shape, dtype=torch.uint8), scalars=empty(*scalar_shape),
            actions=empty(2, dtype=torch.long), log_probs=empty(), values=empty(),
            rewards=empty(), dones=empty(dtype=torch.bool),
        )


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
        self.opponent = copy.deepcopy(self.policy).eval()
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.ppo.learning_rate, eps=1e-5, fused=device.type == "cuda"
        )
        # Static shapes: each batch size (learners, opponents, minibatch) gets specialised kernels.
        maybe_compile = (lambda fn: torch.compile(fn, dynamic=False)) if compile else (lambda fn: fn)
        self._policy_act = maybe_compile(self.policy.act)
        self._policy_evaluate = maybe_compile(self.policy.evaluate)
        self._opponent_act = maybe_compile(self.opponent.act)
        self.opponent_pool = OpponentPool(self.ppo.opponent_pool_size)
        self.opponent_pool.add(self.policy)
        self.reward_scaler = RewardScaler(self.num_agents, self.ppo.gamma, device)
        self.episode_stats = EpisodeStatsAccumulator(device)

        self.steps_per_update = self.ppo.rollout_length * self.num_agents
        self.num_updates = max(1, self.ppo.total_steps // self.steps_per_update)
        self.update = 0
        self.global_step = 0
        self.writer = SummaryWriter(str(run_dir))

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
        saved_observation = config_from_dict(checkpoint["config"]).observation
        if saved_observation != self.config.observation:
            self._adapt_to_wider_input(checkpoint, saved_observation)
        self.policy.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.update = checkpoint["update"]
        self.global_step = checkpoint["global_step"]
        self.reward_scaler.load_state_dict(checkpoint["reward_scaler"])
        self.opponent_pool.add(self.policy)

    def _adapt_to_wider_input(self, checkpoint: dict, saved_observation) -> None:
        """Widen a checkpoint's input layer and its Adam moments in place to this run's channels.

        New channels' moments start at zero for the mean and at the old channels' average for
        the variance, so their first updates are normal-sized rather than lr / eps.
        """
        wanted = self.config.observation
        checkpoint["model"] = adapt_policy_state(checkpoint["model"], saved_observation, wanted)
        channel_map = input_channel_map(saved_observation, wanted)
        channels = observation_channels(wanted)
        names = [name for name, _ in self.policy.named_parameters()]
        weight = self.policy.get_parameter(INPUT_WEIGHT)
        moments = checkpoint["optimizer"]["state"][names.index(INPUT_WEIGHT)]
        variance = moments["exp_avg_sq"]
        widened = {
            "exp_avg": expand_input_channels(moments["exp_avg"], channel_map, channels),
            "exp_avg_sq": expand_input_channels(variance, channel_map, channels, fill=variance.mean().item()),
        }
        for key, moment in widened.items():
            # Fused Adam needs each moment in its parameter's memory layout (channels_last here).
            moments[key] = torch.empty_like(weight).copy_(moment)
        print(f"widened the checkpoint's input from {len(channel_map)} to {channels} channels", flush=True)

    # ------------------------------------------------------------------ main loop

    def train(self) -> None:
        observation = self.env.reset()
        self.opponent_pool.load_random_into(self.opponent)
        while self.update < self.num_updates:
            started = time.perf_counter()
            self._set_learning_rate()
            rollout, observation = self._collect_rollout(observation)
            rollout_seconds = time.perf_counter() - started
            metrics = self._optimize(rollout)
            self.update += 1
            self.global_step += self.steps_per_update
            metrics["time/rollout_s"] = rollout_seconds
            metrics["time/steps_per_second"] = self.steps_per_update / (time.perf_counter() - started)
            self._log(metrics)
            self._manage_opponents()
            if self.update % self.ppo.checkpoint_interval == 0:
                self._save_periodic_checkpoint()
        self._save_periodic_checkpoint()
        self.writer.close()

    def _set_learning_rate(self) -> None:
        fraction_left = 1.0 - self.update / self.num_updates if self.ppo.anneal_lr else 1.0
        for group in self.optimizer.param_groups:
            group["lr"] = self.ppo.learning_rate * fraction_left

    def _manage_opponents(self) -> None:
        if self.update % self.ppo.snapshot_interval == 0:
            self.opponent_pool.add(self.policy)
        if self.update % self.ppo.opponent_refresh_interval == 0:
            self.opponent_pool.load_random_into(self.opponent)

    def _save_periodic_checkpoint(self) -> None:
        checkpoints = self.run_dir / "checkpoints"
        self.save_checkpoint(checkpoints / "latest.pt")
        self.save_checkpoint(checkpoints / f"update_{self.update:06d}.pt")

    # ------------------------------------------------------------------ rollout

    @torch.no_grad()
    def _collect_rollout(self, observation: Observation) -> tuple[Rollout, Observation]:
        learners = self.learners_per_world
        rollout = Rollout.allocate(self.ppo.rollout_length, self.num_agents, observation, self.device)
        self.policy.eval()
        for step in range(self.ppo.rollout_length):
            learner_obs = observation.slots(0, learners).flatten()
            with _autocast(self.device):
                actions, log_probs, values = self._policy_act(learner_obs.grid, learner_obs.scalars)
                all_actions = self._with_opponent_actions(actions, observation)
            next_observation, reward, done, stats = self.env.step(all_actions)

            learner_reward = reward[:, :learners].flatten()
            learner_done = done[:, :learners].flatten()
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
            _, _, last_value = self._policy_act(learner_obs.grid, learner_obs.scalars)
        self._compute_advantages(rollout, last_value)
        return rollout, observation

    def _with_opponent_actions(self, learner_actions: torch.Tensor, observation: Observation) -> torch.Tensor:
        worlds, learners = self.config.arena.num_worlds, self.learners_per_world
        learner_actions = learner_actions.view(worlds, learners, 2)
        opponents = self.config.arena.opponent_snakes_per_world
        if opponents == 0:
            return learner_actions
        opponent_obs = observation.slots(learners, learners + opponents).flatten()
        opponent_actions, _, _ = self._opponent_act(opponent_obs.grid, opponent_obs.scalars)
        return torch.cat((learner_actions, opponent_actions.view(worlds, opponents, 2)), dim=1)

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
        flat = lambda tensor: tensor.flatten(0, 1)
        grid, scalars, actions = flat(rollout.grid), flat(rollout.scalars), flat(rollout.actions)
        old_log_probs, old_values = flat(rollout.log_probs), flat(rollout.values)
        advantages, returns = flat(rollout.advantages), flat(rollout.returns)

        totals = torch.zeros(6, device=self.device)
        minibatches = 0
        for _ in range(self.ppo.epochs):
            order = torch.randperm(grid.shape[0], device=self.device)
            for batch in order.split(self.ppo.minibatch_size):
                totals += self._optimize_minibatch(
                    grid[batch], scalars[batch], actions[batch], old_log_probs[batch],
                    old_values[batch], advantages[batch], returns[batch],
                )
                minibatches += 1

        policy_loss, value_loss, entropy, approx_kl, clip_fraction, grad_norm = (totals / minibatches).tolist()
        explained_variance = 1.0 - (returns - old_values).var() / returns.var().clamp_min(1e-8)
        return {
            "loss/policy": policy_loss, "loss/value": value_loss, "loss/entropy": entropy,
            "loss/approx_kl": approx_kl, "loss/clip_fraction": clip_fraction, "loss/grad_norm": grad_norm,
            "loss/explained_variance": explained_variance.item(),
            "rollout/reward_mean": rollout.rewards.mean().item(),
            "rollout/boost_rate": rollout.actions[..., 1].float().mean().item(),
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    def _optimize_minibatch(self, grid, scalars, actions, old_log_probs, old_values, advantages, returns):
        ppo = self.ppo
        with _autocast(self.device):
            log_probs, entropy, values = self._policy_evaluate(grid, scalars, actions)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        log_ratio = log_probs - old_log_probs
        ratio = log_ratio.exp()
        policy_loss = torch.max(
            -advantages * ratio, -advantages * ratio.clamp(1 - ppo.clip_coef, 1 + ppo.clip_coef)
        ).mean()
        clipped_values = old_values + (values - old_values).clamp(-ppo.value_clip_coef, ppo.value_clip_coef)
        value_loss = 0.5 * torch.max((values - returns) ** 2, (clipped_values - returns) ** 2).mean()
        entropy_mean = entropy.mean()
        loss = policy_loss + ppo.value_coef * value_loss - ppo.entropy_coef * entropy_mean

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), ppo.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1) - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > ppo.clip_coef).float().mean()
        return torch.stack((policy_loss, value_loss, entropy_mean, approx_kl, clip_fraction, grad_norm)).detach()

    # ------------------------------------------------------------------ logging

    def _log(self, metrics: dict[str, float]) -> None:
        metrics.update(self.episode_stats.summary())
        self.episode_stats.reset()
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, self.global_step)
        print(
            f"update {self.update:5d} | steps {self.global_step / 1e6:8.2f}M | "
            f"sps {metrics['time/steps_per_second']:7.0f} | "
            f"score {metrics['episode/final_score']:7.1f} growth {metrics['episode/growth']:7.1f} "
            f"best {metrics['episode/best_score']:7.0f} | len {metrics['episode/length']:6.1f} | "
            f"kills {metrics['episode/kills']:.3f} prey {metrics['episode/prey_score']:6.0f} corpse {metrics['episode/corpse_eaten']:5.0f} | boost {metrics['rollout/boost_rate']:.2f} | "
            f"ent {metrics['loss/entropy']:.2f} kl {metrics['loss/approx_kl']:.4f} "
            f"ev {metrics['loss/explained_variance']:.2f}",
            flush=True,
        )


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
