from dataclasses import replace

import torch

from slither_gym.checkpoint import load_policy
from slither_gym.config import ObservationConfig, PPOConfig, TrainConfig
from slither_gym.env import NUM_TURNS, SelfPlayArena
from slither_gym.sim import BORDER, DecisionEvents
from slither_gym.train import PPOTrainer

from conftest import small_arena_config


def tiny_config() -> TrainConfig:
    return TrainConfig(
        arena=small_arena_config(snakes_per_world=4, learner_snakes_per_world=2, opponent_snakes_per_world=1),
        observation=ObservationConfig(grid_size=32),
        ppo=PPOConfig(total_steps=4 * 8 * 4, rollout_length=8, epochs=2, minibatch_size=16,
                      snapshot_interval=1, opponent_refresh_interval=1, checkpoint_interval=2),
    )


def test_env_step_shapes_and_episode_stats():
    config = tiny_config()
    env = SelfPlayArena(config)
    observation = env.reset()
    worlds, policy_slots = config.arena.num_worlds, 3
    assert observation.grid.shape == (worlds, policy_slots, 16, 32, 32)  # coarse + fine view, 8 channels each
    assert observation.grid.dtype == torch.uint8
    for _ in range(20):
        actions = torch.stack((torch.randint(0, NUM_TURNS, (worlds, policy_slots)),
                               torch.randint(0, 2, (worlds, policy_slots))), dim=-1)
        observation, reward, done, stats = env.step(actions)
        assert reward.shape == done.shape == (worlds, config.arena.snakes_per_world)
        assert stats.finished.shape == (worlds, config.arena.learner_snakes_per_world)
        assert torch.isfinite(reward).all()


def test_death_is_penalised_more_for_bigger_snakes():
    config = tiny_config()
    env = SelfPlayArena(config)
    env.reset()
    died = torch.ones_like(env.arena.alive)
    zeros = torch.zeros_like(env.arena.score)

    def reward_for_death_at(score: float) -> float:
        events = DecisionEvents(died=died, kills=zeros, score_gain=zeros, corpse_eaten=zeros,
                                score_at_death=torch.full_like(zeros, score),
                                killed_by=torch.full_like(zeros, BORDER, dtype=torch.long))
        return env._reward(events)[0, 0].item()

    assert reward_for_death_at(1000.0) < reward_for_death_at(10.0) < 0


def test_ppo_trains_saves_and_reloads(tmp_path):
    torch.manual_seed(0)
    trainer = PPOTrainer(tiny_config(), tmp_path, torch.device("cpu"), compile=False)
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    trainer.train()
    assert trainer.update == trainer.num_updates == 4
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))

    checkpoint = tmp_path / "checkpoints" / "latest.pt"
    policy, config = load_policy(checkpoint, "cpu")
    assert config == tiny_config()
    observation = SelfPlayArena(config).reset().flatten()
    actions, _, _ = policy.act(observation.grid, observation.scalars)
    assert actions.shape == (observation.grid.shape[0], 2)


def test_resume_continues_from_saved_update(tmp_path):
    config = tiny_config()
    first = PPOTrainer(config, tmp_path, torch.device("cpu"), compile=False)
    first.train()
    longer = replace(config, ppo=replace(config.ppo, total_steps=config.ppo.total_steps * 2))
    second = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile=False)
    second.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    assert second.update == 4
    second.train()
    assert second.update == 8


def test_episode_stats_survive_respawn():
    config = tiny_config()
    cramped = replace(config.arena, arena_radius_range=(700.0, 700.0))
    env = SelfPlayArena(replace(config, arena=cramped))
    env.reset()
    lengths = []
    for _ in range(300):
        actions = torch.stack((torch.randint(0, NUM_TURNS, (2, 3)), torch.zeros(2, 3, dtype=torch.long)), -1)
        _, _, _, stats = env.step(actions)
        lengths.extend(stats.length[stats.finished].tolist())
    assert lengths and min(lengths) >= 1


def test_resuming_with_motion_channels_keeps_the_trained_policy(tmp_path):
    without_motion = replace(tiny_config(), observation=ObservationConfig(grid_size=32, motion_channels=False))
    first = PPOTrainer(without_motion, tmp_path, torch.device("cpu"), compile=False)
    first.train()
    old_policy, _ = load_policy(tmp_path / "checkpoints" / "latest.pt", "cpu")

    longer = replace(tiny_config(), ppo=replace(tiny_config().ppo, total_steps=tiny_config().ppo.total_steps * 2))
    second = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile=False)
    second.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")

    observation = second.env.reset().flatten()
    per_view_old, per_view_new = 6, 8
    old_channels = [view * per_view_new + kind for view in range(2) for kind in range(per_view_old)]
    with torch.no_grad():
        new_out = second.policy(observation.grid, observation.scalars)
        old_out = old_policy(observation.grid[:, old_channels], observation.scalars)
    for new, old in zip(new_out, old_out):
        assert torch.allclose(new, old, atol=1e-5)
    second.train()  # the widened optimizer state steps without shape errors
    assert second.update == 8
