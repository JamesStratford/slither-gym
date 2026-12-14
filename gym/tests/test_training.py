from dataclasses import replace

import torch

from slither_gym.checkpoint import load_policy
from slither_gym.config import ObservationConfig, PPOConfig, RewardConfig, TrainConfig
from slither_gym.env import NUM_TURNS, SelfPlayArena
from slither_gym.train import PPOTrainer

from conftest import small_arena_config


def tiny_config() -> TrainConfig:
    return TrainConfig(
        arena=small_arena_config(snakes_per_world=4, learner_snakes_per_world=2, opponent_snakes_per_world=1),
        observation=ObservationConfig(grid_size=32),
        reward=RewardConfig(),
        ppo=PPOConfig(total_steps=4 * 8 * 4, rollout_length=8, epochs=2, minibatch_size=16,
                      snapshot_interval=1, opponent_refresh_interval=1, checkpoint_interval=2),
    )


def test_env_step_shapes_and_episode_stats():
    config = tiny_config()
    env = SelfPlayArena(config.arena, config.observation, config.reward)
    observation = env.reset()
    worlds, policy_slots = config.arena.num_worlds, 3
    assert observation.grid.shape == (worlds, policy_slots, 6, 32, 32)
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
    env = SelfPlayArena(config.arena, config.observation, config.reward)
    env.reset()
    from slither_gym.sim import DecisionEvents
    died = torch.ones_like(env.arena.alive)
    zeros = torch.zeros_like(env.arena.score)

    def reward_for_death_at(score: float) -> float:
        events = DecisionEvents(died=died, kills=zeros, score_gain=zeros,
                                score_at_death=torch.full_like(zeros, score), killed_by=zeros.long())
        return env._reward(events)[0, 0].item()

    assert reward_for_death_at(1000.0) < reward_for_death_at(10.0) < 0


def test_ppo_trains_saves_and_reloads(tmp_path):
    torch.manual_seed(0)
    trainer = PPOTrainer(tiny_config(), tmp_path, torch.device("cpu"), compile_env=False)
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    trainer.train()
    assert trainer.update == trainer.num_updates == 4
    assert any(not torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))

    checkpoint = tmp_path / "checkpoints" / "latest.pt"
    policy, config = load_policy(checkpoint, "cpu")
    assert config == tiny_config()
    observation = SelfPlayArena(config.arena, config.observation, config.reward).reset().flatten()
    actions, _, _ = policy.act(observation.grid, observation.scalars)
    assert actions.shape == (observation.grid.shape[0], 2)


def test_resume_continues_from_saved_update(tmp_path):
    config = tiny_config()
    first = PPOTrainer(config, tmp_path, torch.device("cpu"), compile_env=False)
    first.train()
    longer = replace(config, ppo=replace(config.ppo, total_steps=config.ppo.total_steps * 2))
    second = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile_env=False)
    second.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    assert second.update == 4
    second.train()
    assert second.update == 8


def test_episode_stats_survive_respawn():
    config = tiny_config()
    cramped = replace(config.arena, arena_radius_range=(700.0, 700.0))
    env = SelfPlayArena(cramped, config.observation, config.reward)
    env.reset()
    lengths = []
    for _ in range(300):
        actions = torch.stack((torch.randint(0, NUM_TURNS, (2, 3)), torch.zeros(2, 3, dtype=torch.long)), -1)
        _, _, _, stats = env.step(actions)
        lengths.extend(stats.length[stats.finished].tolist())
    assert lengths and min(lengths) >= 1
