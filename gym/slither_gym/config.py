"""Configuration dataclasses for the arena simulator, rewards and PPO."""

from dataclasses import dataclass, field


@dataclass
class ArenaConfig:
    num_worlds: int = 128
    snakes_per_world: int = 16
    learner_snakes_per_world: int = 10
    opponent_snakes_per_world: int = 3
    # Remaining slots are heuristic bots.

    # Body ring buffer length. The real game caps at 411 segments; a lower cap saves compute
    # and only matters for very long snakes.
    max_segments: int = 300
    segment_spacing: float = 42.0

    arena_radius_range: tuple[float, float] = (2500.0, 4500.0)

    physics_dt: float = 1.0 / 30.0
    substeps_per_decision: int = 4  # 7.5 decisions/s, close to the real-game bridge's ~6/s.

    natural_food_slots: int = 1200
    dynamic_food_slots: int = 2048
    natural_food_value_range: tuple[float, float] = (1.0, 3.0)
    natural_food_respawn_prob: float = 0.02  # per empty slot per decision
    dynamic_food_lifetime_s: float = 40.0
    eat_radius_margin: float = 22.0

    start_score: float = 10.0
    big_spawn_prob: float = 0.3
    big_spawn_score_range: tuple[float, float] = (50.0, 3000.0)

    boost_min_score: float = 20.0
    boost_cost_per_second: float = 4.0
    boost_cost_per_second_per_score: float = 0.004
    boost_drop_unit: float = 1.5
    death_food_fraction: float = 0.5
    collision_tolerance: float = 0.85

    # Probability an agent's previous action is repeated instead of the new one: emulates the
    # real game's network latency so the policy doesn't rely on frame-perfect control.
    sticky_action_prob: float = 0.1

    @property
    def bot_snakes_per_world(self) -> int:
        return self.snakes_per_world - self.learner_snakes_per_world - self.opponent_snakes_per_world


@dataclass
class ObservationConfig:
    grid_size: int = 64
    view_radius: float = 1200.0
    body_interpolation: int = 2  # draw this many points per body segment so thin bodies are contiguous


@dataclass
class RewardConfig:
    growth_per_score: float = 0.01
    death_base: float = 1.0
    death_per_log_score: float = 0.5
    kill_bonus: float = 0.5
    alive_bonus: float = 0.0


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000_000
    rollout_length: int = 64
    epochs: int = 3
    minibatch_size: int = 4096
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_clip_coef: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_rewards: bool = True

    snapshot_interval: int = 25  # updates between adding the learner to the opponent pool
    opponent_refresh_interval: int = 10
    opponent_pool_size: int = 20
    checkpoint_interval: int = 100
    seed: int = 1


@dataclass
class TrainConfig:
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
