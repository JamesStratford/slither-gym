"""Configuration dataclasses for the arena simulator, rewards and PPO."""

from dataclasses import dataclass, field


@dataclass
class GameConstants:
    """Movement constants the game server sends when you join (init packet).

    Speeds and the growth-table size are what the live server sent on 2026-12-14 (the
    client's built-in fallbacks are 4.25 / 0.5 / 12 / 411). The userscript reports the
    server's values on every join and the bridge warns when a checkpoint's differ.
    """

    base_speed: float = 5.39  # nsp1: cruise speed = base + per_scale * scale (client units / 4 per frame)
    speed_per_scale: float = 0.4  # nsp2
    boost_speed: float = 14.0  # nsp3
    turn_per_frame: float = 0.033  # mamu: rad per 8 ms frame before size/speed factors
    turn_speed_divisor: float = 4.8  # spangdv: snakes slower than this turn proportionally slower
    body_tightening: float = 0.43  # cst: pull of each body point toward its newer neighbour per new point
    segment_spacing: float = 42.0  # msl: distance between consecutive new body points
    growth_table_segments: int = 430  # mscps: segment count where growth tables flatten out
    steering_resolution: int = 251  # the client sends the wanted heading as one of this many directions


@dataclass
class ArenaConfig:
    num_worlds: int = 128
    snakes_per_world: int = 16
    learner_snakes_per_world: int = 8
    opponent_snakes_per_world: int = 3
    # Remaining slots are scripted bots, each given a random strategy when it spawns.
    # Weights for forager, cautious, scavenger, hunter, encircler, wanderer (see bots.py).
    bot_strategy_weights: tuple[float, float, float, float, float, float] = (0.25, 0.15, 0.15, 0.2, 0.1, 0.15)

    # Body ring buffer length. Real snakes cap out at growth_table_segments (411); a lower cap
    # saves compute and only matters for very long snakes.
    max_segments: int = 300

    arena_radius_range: tuple[float, float] = (2500.0, 4500.0)

    physics_dt: float = 1.0 / 30.0
    # 15 decisions/s: a decision every 67 ms, quick enough to dodge a snake cutting across.
    substeps_per_decision: int = 2

    natural_food_slots: int = 1200
    dynamic_food_slots: int = 2048
    # Food values are server-side and not yet measured; the client only sees a food radius.
    natural_food_value_range: tuple[float, float] = (1.0, 3.0)
    natural_food_respawn_prob: float = 0.02  # per empty slot per decision
    dynamic_food_lifetime_s: float = 40.0
    eat_radius_margin: float = 22.0

    start_score: float = 10.0
    big_spawn_prob: float = 0.3
    big_spawn_score_range: tuple[float, float] = (50.0, 3000.0)
    # The last bot slots of every world always spawn as behemoths (log-uniform in the range),
    # like the giants of a live server, so the policy practises bringing down much bigger
    # snakes. They keep the body length cap (max_segments), so they cost no extra compute.
    behemoths_per_world: int = 1
    behemoth_score_range: tuple[float, float] = (5000.0, 25000.0)
    # When there are pack worlds, put behemoths only there: the biggest prize in training then
    # sits where a spread-out team has to regroup to take it, rather than rewarding lone hunts.
    behemoths_only_in_pack_worlds: bool = True

    boost_min_score: float = 20.0
    boost_cost_per_second: float = 4.0
    boost_cost_per_second_per_score: float = 0.004
    boost_drop_unit: float = 1.5
    death_food_fraction: float = 0.5
    collision_tolerance: float = 0.85

    # Probability an agent's previous action is repeated instead of the new one: emulates the
    # real game's network latency so the policy doesn't rely on frame-perfect control.
    sticky_action_prob: float = 0.1
    # Each policy snake's actions take effect this many decisions late, drawn per life from
    # 0..action_delay_max (0-133 ms at 15 decisions/s): the live game's ping plus the bridge.
    # Steering targets are absolute headings fixed when decided, as the bridge sends them.
    action_delay_max: int = 2
    # Learners, and opponents, play in teams of this many consecutive slots (1 for no teams).
    # Teammates see each other, share kill rewards and the credit for traps they close together;
    # they can still crash into each other, which costs the one who caused it.
    team_size: int = 1
    # With teams, the share of worlds that play in them; the rest play solo, so the policy
    # stays as strong alone as with teammates.
    team_world_share: float = 0.5
    # Of the team worlds, the share where teammates spawn, and respawn, far apart, as on a
    # live server: the team has to find each other before it can hunt as a pack.
    pack_world_share: float = 0.5

    @property
    def bot_snakes_per_world(self) -> int:
        return self.snakes_per_world - self.learner_snakes_per_world - self.opponent_snakes_per_world


@dataclass
class ObservationConfig:
    grid_size: int = 64
    view_radius: float = 1000.0  # at the smallest size
    # Second, zoomed-in view around the head (0 disables it). At 300 a cell is ~9 units,
    # finer than the thinnest body (29), so gaps worth threading through are visible.
    fine_view_radius: float = 300.0
    # Widen the view as the snake grows, like the game client's camera zoom (up to ~1.7x).
    zoom_with_size: bool = True
    # Points drawn per body gap. Tightened bodies settle ~24 units apart, under the smallest
    # cell (31 units at grid 64 / radius 1000), so 1 already draws them contiguous.
    body_interpolation: int = 1
    # Draw other snakes' headings on their heads, so the policy sees where they're going.
    motion_channels: bool = True
    # Append the policy's previous action (turn one-hot, boost) to the scalars, so it knows what
    # it has already committed to while that action is still taking effect.
    previous_action: bool = True
    # Append how enclosed the snake is (see enclosure.py): blocked share, the widest gap's
    # direction and width, and how tightly it holds its best-trapped victim and how many.
    enclosure: bool = True
    # Mark teammates' bodies in their own channel, and append where up to two teammates are
    # (distance, bearing and heading), even out of view: the shared awareness a team plays with.
    teammates: bool = True
    # Append how close the nearest teammate's body is (1 when touching, fading by ~600 units)
    # and its direction: teammates are lethal too, and packing close needs a precise sense of them.
    teammate_bodies: bool = True


@dataclass
class NetworkConfig:
    # LSTM memory beside the torso (0 for none): lets the policy track snakes that leave view,
    # see turning from one decision to the next, and keep to a plan such as an encirclement.
    memory_size: int = 256
    # Residual blocks after each of the three downsampling stages: depth where the network
    # reads the scene, which is where nearly all of its compute goes.
    blocks_per_stage: int = 3
    # Train an extra output to predict where other snakes' heads will be (see prediction.py).
    opponent_prediction: bool = True


@dataclass
class RewardConfig:
    """Tuned for a predator: kills, especially of big snakes, are worth more than getting big.

    Growth pays on a log scale, so doubling from 20 to 40 is worth the same as from 2,000 to
    4,000: growing matters early, then stops paying for itself. A kill is worth
    `kill_bonus + kill_bonus_per_log_victim_score * ln(victim score / start score)`:
    about 1 for a fresh snake and 3.3 for a 1,000-score one. The death penalty grows only
    gently with size, so a big snake still takes the risks hunting needs.

    Eating a dead snake's food pays `corpse_food_per_score` per unit on top of growth, so a
    predator goes back to eat its kill: a 2,000-score victim leaves 1,000 of food, worth 2
    against the kill's 3.6. Boost trails don't count, so it can't be farmed.

    Encirclement (see enclosure.py) is shaped from 80% of a snake's circle blocked (0) to fully
    closed (1). A trapped snake loses `entrapped_penalty` times that level; each snake forming
    the trap gains `entrapping_reward` times it, weighted by its share of the wall and by the
    victim's size (1 + 0.5 ln(score / start)), and by 1 + `entrapping_extra_victim` for each
    victim beyond the first. Both are paid as potential differences: as the trap tightens,
    and back as it loosens or the victim breaks out. The total never favours trapping over
    killing (the kill bonus is the payoff); it only teaches the timing early.
    """

    growth_per_score: float = 0.0
    growth_per_log_score: float = 1.0
    death_base: float = 0.5
    death_per_log_score: float = 0.25
    kill_bonus: float = 2.5
    kill_bonus_per_log_victim_score: float = 0.5
    corpse_food_per_score: float = 0.002
    # On top of the kill reward: `giant_kill_bonus` times ln(victim's score / killer's score)
    # when the victim is bigger, so a small snake cutting off a giant earns the most of all.
    giant_kill_bonus: float = 2.0
    entrapped_penalty: float = 0.5
    entrapping_reward: float = 0.5
    entrapping_extra_victim: float = 0.5
    # A teammate's kill pays each other teammate `team_kill_share` of its reward when they were
    # within `assist_radius` of the killer (an assist), and only `distant_team_kill_share` when not.
    team_kill_share: float = 0.5
    distant_team_kill_share: float = 0.1
    assist_radius: float = 1000.0
    # Potential-based: `cohesion_reward` per teammate within `cohesion_radius`, paid on moving
    # into range and returned on leaving it, so teams learn to hunt close without huddling.
    cohesion_reward: float = 0.1
    cohesion_radius: float = 1200.0
    # Potential-based pull towards the nearest teammate from anywhere, on a log scale: from
    # -`regroup_reward` at `regroup_range` apart to 0 alongside, with every halving of the
    # distance (beyond `regroup_scale`) worth about the same, from across the live map down to
    # the few thousand units of a training arena.
    regroup_reward: float = 0.5
    regroup_range: float = 20000.0
    regroup_scale: float = 500.0
    # Killing a teammate costs `friendly_fire_penalty` plus `friendly_fire_per_score` per point
    # of its score, always more than its corpse could pay back (at most about 0.0045 per point).
    friendly_fire_penalty: float = 2.0
    friendly_fire_per_score: float = 0.005
    # Eating food from a teammate killed by a teammate costs this per point instead of paying the
    # corpse reward, so a team gets nothing out of killing its own. Food from a teammate that
    # an enemy killed still pays: eating it keeps it from the enemy.
    murdered_teammate_food_cost: float = 0.004
    # What makes a pack worth being, rather than shaping that only guides towards it. A kill
    # by a snake with a living teammate pays `pack_kill_multiplier` times as much with one
    # within `pack_radius`, and `lone_kill_multiplier` times without; solo worlds are unchanged.
    pack_kill_multiplier: float = 2.0
    lone_kill_multiplier: float = 0.75
    pack_radius: float = 1500.0
    # Charged every decision a snake with a living teammate has none within `isolation_radius`.
    # Not refunded, so straying from the pack costs for as long as it lasts.
    isolation_cost: float = 0.01
    isolation_radius: float = 2500.0
    # Each snake's reward becomes (1 - team_spirit) of its own plus team_spirit of its team's
    # mean, so it cares whether its teammates survive and score (OpenAI Five's team spirit).
    team_spirit: float = 0.2
    alive_bonus: float = 0.0


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000_000
    rollout_length: int = 64
    # 2 rather than 3: the simulator makes fresh samples cheap, so reusing each batch less
    # trains faster per wall-clock hour.
    epochs: int = 2
    minibatch_size: int = 4096
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    # Per decision, so they look as far ahead in seconds as 0.995/0.95 did at 7.5 decisions/s.
    gamma: float = 0.9975
    gae_lambda: float = 0.975
    clip_coef: float = 0.2
    value_clip_coef: float = 0.2
    entropy_coef: float = 0.0075
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    normalize_rewards: bool = True
    # Opponent prediction: weight of its loss, and how many decisions ahead it predicts (1 s).
    prediction_coef: float = 0.5
    prediction_horizon: int = 15

    # Opponent league: frozen past policies play the opponent slots. The recent pool follows the
    # learner closely; the archive keeps one snapshot per `archive_interval` updates for the
    # whole run, so the learner keeps beating the styles it beat before.
    snapshot_interval: int = 25  # updates between adding the learner to the recent pool
    opponent_pool_size: int = 20  # recent snapshots kept
    archive_interval: int = 250
    archive_size: int = 40
    opponent_refresh_interval: int = 10  # updates between choosing new opponents
    # Worlds are split into this many groups, each playing a different opponent at once.
    opponent_groups: int = 4
    # The share of opponent picks made uniformly from the recent pool; the rest favour the
    # snapshots the learner beats least often (prioritised fictitious self-play).
    recent_opponent_fraction: float = 0.25
    checkpoint_interval: int = 100
    seed: int = 1


@dataclass
class ExploiterConfig:
    """A second policy trained only to beat the main one, so the main one meets its weaknesses.

    It plays its own worlds against a frozen copy of the current main policy. Once it beats
    the main policy often enough, its snapshot joins the main policy's league (where the
    prioritised picks favour it until the main policy learns to beat it) and it restarts from
    the main policy's current weights to look for the next weakness.
    """

    worlds: int = 36  # 0 turns exploiters off
    learner_snakes_per_world: int = 6
    opponent_snakes_per_world: int = 6  # all play the frozen main policy
    graduation_win_rate: float = 0.55  # share of kills between it and the main policy
    min_updates: int = 150  # before it can graduate
    max_updates: int = 600  # then it restarts, graduating only if it beat the main policy
    kept: int = 8  # exploiter snapshots in the main league


@dataclass
class TrainConfig:
    game: GameConstants = field(default_factory=GameConstants)
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    exploiter: ExploiterConfig = field(default_factory=ExploiterConfig)
