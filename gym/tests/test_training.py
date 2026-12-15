from dataclasses import replace

import torch

from slither_gym.checkpoint import build_policy, load_policy
from slither_gym.config import ExploiterConfig, NetworkConfig, ObservationConfig, PPOConfig, TrainConfig
from slither_gym.env import NUM_TURNS, STRAIGHT_ACTION, SelfPlayArena, scalar_layout
from slither_gym.observation import ENCLOSURE_SCALARS, NUM_SCALARS, channel_names
from slither_gym.sim import BORDER, DecisionEvents
from slither_gym.train import PPOTrainer

from conftest import small_arena_config


def inputs_of(observation, old: ObservationConfig, new: ObservationConfig):
    """The parts of a `new`-layout observation an `old`-layout policy reads, found by input name."""
    new_names, old_names = channel_names(new), channel_names(old)
    channels = [view * len(new_names) + new_names.index(name) for view in range(2) for name in old_names]
    new_scalars = scalar_layout(new)
    scalars = [new_scalars.index(entry) for entry in scalar_layout(old)]
    return observation.grid[:, channels], observation.scalars[:, scalars]


def tiny_config() -> TrainConfig:
    return TrainConfig(
        arena=small_arena_config(snakes_per_world=4, learner_snakes_per_world=2, opponent_snakes_per_world=1),
        observation=ObservationConfig(grid_size=32),
        ppo=PPOConfig(total_steps=4 * 8 * 4, rollout_length=8, epochs=2, minibatch_size=16,
                      snapshot_interval=1, opponent_refresh_interval=1, checkpoint_interval=2,
                      archive_interval=2, opponent_groups=2, prediction_horizon=3),
        exploiter=ExploiterConfig(worlds=0),
    )


def test_env_step_shapes_and_episode_stats():
    config = tiny_config()
    env = SelfPlayArena(config)
    observation = env.reset()
    worlds, policy_slots = config.arena.num_worlds, 3
    assert observation.grid.shape == (worlds, policy_slots, 18, 32, 32)  # coarse + fine view, 9 channels each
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
    actions, _, _, memory = policy.act(observation.grid, observation.scalars)
    assert actions.shape == (observation.grid.shape[0], 2)
    assert memory[0].shape == (observation.grid.shape[0], config.network.memory_size)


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
    with torch.no_grad():
        new_out = second.policy(observation.grid, observation.scalars)
        old_out = old_policy(*inputs_of(observation, without_motion.observation, longer.observation))
    for new, old in zip(new_out[:3], old_out[:3]):
        assert torch.allclose(new, old, atol=1e-5)
    second.train()  # the widened optimizer state steps without shape errors
    assert second.update == 8


def test_resuming_with_memory_keeps_the_trained_policy(tmp_path):
    memoryless = replace(tiny_config(), network=NetworkConfig(memory_size=0))
    PPOTrainer(memoryless, tmp_path, torch.device("cpu"), compile=False).train()
    old_policy, _ = load_policy(tmp_path / "checkpoints" / "latest.pt", "cpu")

    longer = replace(tiny_config(), ppo=replace(tiny_config().ppo, total_steps=tiny_config().ppo.total_steps * 2))
    resumed = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile=False)
    resumed.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    observation = resumed.env.reset().flatten()
    with torch.no_grad():
        memory = resumed.policy.initial_memory(observation.grid.shape[0], "cpu")
        for _ in range(3):  # the memory fills up, but its output layer starts silent
            *new_out, memory = resumed.policy(observation.grid, observation.scalars, memory)
            old_out = old_policy(observation.grid, observation.scalars)[:3]
            for new, old in zip(new_out, old_out):
                assert torch.allclose(new, old, atol=1e-5)
    resumed.train()
    assert resumed.update == 8


def test_replaying_a_rollout_reproduces_the_decisions_made_with_memory(tmp_path):
    torch.manual_seed(0)
    trainer = PPOTrainer(tiny_config(), tmp_path, torch.device("cpu"), compile=False)
    with torch.no_grad():  # make the memory matter, as it will after training
        trainer.policy.memory_out.weight.normal_(0.0, 0.5)
    observation = trainer.env.reset()
    trainer.opponents.choose(trainer.league, trainer.league_rng)
    trainer.learner_memory = trainer.policy.initial_memory(trainer.num_agents, "cpu")
    trainer.learner_memory = (trainer.learner_memory[0] + 0.3, trainer.learner_memory[1] - 0.2)
    advance = trainer.env.advance

    def advance_with_a_death(*args, **kwargs):
        outcome = advance(*args, **kwargs)
        if not advance_with_a_death.done:
            outcome.events.died[0, 0] = advance_with_a_death.done = True  # learner 0 "dies" on step 1
        return outcome

    advance_with_a_death.done = False
    trainer.env.advance = advance_with_a_death
    rollout, _ = trainer._collect_rollout(observation)
    assert rollout.starts[1, 0] and not rollout.starts[1, 1:].any()
    segments = rollout.segments(sequences=True)
    with torch.no_grad():
        log_probs, _, values, _ = trainer.policy.evaluate(segments.grid, segments.scalars, segments.actions,
                                                       segments.starts, segments.memory)
    assert torch.allclose(log_probs, rollout.log_probs, atol=1e-4)
    assert torch.allclose(values, rollout.values, atol=1e-4)


def test_the_league_is_saved_and_restored_with_the_run(tmp_path):
    trainer = PPOTrainer(tiny_config(), tmp_path, torch.device("cpu"), compile=False)
    trainer.train()
    saved = len(trainer.league.snapshots)
    assert saved > 1
    longer = replace(tiny_config(), ppo=replace(tiny_config().ppo, total_steps=tiny_config().ppo.total_steps * 2))
    resumed = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile=False)
    resumed.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    assert len(resumed.league.snapshots) == saved


def test_actions_take_effect_after_each_snakes_delay():
    config = replace(tiny_config(), arena=replace(tiny_config().arena, action_delay_max=2))
    env = SelfPlayArena(config)
    env.reset()
    env.action_delay[:] = torch.tensor([0, 2, 1])
    left = torch.zeros(config.arena.num_worlds, 3, 2, dtype=torch.long)  # the hardest left turn
    headings = [env.arena.heading[:, :3].clone()]
    for _ in range(3):
        env.advance(left)
        headings.append(env.arena.heading[:, :3].clone())
    # Above the nudge from rounding targets to the game's angle steps, below a hard turn's swing.
    turned = [(later - earlier).abs() > 0.05 for earlier, later in zip(headings, headings[1:])]
    first_turn = [next(step for step, moved in enumerate(turned) if moved[0, slot]) for slot in range(3)]
    assert first_turn == [0, 2, 1]


def test_previous_action_is_observed_and_cleared_at_death():
    env = SelfPlayArena(tiny_config())
    env.reset()
    actions = torch.zeros(tiny_config().arena.num_worlds, 3, 2, dtype=torch.long)
    actions[..., 0], actions[..., 1] = 2, 1
    env.advance(actions)
    scalars = env.observe().scalars
    previous = scalar_layout(tiny_config().observation).index(("previous action", 0))
    assert scalars.shape[-1] == previous + NUM_TURNS + 1
    assert scalars[0, 0, previous + 2] == 1.0 and scalars[0, 0, -1] == 1.0
    died = torch.zeros_like(env.arena.alive)
    died[0, 0] = True
    env._start_new_lives(died)
    scalars = env.observe().scalars
    assert scalars[0, 0, previous + STRAIGHT_ACTION] == 1.0 and scalars[0, 0, -1] == 0.0


def test_resuming_with_new_inputs_keeps_the_trained_policy(tmp_path):
    old_inputs = replace(tiny_config(), observation=ObservationConfig(grid_size=32, motion_channels=False,
                                                                      previous_action=False, enclosure=False))
    PPOTrainer(old_inputs, tmp_path, torch.device("cpu"), compile=False).train()
    old_policy, _ = load_policy(tmp_path / "checkpoints" / "latest.pt", "cpu")
    longer = replace(tiny_config(), ppo=replace(tiny_config().ppo, total_steps=tiny_config().ppo.total_steps * 2))
    resumed = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile=False)
    resumed.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    observation = resumed.env.reset().flatten()
    with torch.no_grad():
        new_out = resumed.policy(observation.grid, observation.scalars)[:3]
        old_out = old_policy(*inputs_of(observation, old_inputs.observation, longer.observation))[:3]
    for new, old in zip(new_out, old_out):
        assert torch.allclose(new, old, atol=1e-5)
    resumed.train()


def test_growing_the_network_keeps_the_trained_policy_and_its_optimizer_state(tmp_path):
    shallow = replace(tiny_config(), network=NetworkConfig(memory_size=0, blocks_per_stage=2),
                      observation=ObservationConfig(grid_size=32, previous_action=False, enclosure=False))
    first = PPOTrainer(shallow, tmp_path, torch.device("cpu"), compile=False)
    first.train()
    old_policy, _ = load_policy(tmp_path / "checkpoints" / "latest.pt", "cpu")
    old_moments = {name: first.optimizer.state[parameter]["exp_avg_sq"].clone()
                   for name, parameter in first.policy.named_parameters()}

    longer = replace(tiny_config(), ppo=replace(tiny_config().ppo, total_steps=tiny_config().ppo.total_steps * 2))
    grown = PPOTrainer(longer, tmp_path / "grown", torch.device("cpu"), compile=False)
    grown.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    assert len(grown.policy.cnn[0].blocks) == 3

    observation = grown.env.reset().flatten()
    with torch.no_grad():
        new_out = grown.policy(observation.grid, observation.scalars)[:3]
        old_out = old_policy(*inputs_of(observation, shallow.observation, longer.observation))[:3]
    for new, old in zip(new_out, old_out):
        assert torch.allclose(new, old, atol=1e-5)

    for name, parameter in grown.policy.named_parameters():
        state = grown.optimizer.state.get(parameter)
        if name in old_moments and name != "scalar_encoder.0.weight":
            assert torch.equal(state["exp_avg_sq"], old_moments[name]), name  # carried to the same layer
        elif state:
            assert state["exp_avg_sq"].shape == parameter.shape, name
    grown.train()



def with_exploiter(config: TrainConfig, **settings) -> TrainConfig:
    exploiter = ExploiterConfig(worlds=2, learner_snakes_per_world=1, opponent_snakes_per_world=2, **settings)
    return replace(config, exploiter=exploiter)


def test_exploiter_trains_against_the_current_main_policy(tmp_path):
    torch.manual_seed(0)
    trainer = PPOTrainer(with_exploiter(tiny_config(), min_updates=100), tmp_path, torch.device("cpu"), compile=False)
    trainer.train()
    exploiter = trainer.exploiter.exploiter
    assert exploiter.update == trainer.update == 4
    target = exploiter.league.recent[-1]
    assert target.update == trainer.update  # refreshing every update, it targets the latest main policy
    for main, targeted in zip(trainer.policy.state_dict().values(), target.weights.values()):
        assert torch.equal(main.cpu(), targeted)
    assert not any(torch.equal(a, b) for a, b in zip(exploiter.policy.parameters(), trainer.policy.parameters())
                   if a.abs().sum() > 0)  # it has trained away from the main policy
    assert (tmp_path / "checkpoints" / "exploiter.pt").exists()


def test_a_winning_exploiter_graduates_into_the_main_league(tmp_path):
    trainer = PPOTrainer(with_exploiter(tiny_config(), min_updates=1, max_updates=3), tmp_path,
                         torch.device("cpu"), compile=False)
    program = trainer.exploiter
    program.win_rate = 0.9
    program.exploiter.run_update = lambda: {"league/win_rate": 0.9}
    program.step()
    assert len(trainer.league.exploiters) == 1 and program.graduated == 1
    assert program.generation == 2 and program.age == 0  # restarted from the main policy
    for main, restarted in zip(trainer.policy.parameters(), program.exploiter.policy.parameters()):
        assert torch.equal(main, restarted)


def test_a_losing_exploiter_retires_without_joining_the_league(tmp_path):
    trainer = PPOTrainer(with_exploiter(tiny_config(), min_updates=1, max_updates=2), tmp_path,
                         torch.device("cpu"), compile=False)
    program = trainer.exploiter
    program.exploiter.run_update = lambda: {"league/win_rate": 0.2}
    program.step()
    program.step()
    assert trainer.league.exploiters == [] and program.generation == 2


def test_the_exploiter_is_saved_and_restored_with_the_run(tmp_path):
    config = with_exploiter(tiny_config(), min_updates=100)
    first = PPOTrainer(config, tmp_path, torch.device("cpu"), compile=False)
    first.train()
    longer = replace(config, ppo=replace(config.ppo, total_steps=config.ppo.total_steps * 2))
    resumed = PPOTrainer(longer, tmp_path / "resumed", torch.device("cpu"), compile=False)
    resumed.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    assert resumed.exploiter.exploiter.update == first.exploiter.exploiter.update
    assert resumed.exploiter.age == first.exploiter.age
    for saved, restored in zip(first.exploiter.exploiter.policy.parameters(),
                               resumed.exploiter.exploiter.policy.parameters()):
        assert torch.equal(saved, restored)



def test_prediction_targets_mark_where_other_heads_went(tmp_path):
    from slither_gym import prediction

    torch.manual_seed(0)
    crowded = replace(tiny_config(), arena=replace(tiny_config().arena, arena_radius_range=(700.0, 700.0)))
    trainer = PPOTrainer(crowded, tmp_path, torch.device("cpu"), compile=False)
    observation = trainer.env.reset()
    trainer.opponents.choose(trainer.league, trainer.league_rng)
    rollout, _ = trainer._collect_rollout(observation)
    horizon = trainer.ppo.prediction_horizon
    assert rollout.has_prediction_target[: -horizon].all() and not rollout.has_prediction_target[-horizon:].any()
    marked = rollout.prediction_target[: -horizon].sum(-1)
    assert (marked > 0).float().mean() > 0.5  # other heads are usually in view a moment later
    assert marked.max() <= trainer.config.arena.snakes_per_world - 1  # never its own head

    metrics = trainer._optimize(rollout)
    assert metrics["loss/prediction"] > 0 and 0.0 <= metrics["rollout/trapped"] <= 1.0



def test_a_head_ahead_lands_ahead_on_the_prediction_map():
    from slither_gym import prediction

    log = prediction.FrameLog.allocate(2, 1, 1, 2, "cpu")
    for step in range(2):
        log.origin[step], log.heading[step], log.view_radius[step] = torch.zeros(1, 1, 2), 0.0, 1000.0
        log.heads[step], log.alive[step] = torch.tensor([[[0.0, 0.0], [400.0, 0.0]]]), True
    maps, has_target = prediction.targets(log, horizon=1)
    row, col = divmod(int(maps[0, 0].argmax()), prediction.GRID)
    assert maps[0, 0].sum() == 1 and (row, col) == (4, prediction.GRID // 2)  # 400 ahead, centred
    assert has_target.tolist() == [[True], [False]]
    log.life[1, 0, 1] = 1  # the other snake respawned in between: no target for it
    assert prediction.targets(log, horizon=1)[0][0, 0].sum() == 0


def test_resuming_with_a_grown_network_keeps_the_league_and_exploiter(tmp_path):
    old = replace(with_exploiter(tiny_config(), min_updates=100),
                  observation=ObservationConfig(grid_size=32, enclosure=False),
                  network=NetworkConfig(opponent_prediction=False))
    first = PPOTrainer(old, tmp_path, torch.device("cpu"), compile=False)
    first.train()
    league_size = len(first.league.snapshots)

    new = with_exploiter(tiny_config(), min_updates=100)
    new = replace(new, ppo=replace(new.ppo, total_steps=new.ppo.total_steps * 2))
    resumed = PPOTrainer(new, tmp_path / "resumed", torch.device("cpu"), compile=False)
    resumed.load_checkpoint(tmp_path / "checkpoints" / "latest.pt")
    assert len(resumed.league.snapshots) == league_size and resumed.league.fits(resumed.policy)
    assert resumed.exploiter.age == first.exploiter.age  # the same exploiter, grown

    observation = resumed.env.reset().flatten()
    snapshot = resumed.league.snapshots[0]
    old_policy, new_policy = build_policy(old), build_policy(new)
    old_policy.load_state_dict(first.league.snapshots[0].weights)
    new_policy.load_state_dict(snapshot.weights)
    with torch.no_grad():
        for grown, original in zip(new_policy(observation.grid, observation.scalars)[:3],
                                   old_policy(*inputs_of(observation, old.observation, new.observation))[:3]):
            assert torch.allclose(grown, original, atol=1e-5)  # the grown snapshot plays as it did
    resumed.train()



def test_checkpoints_with_the_replaced_prediction_layer_still_load(tmp_path):
    trainer = PPOTrainer(tiny_config(), tmp_path, torch.device("cpu"), compile=False)
    trainer.train()
    path = tmp_path / "checkpoints" / "latest.pt"
    checkpoint = torch.load(path, weights_only=False)
    names = list(checkpoint["model"])
    # Rewrite it as a checkpoint from before the decoder: a linear prediction head, last.
    old_model = {key: value for key, value in checkpoint["model"].items() if not key.startswith("prediction_decoder.")}
    old_model["prediction_head.weight"], old_model["prediction_head.bias"] = torch.zeros(256, 512), torch.zeros(256)
    kept = [index for index, name in enumerate(names) if not name.startswith("prediction_decoder.")]
    old_state = {position: checkpoint["optimizer"]["state"][index] for position, index in enumerate(kept)}
    old_state[len(kept)] = {"step": torch.tensor(1.0), "exp_avg": torch.zeros(256, 512), "exp_avg_sq": torch.zeros(256, 512)}
    old_state[len(kept) + 1] = {"step": torch.tensor(1.0), "exp_avg": torch.zeros(256), "exp_avg_sq": torch.zeros(256)}
    checkpoint["model"], checkpoint["optimizer"]["state"] = old_model, old_state
    checkpoint["optimizer"]["param_groups"][0]["params"] = list(range(len(old_model)))
    torch.save(checkpoint, path)

    policy, _ = load_policy(path, "cpu")  # play: the old head is skipped
    assert policy.prediction_decoder is not None
    resumed = PPOTrainer(tiny_config(), tmp_path / "resumed", torch.device("cpu"), compile=False)
    resumed.load_checkpoint(path)  # training: the decoder starts fresh, everything else carries on
    for name, parameter in resumed.policy.named_parameters():
        has_state = parameter in resumed.optimizer.state
        assert has_state != name.startswith("prediction_decoder."), name  # only the decoder starts afresh
    resumed.train()
