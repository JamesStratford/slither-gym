import torch

from slither_gym.bridge import PolicyController, constant_mismatches, food_radius_from_value, snapshot_from_payload
from slither_gym.checkpoint import build_policy, config_to_dict
from slither_gym.config import GameConstants, ObservationConfig, TrainConfig
from slither_gym.env import previous_action_features, straight_actions
from slither_gym.observation import ObservationEncoder
from slither_gym.sim import Arena

from conftest import small_arena_config

GAME_CENTER = 21600.0


def payload_from_arena(arena: Arena, world: int = 0) -> dict:
    """Describe an arena world the way the userscript would, in offset game coordinates."""
    snapshot = arena.snapshot()

    def snake(slot: int) -> dict:
        parts = snapshot.body_xy[world, slot][snapshot.body_valid[world, slot]] + GAME_CENTER
        return {
            "x": snapshot.head_xy[world, slot, 0].item() + GAME_CENTER,
            "y": snapshot.head_xy[world, slot, 1].item() + GAME_CENTER,
            "ang": snapshot.heading[world, slot].item(),
            "sc": snapshot.scale[world, slot].item(),
            "sp": arena.game.boost_speed if snapshot.boosting[world, slot] else arena.game.base_speed,
            "score": snapshot.score[world, slot].item(),
            "parts": parts.flatten().tolist(),
        }

    alive_food = snapshot.food_alive[world]
    radius = food_radius_from_value(snapshot.food_value[world][alive_food, None])
    foods = torch.cat((snapshot.food_xy[world][alive_food] + GAME_CENTER, radius), 1)
    return {
        "arena": {"x": GAME_CENTER, "y": GAME_CENTER, "radius": snapshot.arena_radius[world].item()},
        "me": snake(0),
        "snakes": [snake(slot) for slot in range(1, snapshot.head_xy.shape[1])],
        "foods": foods.flatten().tolist(),
    }


def test_bridge_observation_matches_simulator_observation():
    arena = Arena(small_arena_config(big_spawn_prob=1.0, big_spawn_score_range=(50.0, 400.0)))
    arena.reset()
    for _ in range(10):
        arena.step(arena.heading + 0.2, torch.zeros_like(arena.alive))
    encoder = ObservationEncoder(ObservationConfig(grid_size=48, view_radius=3000.0), arena.config.boost_min_score)
    player = torch.tensor([0])

    sim_grid, sim_scalars = encoder.encode(arena.snapshot(), player)
    bridge_snapshot = snapshot_from_payload(payload_from_arena(arena), arena.num_segments, arena.game, torch.device("cpu"))
    bridge_grid, bridge_scalars = encoder.encode(bridge_snapshot, player)

    assert sim_grid[0].sum() > 0
    # Allow off-by-one-cell differences from float rounding after the coordinate offset.
    mismatched_cells = (sim_grid[0].int() - bridge_grid[0].int()).abs().gt(2).float().mean()
    assert mismatched_cells < 0.002
    assert torch.allclose(sim_scalars[0], bridge_scalars[0], atol=1e-3)


def test_constant_mismatches_name_the_flags_to_retrain_with():
    trained = GameConstants()
    live = {"nsp1": 6.5, "nsp2": trained.speed_per_scale, "cst": trained.body_tightening, "grd": 21600}
    mismatches = constant_mismatches(live, trained)
    assert len(mismatches) == 1
    assert mismatches[0].startswith("--game.base_speed 6.5")


def test_bridge_tells_the_userscript_how_often_its_checkpoint_decides(tmp_path):
    for substeps, expected_ms in ((2, 1000.0 / 15), (4, 1000.0 / 7.5)):
        config = TrainConfig(arena=small_arena_config(substeps_per_decision=substeps))
        path = tmp_path / f"substeps_{substeps}.pt"
        torch.save({"config": config_to_dict(config), "model": build_policy(config).state_dict()}, path)
        controller = PolicyController(str(path), torch.device("cpu"), deterministic=True)
        assert abs(controller.decision_ms - expected_ms) < 1e-6


def test_bridge_forgets_after_a_pause_between_lives(tmp_path, monkeypatch):
    from slither_gym import bridge

    config = TrainConfig(arena=small_arena_config())
    path = tmp_path / "memory.pt"
    torch.save({"config": config_to_dict(config), "model": build_policy(config).state_dict()}, path)
    controller = PolicyController(str(path), torch.device("cpu"), deterministic=True)
    arena = Arena(config.arena)
    arena.reset()
    payload = payload_from_arena(arena)
    clock = iter([0.0, 0.1, 0.2, 5.0])
    monkeypatch.setattr(bridge.time, "monotonic", lambda: next(clock))

    def memory_after_one_decision_from(memory):
        snapshot = snapshot_from_payload(payload, config.game.growth_table_segments, config.game, "cpu")
        grid, scalars = controller.encoder.encode(snapshot, controller.player_slot)
        scalars = torch.cat((scalars[:, 0], previous_action_features(straight_actions(1, device="cpu"))), dim=-1)
        return controller.policy.act(grid[:, 0], scalars, memory, deterministic=True)[3]

    first = memory_after_one_decision_from(None)
    for _ in range(3):
        controller.decide(payload)
    assert not torch.allclose(controller.memory[1], first[1])  # memory carries on within a life
    controller.decide(payload)  # after a 4.8 s pause: a new life, starting from fresh memory
    assert torch.allclose(controller.memory[1], first[1])



def test_bridge_snapshots_have_fixed_shapes_for_compiled_code():
    from slither_gym.bridge import MAX_FOODS, MAX_SNAKES, WARM_UP_PAYLOAD

    constants = GameConstants()
    small = snapshot_from_payload(WARM_UP_PAYLOAD, constants.growth_table_segments, constants, "cpu")
    arena = Arena(small_arena_config(num_worlds=1))
    arena.reset()
    busy = snapshot_from_payload(payload_from_arena(arena), constants.growth_table_segments, constants, "cpu")
    for name in ("head_xy", "body_xy", "food_xy", "alive"):
        assert getattr(small, name).shape == getattr(busy, name).shape
    assert small.alive.shape == (1, MAX_SNAKES) and small.alive.sum() == 1
    assert small.food_alive.shape == (1, MAX_FOODS) and small.food_alive.sum() == 1


def test_bridge_feeds_back_its_previous_action(tmp_path):
    config = TrainConfig(arena=small_arena_config())
    path = tmp_path / "previous.pt"
    torch.save({"config": config_to_dict(config), "model": build_policy(config).state_dict()}, path)
    controller = PolicyController(str(path), torch.device("cpu"), deterministic=False)
    from slither_gym.bridge import WARM_UP_PAYLOAD
    action = controller.decide(WARM_UP_PAYLOAD)
    assert controller.previous_action.shape == (1, 2)
    assert controller.previous_action[0, 1].item() == int(action.boost)
