import torch

from slither_gym.bridge import PolicyController, Tab, constant_mismatches, food_radius_from_value, snapshot_from_payload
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
    tab = controller.new_tab()
    for _ in range(3):
        controller.decide(payload, tab)
    assert not torch.allclose(tab.memory[1], first[1])  # memory carries on within a life
    controller.decide(payload, tab)  # after a 4.8 s pause: a new life, starting from fresh memory
    assert torch.allclose(tab.memory[1], first[1])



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
    tab = controller.new_tab()
    action = controller.decide(WARM_UP_PAYLOAD, tab)
    assert tab.previous_action.shape == (1, 2)
    assert tab.previous_action[0, 1].item() == int(action.boost)



def snake_report(snake_id: int, x: float, y: float) -> dict:
    return {"id": snake_id, "x": x, "y": y, "ang": 0.0, "sc": 1.0, "sp": 5.39, "score": 50.0,
            "parts": [coordinate for index in range(1, 6) for coordinate in (x - 24.0 * index, y)]}


def team_payload(me: dict, snakes: list[dict], server=("1.2.3.4", 444)) -> dict:
    return {"arena": {"x": 0.0, "y": 0.0, "radius": 21600.0}, "me": me, "snakes": snakes, "foods": [],
            "server": {"ip": server[0], "po": server[1]}}


def test_teammates_are_marked_whether_in_view_or_reported_by_their_own_tab():
    constants = GameConstants()
    me, near_teammate, far_teammate = snake_report(1, 0.0, 0.0), snake_report(2, 300.0, 0.0), snake_report(3, 9000.0, 0.0)
    rival = snake_report(4, 0.0, 300.0)
    payload = team_payload(me, [rival, near_teammate])  # the far teammate isn't in this tab's view
    snapshot = snapshot_from_payload(payload, constants.growth_table_segments, constants, "cpu",
                                     teammates=[near_teammate, far_teammate])
    assert snapshot.team[0, :3].tolist() == [0, 0, 0] and snapshot.team[0, 3] != 0
    assert snapshot.head_xy[0, 2].tolist() == [9000.0, 0.0]  # added from its own tab's report
    assert snapshot.alive[0, :4].all() and not snapshot.alive[0, 4:].any()


def test_team_room_matches_tabs_on_one_server_and_points_strays_at_it(tmp_path):
    from slither_gym.bridge import TeamRoom, respond

    config = TrainConfig(arena=small_arena_config())
    path = tmp_path / "team.pt"
    torch.save({"config": config_to_dict(config), "model": build_policy(config).state_dict()}, path)
    controller = PolicyController(str(path), torch.device("cpu"), deterministic=True)
    room = TeamRoom(teams=True)
    first, second, stray = controller.new_tab(), controller.new_tab(), controller.new_tab()
    for key, tab in (("first", first), ("second", second), ("stray", stray)):
        room.join(key, tab)

    respond(controller, room, first, {"type": "state", "payload": team_payload(snake_report(1, 0.0, 0.0), [])})
    reply = respond(controller, room, second, {"type": "state", "payload": team_payload(snake_report(2, 500.0, 0.0), [])})
    assert "team_server" not in reply["payload"]  # already on the team's server
    assert [snake["id"] for snake in room.teammates(second)] == [1]

    stray_state = team_payload(snake_report(3, 0.0, 0.0), [], server=("9.9.9.9", 444))
    reply = respond(controller, room, stray, {"type": "state", "payload": stray_state})
    assert reply["payload"]["team_server"] == {"ip": "1.2.3.4", "po": 444}  # told where to go
    assert room.teammates(stray) == []  # positions from another server would be nonsense
    assert respond(controller, room, controller.new_tab(), {"type": "hello"}) == {
        "type": "join", "payload": {"ip": "1.2.3.4", "po": 444}}
    assert TeamRoom(teams=False).teammates(first) == []


def test_cpu_snapshots_keep_only_whats_there_and_the_summary_explains_teaming():
    from slither_gym.bridge import TeamRoom

    constants = GameConstants()
    me, teammate = snake_report(1, 0.0, 0.0), snake_report(2, 300.0, 0.0)
    snapshot = snapshot_from_payload(team_payload(me, [teammate]), constants.growth_table_segments, constants,
                                     "cpu", teammates=[teammate], fixed_shapes=False)
    assert snapshot.alive.shape == (1, 2) and snapshot.team[0].tolist() == [0, 0]

    room = TeamRoom(teams=True)
    old_client = {"x": 0.0, "y": 0.0}  # no id, no server: a client from before team support
    room.join("old", Tab(memory=None, previous_action=torch.zeros(1, 2), me=old_client))
    assert "sends no snake id or server" in room.summary()
