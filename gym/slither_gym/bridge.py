"""Run a trained policy against the real game through the userscript in `client/script.js`.

    uv run slither-bridge --checkpoint runs/<run>/checkpoints/latest.pt

The userscript sends the visible world each tick. It is converted into the same Snapshot
the simulator produces, so the policy sees identical observations, and the reply is a
target heading plus boost flag.

Client -> server  {"type": "hello"}  (on connecting)
Client -> server  {"type": "state", "payload": {
    "arena": {"x": cx, "y": cy, "radius": r},
    "me":     {"id", "x", "y", "ang", "sc", "sp", "score", "parts": [x0, y0, x1, y1, ...]},
    "snakes": [ same shape as "me" ],
    "foods":  [x0, y0, radius0, x1, y1, radius1, ...],
    "server": {"ip", "po"} | null}}
Client -> server  {"type": "constants", "payload": {"nsp1", "nsp2", "nsp3", "mamu", "spangdv",
    "cst", "default_msl", "mscps", "grd", "flux_grd", "protocol_version"}}  (once per join)
Server -> client  {"type": "action", "payload": {"angle": radians, "boost": 0 | 1, "decision_ms",
    "team_server": {"ip", "po"} (with --team, when this tab is elsewhere)}}
Server -> client  {"type": "join", "payload": {"ip", "po"}}  (with --team, in reply to hello)

Body parts are listed newest (nearest the head) first.

With --team, every tab connected to the bridge plays on one team: each decision marks the
other tabs' snakes as teammates, adding the ones out of view from their own reports, so the
policy sees its team the way it trained to. Tabs on another server are sent the team's
server (the longest-connected tab's) to join on their next game.
"""

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
import websockets

from slither_gym import mechanics
from slither_gym.checkpoint import load_policy
from slither_gym.config import GameConstants
from slither_gym.env import TURN_OFFSETS, previous_action_features, straight_actions
from slither_gym.network import Memory
from slither_gym.observation import ObservationEncoder
from slither_gym.sim import Snapshot

MAX_SNAKES = 48
MAX_FOODS = 4096  # visible food is padded or cut to this, nearest first
TIMING_REPORT_EVERY = 300  # decisions, about 20 s of play
NEW_LIFE_PAUSE_S = 1.0  # longer than any gap between decisions while alive
TEAMMATE_STALE_S = 2.0  # a tab that hasn't reported for this long is dead, at the menu or gone
TEAM_REPORT_EVERY_S = 10.0

# The client only sees a food's radius; its score value is decided by the server. The
# simulator treats value as proportional to area. NOT YET CALIBRATED against the live game.
FOOD_RADIUS_AT_UNIT_VALUE = 4.5

# Server init values -> GameConstants fields, for spotting a checkpoint trained on other physics.
SERVER_CONSTANT_FIELDS = {
    "nsp1": "base_speed", "nsp2": "speed_per_scale", "nsp3": "boost_speed", "mamu": "turn_per_frame",
    "spangdv": "turn_speed_divisor", "cst": "body_tightening", "default_msl": "segment_spacing",
    "mscps": "growth_table_segments",
}


def food_value_from_radius(radius: torch.Tensor) -> torch.Tensor:
    return (radius / FOOD_RADIUS_AT_UNIT_VALUE) ** 2


def food_radius_from_value(value: torch.Tensor) -> torch.Tensor:
    return FOOD_RADIUS_AT_UNIT_VALUE * value.sqrt()


def is_boosting(client_speed: float, constants: GameConstants) -> bool:
    """Boost speed is well above the fastest cruise speed (base + per_scale * 6)."""
    fastest_cruise = constants.base_speed + constants.speed_per_scale * mechanics.MAX_SCALE
    return client_speed > (fastest_cruise + constants.boost_speed) / 2


def constant_mismatches(server_values: dict, constants: GameConstants) -> list[str]:
    mismatches = []
    for server_name, field_name in SERVER_CONSTANT_FIELDS.items():
        if server_name not in server_values:
            continue
        live, trained = float(server_values[server_name]), float(getattr(constants, field_name))
        if abs(live - trained) > 1e-3 * max(1.0, abs(trained)):
            mismatches.append(f"--game.{field_name} {live:g}  (checkpoint trained with {trained:g})")
    return mismatches


@dataclass
class GameAction:
    angle: float
    boost: bool


def snapshot_from_payload(payload: dict, max_segments: int, constants: GameConstants,
                          device: torch.device, teammates: Sequence[dict] = (), fixed_shapes: bool = True) -> Snapshot:
    """Build a one-world Snapshot from the userscript payload; slot 0 is the player.

    `teammates` are the other tabs' own reports of their snakes. They take the slots after the
    player, on its team, whether this tab sees them or not. With `fixed_shapes` (for compiled
    code), snakes are padded to MAX_SNAKES and food to MAX_FOODS so every snapshot has the same
    shapes; without, only what is there is kept, which is far cheaper to encode on a CPU.
    """
    arena = payload["arena"]
    center = torch.tensor([arena["x"], arena["y"]], dtype=torch.float32)
    me = payload["me"]
    teammate_ids = {teammate["id"] for teammate in teammates}
    in_view = {snake.get("id"): snake for snake in payload["snakes"] if snake.get("id") in teammate_ids}
    team = [in_view.get(teammate["id"], teammate) for teammate in teammates][: MAX_SNAKES - 1]
    rivals = [snake for snake in payload["snakes"] if snake.get("id") not in teammate_ids]
    snakes = [me, *team, *_nearest_snakes(me, rivals, MAX_SNAKES - 1 - len(team))]
    count = len(snakes)
    slots = MAX_SNAKES if fixed_shapes else count

    head_xy = torch.zeros(slots, 2)
    head_xy[:count] = torch.tensor([[snake["x"], snake["y"]] for snake in snakes], dtype=torch.float32) - center
    body_xy = torch.zeros(slots, max_segments, 2)
    body_valid = torch.zeros(slots, max_segments, dtype=torch.bool)
    for index, snake in enumerate(snakes):
        parts = torch.tensor(snake["parts"], dtype=torch.float32).view(-1, 2)[:max_segments]
        body_xy[index, : len(parts)] = parts - center
        body_valid[index, : len(parts)] = True

    def per_snake(values: list[float], dtype=torch.float32) -> torch.Tensor:
        padded = torch.zeros(slots, dtype=dtype)
        padded[:count] = torch.tensor(values, dtype=dtype)
        return padded

    scale = per_snake([float(snake["sc"]) for snake in snakes])
    scale[count:] = 1.0
    foods = _nearest_foods(payload["me"], torch.tensor(payload["foods"], dtype=torch.float32).view(-1, 3))
    food_slots = MAX_FOODS if fixed_shapes else max(1, len(foods))
    food_xy, food_radius = torch.zeros(food_slots, 2), torch.zeros(food_slots)
    food_alive = torch.zeros(food_slots, dtype=torch.bool)
    food_xy[: len(foods)] = foods[:, :2] - center
    food_radius[: len(foods)] = foods[:, 2]
    food_alive[: len(foods)] = True

    to_world = lambda tensor: tensor.unsqueeze(0).to(device)
    return Snapshot(
        head_xy=to_world(head_xy),
        heading=to_world(per_snake([float(snake["ang"]) for snake in snakes])),
        radius=to_world(mechanics.body_radius(scale)),
        scale=to_world(scale),
        score=to_world(per_snake([float(snake["score"]) for snake in snakes])),
        alive=to_world(torch.arange(slots) < count),
        boosting=to_world(per_snake([is_boosting(float(snake["sp"]), constants) for snake in snakes], torch.bool)),
        body_xy=to_world(body_xy),
        body_valid=to_world(body_valid),
        food_xy=to_world(food_xy),
        food_value=to_world(food_value_from_radius(food_radius) * food_alive),
        food_alive=to_world(food_alive),
        arena_radius=torch.tensor([float(arena["radius"])], device=device),
        team=to_world(_team_ids(len(team), slots)),
    )


def _team_ids(teammates: int, slots: int) -> torch.Tensor:
    """Slot 0 and the `teammates` after it share team 0; every other slot is its own team."""
    team = torch.arange(slots)
    team[: 1 + teammates] = 0
    return team


def _nearest_foods(me: dict, foods: torch.Tensor) -> torch.Tensor:
    if len(foods) <= MAX_FOODS:
        return foods
    distance = (foods[:, 0] - me["x"]) ** 2 + (foods[:, 1] - me["y"]) ** 2
    return foods[distance.argsort()[:MAX_FOODS]]


# A lone starting snake at the arena centre: enough to compile the bridge's code before play.
WARM_UP_PAYLOAD = {
    "arena": {"x": 21600.0, "y": 21600.0, "radius": 21600.0},
    "me": {"x": 21600.0, "y": 21600.0, "ang": 0.0, "sc": 1.0, "sp": 5.39, "score": 10.0,
           "parts": [coordinate for index in range(1, 8) for coordinate in (21600.0 - 24.0 * index, 21600.0)]},
    "snakes": [],
    "foods": [21650.0, 21600.0, 5.0],
}


def _nearest_snakes(me: dict, snakes: list[dict], limit: int) -> list[dict]:
    distance = lambda snake: (snake["x"] - me["x"]) ** 2 + (snake["y"] - me["y"]) ** 2
    return sorted(snakes, key=distance)[:limit]


class PolicyController:
    def __init__(self, checkpoint: str, device: torch.device, deterministic: bool, compile: bool = False):
        self.policy, self.config = load_policy(checkpoint, device)
        self.device = device
        self.deterministic = deterministic
        # Snapshots are padded to fixed sizes, so compiled code is built once and reused.
        self.encoder = ObservationEncoder(self.config.observation, self.config.arena.boost_min_score, compile=compile)
        self._act = torch.compile(self.policy.act) if compile else self.policy.act
        self.fixed_shapes = compile
        self.player_slot = torch.tensor([0], device=device)
        self.decision_times_ms: list[float] = []
        if compile:
            self._warm_up()

    def new_tab(self) -> "Tab":
        """Per-tab state: what one snake remembers between decisions."""
        tab = Tab(memory=None, previous_action=straight_actions(1, device=self.device))
        self.start_new_life(tab)
        return tab

    def start_new_life(self, tab: "Tab") -> None:
        tab.memory = self.policy.initial_memory(1, self.device)
        tab.previous_action = straight_actions(1, device=self.device)

    @property
    def decision_ms(self) -> float:
        """How often the checkpoint was trained to decide: the userscript paces itself by this."""
        arena = self.config.arena
        return 1000.0 * arena.physics_dt * arena.substeps_per_decision

    def report_constants(self, server_values: dict) -> None:
        print(f"server constants: {server_values}", flush=True)
        mismatches = constant_mismatches(server_values, self.config.game)
        if mismatches:
            print("WARNING: the live server's physics differ from this checkpoint's. Retrain with:", flush=True)
            for line in mismatches:
                print(f"    {line}", flush=True)

    @torch.inference_mode()
    def decide(self, payload: dict, tab: "Tab", teammates: Sequence[dict] = ()) -> GameAction:
        started = time.perf_counter()
        # The userscript stops sending while dead, so a long pause means a new life (or a new game).
        now = time.monotonic()
        if now - tab.last_decision_at > NEW_LIFE_PAUSE_S:
            self.start_new_life(tab)
        tab.last_decision_at = now

        constants = self.config.game
        snapshot = snapshot_from_payload(payload, constants.growth_table_segments, constants, self.device, teammates,
                                         fixed_shapes=self.fixed_shapes)
        grid, scalars = self.encoder.encode(snapshot, self.player_slot)
        if self.config.observation.previous_action:
            scalars = torch.cat((scalars[:, 0], previous_action_features(tab.previous_action)), dim=-1)
        else:
            scalars = scalars[:, 0]
        actions, _, _, tab.memory = self._act(grid[:, 0], scalars, tab.memory, deterministic=self.deterministic)
        tab.previous_action = actions
        turn, boost = actions[0].tolist()
        self._record_decision_time(started)
        return GameAction(angle=float(payload["me"]["ang"]) + TURN_OFFSETS[turn], boost=bool(boost))

    def _record_decision_time(self, started: float) -> None:
        self.decision_times_ms.append(1000.0 * (time.perf_counter() - started))
        if len(self.decision_times_ms) == TIMING_REPORT_EVERY:
            times = sorted(self.decision_times_ms)
            print(f"decision time: median {times[len(times) // 2]:.1f} ms, "
                  f"95th percentile {times[int(0.95 * len(times))]:.1f} ms", flush=True)
            self.decision_times_ms.clear()

    def _warm_up(self) -> None:
        """Compile before the first real decision, which would otherwise take seconds."""
        started = time.perf_counter()
        tab = self.new_tab()
        for _ in range(3):
            self.decide(WARM_UP_PAYLOAD, tab)
        self.decision_times_ms.clear()
        print(f"compiled in {time.perf_counter() - started:.0f} s", flush=True)


@dataclass
class Tab:
    """One connected game tab: its snake's memory, and what it last reported."""

    memory: Memory | None
    previous_action: torch.Tensor
    last_decision_at: float = float("-inf")
    me: dict | None = None
    server: dict | None = None
    reported_at: float = float("-inf")


class TeamRoom:
    """The tabs connected to one bridge. With `teams`, they all play on one team."""

    def __init__(self, teams: bool):
        self.teams = teams
        self.tabs: dict[object, Tab] = {}  # in connection order

    def join(self, key: object, tab: Tab) -> None:
        self.tabs[key] = tab

    def leave(self, key: object) -> None:
        self.tabs.pop(key, None)

    def report(self, tab: Tab, payload: dict) -> None:
        tab.me, tab.server, tab.reported_at = payload["me"], payload.get("server"), time.monotonic()

    def teammates(self, tab: Tab) -> list[dict]:
        """The other tabs' latest snakes, if they're playing on this tab's server."""
        if not self.teams or tab.server is None:
            return []
        return [other.me for other in self._live_tabs() if other is not tab and other.server == tab.server]

    def team_server(self) -> dict | None:
        """Where the team plays: the longest-connected live tab's server."""
        if not self.teams:
            return None
        return next((tab.server for tab in self._live_tabs() if tab.server), None)

    def summary(self) -> str:
        """One line per tab: whether it reports enough to team with, where it plays, its teammates."""
        lines = [f"team: {len(self.tabs)} tab(s), team server {_server_name(self.team_server())}"]
        for number, tab in enumerate(list(self.tabs.values()), start=1):
            if tab.me is None:
                lines.append(f"  tab {number}: not playing")
                continue
            missing = [field for field, value in (("snake id", tab.me.get("id")), ("server", tab.server)) if value is None]
            if missing:
                lines.append(f"  tab {number}: can't team: its client sends no {' or '.join(missing)} (update it)")
                continue
            teammates = [str(teammate["id"]) for teammate in self.teammates(tab)]
            lines.append(f"  tab {number}: snake {tab.me['id']} on {_server_name(tab.server)}, "
                         f"teammates {', '.join(teammates) or 'none'}")
        return "\n".join(lines)

    def _live_tabs(self) -> list[Tab]:
        now = time.monotonic()
        return [tab for tab in list(self.tabs.values())
                if tab.me is not None and now - tab.reported_at < TEAMMATE_STALE_S]


async def serve(controller: PolicyController, room: TeamRoom, host: str, port: int) -> None:
    async def handle(websocket):
        tab = controller.new_tab()
        room.join(websocket, tab)
        print(f"client connected from {websocket.remote_address} ({len(room.tabs)} connected)", flush=True)
        try:
            async for message in websocket:
                # Decided on one worker thread, in turn, so this loop keeps answering keep-alive
                # pings while a decision runs: tabs drop otherwise when several share a busy CPU.
                reply = await loop.run_in_executor(decider, respond, controller, room, tab, json.loads(message))
                if reply is not None:
                    await websocket.send(json.dumps(reply))
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            room.leave(websocket)
        print(f"client disconnected ({len(room.tabs)} connected)", flush=True)

    async def report_team() -> None:
        while True:
            await asyncio.sleep(TEAM_REPORT_EVERY_S)
            if room.teams and room.tabs:
                print(room.summary(), flush=True)

    loop = asyncio.get_running_loop()
    decider = ThreadPoolExecutor(max_workers=1)
    async with websockets.serve(handle, host, port):
        print(f"bridge listening on ws://{host}:{port}", flush=True)
        await report_team()


def _server_name(server: dict | None) -> str:
    return f"{server['ip']}:{server['po']}" if server else "unknown"


def respond(controller: PolicyController, room: TeamRoom, tab: Tab, message: dict) -> dict | None:
    """The bridge's reply to one message from a tab, if it needs one."""
    kind = message.get("type")
    if kind == "constants":
        controller.report_constants(message["payload"])
        return None
    if kind == "hello":
        server = room.team_server()
        return {"type": "join", "payload": server} if server else None
    if kind != "state":
        return None
    payload = message["payload"]
    room.report(tab, payload)
    action = controller.decide(payload, tab, room.teammates(tab))
    reply = {"angle": action.angle, "boost": int(action.boost), "decision_ms": controller.decision_ms}
    server = room.team_server()
    if server and tab.server != server:
        reply["team_server"] = server
    return {"type": "action", "payload": reply}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10043)
    parser.add_argument("--deterministic", action="store_true", help="take the most likely action")
    parser.add_argument("--no-compile", action="store_true", help="skip compiling (compiling needs a GPU)")
    parser.add_argument("--team", action="store_true", help="every connected tab plays on one team")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    controller = PolicyController(args.checkpoint, device, args.deterministic,
                                  compile=device.type == "cuda" and not args.no_compile)
    asyncio.run(serve(controller, TeamRoom(teams=args.team), args.host, args.port))


if __name__ == "__main__":
    main()
