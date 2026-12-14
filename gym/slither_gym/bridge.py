"""Run a trained policy against the real game through the userscript in `client/script.js`.

    uv run slither-bridge --checkpoint runs/<run>/checkpoints/latest.pt

The userscript sends the visible world each tick. It is converted into the same Snapshot
the simulator produces, so the policy sees identical observations, and the reply is a
target heading plus boost flag.

Client -> server  {"type": "state", "payload": {
    "arena": {"x": cx, "y": cy, "radius": r},
    "me":     {"x", "y", "ang", "sc", "sp", "score", "parts": [x0, y0, x1, y1, ...]},
    "snakes": [ same shape as "me" ],
    "foods":  [x0, y0, radius0, x1, y1, radius1, ...]}}
Client -> server  {"type": "constants", "payload": {"nsp1", "nsp2", "nsp3", "mamu", "spangdv",
    "cst", "default_msl", "mscps", "grd", "flux_grd", "protocol_version"}}  (once per join)
Server -> client  {"type": "action", "payload": {"angle": radians, "boost": 0 | 1}}

Body parts are listed newest (nearest the head) first.
"""

import argparse
import asyncio
import json
import time
from dataclasses import dataclass

import torch
import websockets

from slither_gym import mechanics
from slither_gym.checkpoint import load_policy
from slither_gym.config import GameConstants
from slither_gym.env import TURN_OFFSETS
from slither_gym.observation import ObservationEncoder
from slither_gym.sim import Snapshot

MAX_SNAKES = 48
NEW_LIFE_PAUSE_S = 1.0  # longer than any gap between decisions while alive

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
                          device: torch.device) -> Snapshot:
    """Build a one-world Snapshot from the userscript payload; slot 0 is the player."""
    arena = payload["arena"]
    center = torch.tensor([arena["x"], arena["y"]], dtype=torch.float32)
    snakes = [payload["me"], *_nearest_snakes(payload["me"], payload["snakes"])]
    count = len(snakes)

    head_xy = torch.tensor([[snake["x"], snake["y"]] for snake in snakes], dtype=torch.float32) - center
    body_xy = torch.zeros(count, max_segments, 2)
    body_valid = torch.zeros(count, max_segments, dtype=torch.bool)
    for index, snake in enumerate(snakes):
        parts = torch.tensor(snake["parts"], dtype=torch.float32).view(-1, 2)[:max_segments]
        body_xy[index, : len(parts)] = parts - center
        body_valid[index, : len(parts)] = True

    scale = torch.tensor([float(snake["sc"]) for snake in snakes])
    foods = torch.tensor(payload["foods"], dtype=torch.float32).view(-1, 3)
    if len(foods) == 0:
        foods = torch.zeros(1, 3)
    food_alive = torch.ones(len(foods), dtype=torch.bool) if payload["foods"] else torch.zeros(1, dtype=torch.bool)

    to_world = lambda tensor: tensor.unsqueeze(0).to(device)
    return Snapshot(
        head_xy=to_world(head_xy),
        heading=to_world(torch.tensor([float(snake["ang"]) for snake in snakes])),
        radius=to_world(mechanics.body_radius(scale)),
        scale=to_world(scale),
        score=to_world(torch.tensor([float(snake["score"]) for snake in snakes])),
        alive=to_world(torch.ones(count, dtype=torch.bool)),
        boosting=to_world(torch.tensor([is_boosting(float(snake["sp"]), constants) for snake in snakes])),
        body_xy=to_world(body_xy),
        body_valid=to_world(body_valid),
        food_xy=to_world(foods[:, :2] - center),
        food_value=to_world(food_value_from_radius(foods[:, 2])),
        food_alive=to_world(food_alive),
        arena_radius=torch.tensor([float(arena["radius"])], device=device),
    )


def _nearest_snakes(me: dict, snakes: list[dict]) -> list[dict]:
    distance = lambda snake: (snake["x"] - me["x"]) ** 2 + (snake["y"] - me["y"]) ** 2
    return sorted(snakes, key=distance)[: MAX_SNAKES - 1]


class PolicyController:
    def __init__(self, checkpoint: str, device: torch.device, deterministic: bool):
        self.policy, self.config = load_policy(checkpoint, device)
        self.device = device
        self.deterministic = deterministic
        self.encoder = ObservationEncoder(self.config.observation, self.config.arena.boost_min_score)
        self.player_slot = torch.tensor([0], device=device)
        self.memory = self.policy.initial_memory(1, device)
        self.last_decision_at = float("-inf")

    def start_new_life(self) -> None:
        self.memory = self.policy.initial_memory(1, self.device)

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

    @torch.no_grad()
    def decide(self, payload: dict) -> GameAction:
        constants = self.config.game
        snapshot = snapshot_from_payload(payload, constants.growth_table_segments, constants, self.device)
        grid, scalars = self.encoder.encode(snapshot, self.player_slot)
        # The userscript stops sending while dead, so a long pause means a new life (or a new game).
        now = time.monotonic()
        if now - self.last_decision_at > NEW_LIFE_PAUSE_S:
            self.start_new_life()
        self.last_decision_at = now
        actions, _, _, self.memory = self.policy.act(grid[:, 0], scalars[:, 0], self.memory,
                                                     deterministic=self.deterministic)
        turn, boost = actions[0].tolist()
        return GameAction(angle=float(payload["me"]["ang"]) + TURN_OFFSETS[turn], boost=bool(boost))


async def serve(controller: PolicyController, host: str, port: int) -> None:
    async def handle(websocket):
        print(f"client connected from {websocket.remote_address}", flush=True)
        try:
            async for message in websocket:
                data = json.loads(message)
                if data.get("type") == "constants":
                    controller.report_constants(data["payload"])
                if data.get("type") != "state":
                    continue
                action = controller.decide(data["payload"])
                reply = {"type": "action", "payload": {"angle": action.angle, "boost": int(action.boost),
                                                       "decision_ms": controller.decision_ms}}
                await websocket.send(json.dumps(reply))
        except websockets.exceptions.ConnectionClosed:
            pass
        print("client disconnected", flush=True)

    async with websockets.serve(handle, host, port):
        print(f"bridge listening on ws://{host}:{port}", flush=True)
        await asyncio.Future()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10043)
    parser.add_argument("--deterministic", action="store_true", help="take the most likely action")
    args = parser.parse_args(argv)
    controller = PolicyController(args.checkpoint, torch.device(args.device), args.deterministic)
    asyncio.run(serve(controller, args.host, args.port))


if __name__ == "__main__":
    main()
