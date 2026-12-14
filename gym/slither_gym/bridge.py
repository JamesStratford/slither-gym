"""Run a trained policy against the real game through the userscript in `client/script.js`.

    uv run slither-bridge --checkpoint runs/<run>/checkpoints/latest.pt

The userscript sends the visible world each tick. It is converted into the same Snapshot
the simulator produces, so the policy sees identical observations, and the reply is a
target heading plus boost flag.

Client -> server  {"type": "state", "payload": {
    "arena": {"x": cx, "y": cy, "radius": r},
    "me":     {"x", "y", "ang", "sc", "sp", "score", "parts": [x0, y0, x1, y1, ...]},
    "snakes": [ same shape as "me" ],
    "foods":  [x0, y0, value0, x1, y1, value1, ...]}}
Server -> client  {"type": "action", "payload": {"angle": radians, "boost": 0 | 1}}

Body parts are listed newest (nearest the head) first.
"""

import argparse
import asyncio
import json
from dataclasses import dataclass

import torch
import websockets

from slither_gym import mechanics
from slither_gym.checkpoint import load_policy
from slither_gym.env import TURN_OFFSETS
from slither_gym.observation import ObservationEncoder
from slither_gym.sim import Snapshot

# Cruise speed tops out at 5.39 + 0.4 * 6 = 7.79 client units; boosting is 14.
BOOSTING_CLIENT_SPEED = 9.0
MAX_SNAKES = 48


@dataclass
class GameAction:
    angle: float
    boost: bool


def snapshot_from_payload(payload: dict, max_segments: int, device: torch.device) -> Snapshot:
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
        boosting=to_world(torch.tensor([float(snake["sp"]) > BOOSTING_CLIENT_SPEED for snake in snakes])),
        body_xy=to_world(body_xy),
        body_valid=to_world(body_valid),
        food_xy=to_world(foods[:, :2] - center),
        food_value=to_world(foods[:, 2]),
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

    @torch.no_grad()
    def decide(self, payload: dict) -> GameAction:
        snapshot = snapshot_from_payload(payload, mechanics.TABLE_SEGMENT_LIMIT, self.device)
        grid, scalars = self.encoder.encode(snapshot, self.player_slot)
        actions, _, _ = self.policy.act(grid[:, 0], scalars[:, 0], deterministic=self.deterministic)
        turn, boost = actions[0].tolist()
        return GameAction(angle=float(payload["me"]["ang"]) + TURN_OFFSETS[turn], boost=bool(boost))


async def serve(controller: PolicyController, host: str, port: int) -> None:
    async def handle(websocket):
        print(f"client connected from {websocket.remote_address}", flush=True)
        try:
            async for message in websocket:
                data = json.loads(message)
                if data.get("type") != "state":
                    continue
                action = controller.decide(data["payload"])
                reply = {"type": "action", "payload": {"angle": action.angle, "boost": int(action.boost)}}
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
