"""Measure simulator + observation throughput at several world counts.

    uv run slither-bench
    uv run slither-bench --worlds 64 128 256 512
"""

import argparse
import time
from dataclasses import replace

import torch

from slither_gym.config import TrainConfig
from slither_gym.env import NUM_TURNS, SelfPlayArena


def measure(worlds: int, device: torch.device, compile: bool, steps: int) -> tuple[float, float]:
    config = TrainConfig()
    arena = replace(config.arena, num_worlds=worlds)
    env = SelfPlayArena(arena, config.observation, config.reward, device, compile=compile)
    env.reset()
    slots = env.policy_slots.numel()

    def random_actions() -> torch.Tensor:
        turn = torch.randint(0, NUM_TURNS, (worlds, slots), device=device)
        boost = (torch.rand(worlds, slots, device=device) < 0.05).long()
        return torch.stack((turn, boost), dim=-1)

    for _ in range(5):  # compile + warm-up
        env.step(random_actions())
    _synchronize(device)
    started = time.perf_counter()
    for _ in range(steps):
        env.step(random_actions())
    _synchronize(device)
    seconds = time.perf_counter() - started
    decisions_per_second = steps / seconds
    return decisions_per_second, decisions_per_second * worlds * arena.learner_snakes_per_world


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worlds", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    for worlds in args.worlds:
        decisions, learner_steps = measure(worlds, device, device.type == "cuda" and not args.no_compile, args.steps)
        print(f"{worlds:5d} worlds: {decisions:7.1f} env steps/s, {learner_steps:10.0f} learner samples/s", flush=True)


if __name__ == "__main__":
    main()
