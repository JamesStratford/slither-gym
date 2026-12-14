"""Watch a trained policy (or the scripted bots) play in a single simulated arena.

    uv run slither-watch --checkpoint runs/<run>/checkpoints/latest.pt
    uv run slither-watch                       # bots only, no checkpoint needed

Keys: TAB follow next snake, SPACE pause, +/- speed, D toggle deterministic, ESC quit.
"""

import argparse
import math
from dataclasses import replace

import pygame
import torch

from slither_gym.bots import STRATEGY_NAMES
from slither_gym.checkpoint import load_policy
from slither_gym.config import TrainConfig
from slither_gym.env import SelfPlayArena
from slither_gym.network import forget
from slither_gym.observation import channels_per_view
from slither_gym.sim import Snapshot

WORLD_VIEW_SIZE = 800
PANEL_WIDTH = 420
CHANNEL_NAMES = ("food", "other bodies", "other heads", "relative size", "own body", "outside",
                 "heading along", "heading across")
VIEW_NAMES = ("coarse view", "fine view")
LEARNER_COLOR, OPPONENT_COLOR = (90, 220, 120), (90, 150, 255)
STRATEGY_COLORS = ((240, 160, 60), (200, 200, 90), (230, 110, 200), (235, 70, 70), (170, 110, 240), (140, 140, 140))
FOLLOWED_COLOR = (255, 255, 255)
BACKGROUND = (18, 20, 26)


class Viewer:
    def __init__(self, env: SelfPlayArena, policy, device: torch.device, decisions_per_second: float):
        self.env = env
        self.policy = policy
        self.device = device
        slots = env.policy_slots.numel()
        self.memory = policy.initial_memory(slots, device) if policy is not None else None
        self.decisions_per_second = decisions_per_second
        self.followed = 0
        self.paused = False
        self.deterministic = False
        self.view_radius = env.encoder.config.view_radius * 1.3
        self.channels_per_view = channels_per_view(env.encoder.config)

        pygame.init()
        self.screen = pygame.display.set_mode((WORLD_VIEW_SIZE + PANEL_WIDTH, WORLD_VIEW_SIZE))
        pygame.display.set_caption("slither-gym viewer")
        self.font = pygame.font.Font(None, 20)
        self.clock = pygame.time.Clock()

    def run(self) -> None:
        observation = self.env.reset()
        while self._handle_events():
            if not self.paused:
                observation = self._step(observation)
            self._draw(observation)
            self.clock.tick(self.decisions_per_second)
        pygame.quit()

    def _handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return False
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_TAB:
                self.followed = (self.followed + 1) % self.env.config.snakes_per_world
            elif event.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.decisions_per_second = min(120.0, self.decisions_per_second * 1.5)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.decisions_per_second = max(1.0, self.decisions_per_second / 1.5)
            elif event.key == pygame.K_d:
                self.deterministic = not self.deterministic
        return True

    @torch.no_grad()
    def _step(self, observation):
        slots = self.env.policy_slots.numel()
        if self.policy is None or slots == 0:
            actions = torch.zeros(1, slots, 2, dtype=torch.long, device=self.device)
        else:
            flat = observation.flatten()
            actions, _, _, self.memory = self.policy.act(flat.grid, flat.scalars, self.memory,
                                                         deterministic=self.deterministic)
            actions = actions.view(1, slots, 2)
        observation, _, done, _ = self.env.step(actions)
        self.memory = forget(self.memory, done[0, :slots])
        return observation

    # ------------------------------------------------------------------ drawing

    def _draw(self, observation) -> None:
        snapshot = self.env.arena.snapshot()
        self.screen.fill(BACKGROUND)
        camera = snapshot.head_xy[0, self.followed].cpu()
        self._draw_world(snapshot, camera)
        if self.followed < self.env.policy_slots.numel():
            self._draw_observation(observation)
        self._draw_text(snapshot)
        pygame.display.flip()

    def _to_screen(self, xy: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        scale = WORLD_VIEW_SIZE / (2 * self.view_radius)
        return (xy - camera) * scale + WORLD_VIEW_SIZE / 2

    def _draw_world(self, snapshot: Snapshot, camera: torch.Tensor) -> None:
        scale = WORLD_VIEW_SIZE / (2 * self.view_radius)
        center = self._to_screen(torch.zeros(2), camera)
        radius = snapshot.arena_radius[0].item() * scale
        pygame.draw.circle(self.screen, (70, 40, 40), center.tolist(), radius, width=3)

        food_xy = self._to_screen(snapshot.food_xy[0].cpu(), camera)
        for (x, y), value, alive in zip(food_xy.tolist(), snapshot.food_value[0].tolist(), snapshot.food_alive[0].tolist()):
            if alive and 0 <= x < WORLD_VIEW_SIZE and 0 <= y < WORLD_VIEW_SIZE:
                pygame.draw.circle(self.screen, (200, 200, 120), (x, y), 1.5 + min(value, 10.0) * 0.4)

        for slot, color in enumerate(self._slot_colors()):
            if snapshot.alive[0, slot]:
                self._draw_snake(snapshot, slot, color, camera, scale)

    def _slot_colors(self) -> list[tuple[int, int, int]]:
        policy_colors = [LEARNER_COLOR] * self.env.num_learners + [OPPONENT_COLOR] * self.env.num_opponents
        bot_colors = [STRATEGY_COLORS[strategy] for strategy in self.env.bot_personality.strategy[0].tolist()]
        return policy_colors + bot_colors

    def _draw_snake(self, snapshot: Snapshot, slot: int, color, camera, scale: float) -> None:
        color = FOLLOWED_COLOR if slot == self.followed else color
        body = snapshot.body_xy[0, slot][snapshot.body_valid[0, slot]].cpu()
        points = self._to_screen(body, camera).tolist()
        width = max(1.0, snapshot.radius[0, slot].item() * scale)
        dim = tuple(channel // 2 for channel in color)
        for x, y in reversed(points):
            pygame.draw.circle(self.screen, dim, (x, y), width)
        head = self._to_screen(snapshot.head_xy[0, slot].cpu(), camera).tolist()
        pygame.draw.circle(self.screen, color, head, width * 1.15)
        heading = snapshot.heading[0, slot].item()
        tip = (head[0] + math.cos(heading) * width * 2, head[1] + math.sin(heading) * width * 2)
        pygame.draw.line(self.screen, color, head, tip, 2)

    def _draw_observation(self, observation) -> None:
        grid = observation.grid[0, self.followed].cpu()
        views = grid.shape[0] // self.channels_per_view
        columns = 2 * views  # each view is a 2-wide block of its channels
        cell = (PANEL_WIDTH - 10 * (columns + 1)) // columns
        for view in range(views):
            x = WORLD_VIEW_SIZE + 10 + view * 2 * (cell + 10)
            self.screen.blit(self.font.render(VIEW_NAMES[view], True, (230, 230, 230)), (x, 100))
        for channel in range(grid.shape[0]):
            view, kind = divmod(channel, self.channels_per_view)
            image = grid[channel].T.numpy()  # surfarray is (x, y)
            surface = pygame.surfarray.make_surface(image)
            surface.set_palette([(value, value, value) for value in range(256)])
            surface = pygame.transform.scale(surface, (cell, cell))
            x = WORLD_VIEW_SIZE + 10 + (view * 2 + kind % 2) * (cell + 10)
            y = 120 + (kind // 2) * (cell + 22)
            self.screen.blit(surface, (x, y))
            self.screen.blit(self.font.render(CHANNEL_NAMES[kind], True, (200, 200, 200)), (x, y + cell + 2))

    def _draw_text(self, snapshot: Snapshot) -> None:
        score = snapshot.score[0, self.followed].item()
        lines = [
            f"following slot {self.followed}  score {score:.0f}",
            f"{self.decisions_per_second:.1f} decisions/s  {'PAUSED' if self.paused else ''}",
            f"policy: {'deterministic' if self.deterministic else 'sampled'}" if self.policy else "bots only",
            "green learner  blue opponent",
        ]
        for index, line in enumerate(lines):
            self.screen.blit(self.font.render(line, True, (230, 230, 230)), (WORLD_VIEW_SIZE + 10, 10 + 22 * index))
        x = WORLD_VIEW_SIZE + 10
        for name, color in zip(STRATEGY_NAMES, STRATEGY_COLORS):
            label = self.font.render(name, True, color)
            self.screen.blit(label, (x, 10 + 22 * len(lines)))
            x += label.get_width() + 8


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="policy checkpoint; omit to watch scripted bots")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--speed", type=float, default=1.0, help="multiple of real time")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    policy, config = None, TrainConfig()
    if args.checkpoint:
        policy, config = load_policy(args.checkpoint, device)

    # One world; every policy slot uses the loaded policy, the rest stay scripted bots.
    arena = replace(config.arena, num_worlds=1, sticky_action_prob=0.0)
    if policy is None:
        arena = replace(arena, learner_snakes_per_world=0, opponent_snakes_per_world=0)
    env = SelfPlayArena(replace(config, arena=arena), device)
    real_time = 1.0 / (arena.physics_dt * arena.substeps_per_decision)
    Viewer(env, policy, device, real_time * args.speed).run()


if __name__ == "__main__":
    main()
