"""Batched arena simulator: many independent worlds stepped together as torch tensors.

Each world is a circular arena (centred on the origin) with a fixed number of snake slots
and a food pool. Snakes die when their head touches another snake's body or leaves the
arena, and turn into food. Dead snakes stay dead until `respawn` is called.

Every update is dense and masked (no `nonzero`, boolean indexing or `.any()` checks) so the
GPU never waits on the CPU and the substep can be fused by `torch.compile`. Randomness uses
torch's global RNG because generator objects break compiled graphs; seed with
`torch.manual_seed`.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from slither_gym import mechanics
from slither_gym.config import ArenaConfig, GameConstants

BORDER = -1
SPAWN_CANDIDATES = 8
SPREAD_SPAWN_CANDIDATES = 16  # more tries when spawning apart from a pack
SPAWN_CLEARANCE = 400.0  # a spread spawn keeps at least this far from every body
NOT_KILLED = -2


@dataclass
class Snapshot:
    """Read-only world view consumed by the observation encoder and bots."""

    head_xy: torch.Tensor  # (B, S, 2)
    heading: torch.Tensor  # (B, S)
    radius: torch.Tensor  # (B, S)
    scale: torch.Tensor  # (B, S)
    score: torch.Tensor  # (B, S)
    alive: torch.Tensor  # (B, S) bool
    boosting: torch.Tensor  # (B, S) bool
    body_xy: torch.Tensor  # (B, S, L, 2), index 0 = newest point behind the head
    body_valid: torch.Tensor  # (B, S, L) bool
    food_xy: torch.Tensor  # (B, F, 2)
    food_value: torch.Tensor  # (B, F)
    food_alive: torch.Tensor  # (B, F) bool
    arena_radius: torch.Tensor  # (B,)
    team: torch.Tensor | None = None  # (B, S) team ids; None means every snake plays alone


@dataclass
class DecisionEvents:
    died: torch.Tensor  # (B, S) bool, died during this decision
    kills: torch.Tensor  # (B, S) float, snakes this one killed during this decision
    score_gain: torch.Tensor  # (B, S) food eaten minus boost cost while alive
    corpse_eaten: torch.Tensor  # (B, S) value of dead snakes' food eaten, a subset of score_gain
    score_at_death: torch.Tensor  # (B, S), 0 where the snake didn't die
    killed_by: torch.Tensor  # (B, S) long: killer slot, BORDER, or NOT_KILLED
    # (B, S, S) value of dead snakes' food eaten, by eater and by the snake it came from
    corpse_eaten_from: torch.Tensor | None = None


class Arena:
    def __init__(self, config: ArenaConfig, game: GameConstants | None = None,
                 device: torch.device | str = "cpu", compile: bool = False):
        self.config = config
        self.game = game or GameConstants()
        self.device = torch.device(device)
        self.mechanics = mechanics.Mechanics(self.game, config.max_segments, self.device)

        worlds, snakes, segments = config.num_worlds, config.snakes_per_world, config.max_segments
        self.num_worlds, self.num_snakes, self.num_segments = worlds, snakes, segments
        # The last food slot is a write sink for masked-out scatters and is never alive.
        self.trash_slot = config.natural_food_slots + config.dynamic_food_slots
        food_slots = self.trash_slot + 1

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        self.head_xy = zeros(worlds, snakes, 2)
        self.heading = zeros(worlds, snakes)
        self.target_heading = zeros(worlds, snakes)
        self.score = zeros(worlds, snakes)
        self.alive = zeros(worlds, snakes, dtype=torch.bool)
        self.boosting = zeros(worlds, snakes, dtype=torch.bool)
        self.trail = zeros(worlds, snakes, segments, 2)
        self.newest_point = zeros(worlds, snakes, dtype=torch.long)
        self.distance_since_point = zeros(worlds, snakes)
        self.boost_food_debt = zeros(worlds, snakes)

        self.food_xy = zeros(worlds, food_slots, 2)
        self.food_value = zeros(worlds, food_slots)
        self.food_alive = zeros(worlds, food_slots, dtype=torch.bool)
        self.food_lifetime = zeros(worlds, food_slots)
        self.food_from_corpse = zeros(worlds, food_slots, dtype=torch.bool)
        self.food_owner = torch.full((worlds, food_slots), -1, dtype=torch.long, device=self.device)  # corpse's slot
        self.corpse_eaten = zeros(worlds, snakes)
        self.corpse_eaten_from = zeros(worlds, snakes, snakes)
        self.dynamic_food_cursor = zeros(worlds, dtype=torch.long)

        self.arena_radius = zeros(worlds)
        self._snake_ids = torch.arange(snakes, device=self.device)
        self._is_behemoth_slot = self._snake_ids >= snakes - config.behemoths_per_world
        self.behemoth_worlds = torch.ones(worlds, dtype=torch.bool, device=self.device)  # (B,) set by the env
        self._segment_ids = torch.arange(segments, device=self.device)
        self._obstacle_owner = torch.cat((self._snake_ids.repeat_interleave(segments), self._snake_ids))
        self._tightening_ramp = _tightening_ramp(segments, self.device)

        self._substep = torch.compile(self._substep_eager) if compile else self._substep_eager

    # ------------------------------------------------------------------ derived properties

    @property
    def segment_count(self) -> torch.Tensor:
        return self.mechanics.segment_count(self.score)

    @property
    def scale(self) -> torch.Tensor:
        return mechanics.body_scale(self.segment_count)

    @property
    def radius(self) -> torch.Tensor:
        return mechanics.body_radius(self.scale)

    @property
    def settled_spacing(self) -> float:
        """Spacing deep body points converge to once tightening balances new points."""
        return self.game.segment_spacing * (1.0 - self.game.body_tightening)

    def body_points(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Body points ordered newest-first: (B, S, L, 2) and a validity mask (B, S, L)."""
        ring_index = torch.remainder(self.newest_point[..., None] - self._segment_ids, self.num_segments)
        points = torch.gather(self.trail, 2, ring_index[..., None].expand(-1, -1, -1, 2))
        valid = (self._segment_ids < self.segment_count[..., None]) & self.alive[..., None]
        return points, valid

    def snapshot(self) -> Snapshot:
        body_xy, body_valid = self.body_points()
        scale = self.scale
        return Snapshot(
            head_xy=self.head_xy, heading=self.heading, radius=mechanics.body_radius(scale),
            scale=scale, score=self.score, alive=self.alive, boosting=self.boosting,
            body_xy=body_xy, body_valid=body_valid, food_xy=self.food_xy[:, : self.trash_slot],
            food_value=self.food_value[:, : self.trash_slot], food_alive=self.food_alive[:, : self.trash_slot],
            arena_radius=self.arena_radius,
        )

    # ------------------------------------------------------------------ reset / respawn

    def reset(self) -> None:
        low, high = self.config.arena_radius_range
        self.arena_radius = low + (high - low) * self._uniform(self.num_worlds)
        self.alive.zero_()
        self.food_alive.zero_()
        self.food_from_corpse.zero_()
        self.food_owner.fill_(-1)
        self.dynamic_food_cursor.zero_()
        natural_slots = torch.zeros_like(self.food_alive)
        natural_slots[:, : self.config.natural_food_slots] = True
        self._place_natural_food(natural_slots)
        self.respawn(torch.ones_like(self.alive))

    def respawn(self, mask: torch.Tensor, apart_from: torch.Tensor | None = None) -> None:
        """Respawn snakes selected by `mask` (B, S) at clear spots, coiled up.

        `apart_from` (B, S, S) marks, for each slot, living snakes to spawn as far as possible
        from (its teammates, so a pack has to find each other), still clear of every body.
        """
        score = torch.where(mask, self._sample_spawn_score(), self.score)
        segments = self.mechanics.segment_count(score)
        radius = mechanics.body_radius(mechanics.body_scale(segments))

        coil = self._coil_offsets(segments, radius)  # (B, S, L, 2) newest-first
        coil = _rotate(coil, 2 * math.pi * self._uniform(self.num_worlds, self.num_snakes, 1))
        points = self._choose_spawn_points(apart_from)[:, :, None, :] + coil - coil[:, :, :1, :]

        ring_index = torch.remainder(-self._segment_ids, self.num_segments)
        trail = torch.empty_like(self.trail)
        trail[:, :, ring_index] = points
        direction = points[:, :, 0] - points[:, :, 1]
        heading = torch.atan2(direction[..., 1], direction[..., 0])

        self.score = score
        self.trail = torch.where(mask[..., None, None], trail, self.trail)
        self.head_xy = torch.where(mask[..., None], points[:, :, 0], self.head_xy)
        self.heading = torch.where(mask, heading, self.heading)
        self.target_heading = torch.where(mask, heading, self.target_heading)
        self.newest_point = self.newest_point.masked_fill(mask, 0)
        self.distance_since_point = self.distance_since_point.masked_fill(mask, 0.0)
        self.boost_food_debt = self.boost_food_debt.masked_fill(mask, 0.0)
        self.boosting = self.boosting & ~mask
        self.alive = self.alive | mask

    def _sample_spawn_score(self) -> torch.Tensor:
        low, high = self.config.big_spawn_score_range
        shape = (self.num_worlds, self.num_snakes)
        big_score = torch.exp(math.log(low) + (math.log(high) - math.log(low)) * self._uniform(*shape))
        is_big = self._uniform(*shape) < self.config.big_spawn_prob
        score = torch.where(is_big, big_score, self.config.start_score)
        low, high = self.config.behemoth_score_range
        behemoth_score = torch.exp(math.log(low) + (math.log(high) - math.log(low)) * self._uniform(*shape))
        is_behemoth = self._is_behemoth_slot[None, :] & self.behemoth_worlds[:, None]
        return torch.where(is_behemoth, behemoth_score, score)

    def _coil_offsets(self, segments: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
        """Archimedean spiral so long spawned snakes don't become arena-spanning walls."""
        spacing = self.settled_spacing
        pitch = ((2.0 * radius + 30.0) / (2.0 * math.pi))[..., None]  # radial growth per radian
        inner_radius = (2.0 * radius + 40.0)[..., None]
        arc = ((segments[..., None] - 1 - self._segment_ids).clamp_min(0) * spacing).float()
        theta = (torch.sqrt(inner_radius**2 + 2 * pitch * arc) - inner_radius) / pitch
        spiral_radius = inner_radius + pitch * theta
        return torch.stack((spiral_radius * torch.cos(theta), spiral_radius * torch.sin(theta)), dim=-1)

    def _choose_spawn_points(self, apart_from: torch.Tensor | None = None) -> torch.Tensor:
        """Per snake slot, the candidate point farthest from existing snakes: (B, S, 2). Slots with
        `apart_from` snakes take, among candidates clear of every body, the one farthest from them."""
        worlds, snakes = self.num_worlds, self.num_snakes
        candidates = SPREAD_SPAWN_CANDIDATES if apart_from is not None else SPAWN_CANDIDATES
        spread = 0.9 if apart_from is not None else 0.65
        spawn_radius = spread * self.arena_radius[:, None, None, None]
        candidate_xy = _uniform_disk(worlds, snakes, candidates, device=self.device) * spawn_radius

        body_xy, body_valid = self.body_points()
        stride = 6
        obstacles = body_xy[:, :, ::stride].reshape(worlds, 1, -1, 2)
        obstacle_valid = body_valid[:, :, ::stride].reshape(worlds, 1, 1, -1)
        distance_sq = _pairwise_distance_sq(candidate_xy.reshape(worlds, -1, 2), obstacles[:, 0])
        distance_sq = distance_sq.view(worlds, snakes, candidates, -1).masked_fill(~obstacle_valid, float("inf"))
        clearance = distance_sq.amin(dim=-1)  # (B, S, C)
        score = clearance
        if apart_from is not None:
            score = torch.where(apart_from.any(-1, keepdim=True) & self.alive.any(-1)[:, None, None],
                                self._spread_score(candidate_xy, clearance, apart_from), clearance)
        best = score.argmax(dim=-1)  # (B, S)
        return torch.gather(candidate_xy, 2, best[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)

    def _spread_score(self, candidate_xy: torch.Tensor, clearance: torch.Tensor, apart_from: torch.Tensor) -> torch.Tensor:
        """(B, S, C) distance from each candidate to the nearest living snake to keep apart from,
        for candidates clear of bodies; below zero for the rest, ranked by their clearance."""
        to_heads = ((candidate_xy[:, :, :, None] - self.head_xy[:, None, None]) ** 2).sum(-1)  # (B, S, C, J)
        keep_apart = (apart_from & self.alive[:, None, :])[:, :, None, :]
        nearest = to_heads.masked_fill(~keep_apart, float("inf")).amin(-1)
        clear = clearance >= SPAWN_CLEARANCE**2
        return torch.where(clear, nearest.clamp(max=1e12), clearance - 1e13)

    # ------------------------------------------------------------------ stepping

    def step(self, target_heading: torch.Tensor, boost: torch.Tensor) -> DecisionEvents:
        """Advance one agent decision (several physics substeps)."""
        target_heading = self.mechanics.quantize_heading(target_heading)
        self.target_heading = torch.where(self.alive, target_heading, self.heading)
        alive_at_start = self.alive.clone()
        score_before = self.score.clone()
        events = DecisionEvents(
            died=torch.zeros_like(self.alive), kills=torch.zeros_like(self.score),
            score_gain=torch.zeros_like(self.score), corpse_eaten=torch.zeros_like(self.score),
            score_at_death=torch.zeros_like(self.score), killed_by=torch.full_like(self.newest_point, NOT_KILLED),
        )
        self.corpse_eaten = torch.zeros_like(self.score)
        self.corpse_eaten_from = torch.zeros_like(self.corpse_eaten_from)
        for _ in range(self.config.substeps_per_decision):
            died, killer, score_now = self._substep(boost)
            events.score_at_death = torch.where(died, score_now, events.score_at_death)
            events.killed_by = torch.where(died, killer, events.killed_by)
            events.kills += _count_kills(killer, died)

        self._age_food()
        events.died = alive_at_start & ~self.alive
        final_score = torch.where(events.died, events.score_at_death, self.score)
        events.score_gain = final_score - score_before
        events.corpse_eaten = self.corpse_eaten
        events.corpse_eaten_from = self.corpse_eaten_from
        return events

    def _substep_eager(self, boost_request: torch.Tensor):
        self._move(boost_request)
        body_xy, body_valid = self.body_points()
        self._pay_boost_cost(body_xy)
        self._eat_food()
        died, killer = self._detect_collisions(body_xy, body_valid)
        score_now = self.score.clone()
        self._turn_into_food(died, body_xy, body_valid)
        self.alive = self.alive & ~died
        return died, killer, score_now

    def _move(self, boost_request: torch.Tensor) -> None:
        dt = self.config.physics_dt
        scale = self.scale
        self.boosting = boost_request & self.alive & (self.score >= self.config.boost_min_score)
        speed = torch.where(self.boosting, self.mechanics.boost_speed, self.mechanics.cruise_speed(scale))
        speed = speed * self.alive

        max_turn = self.mechanics.turn_rate(scale, speed) * dt
        turn = mechanics.wrap_angle(self.target_heading - self.heading)
        turn = torch.maximum(torch.minimum(turn, max_turn), -max_turn)
        self.heading = mechanics.wrap_angle(self.heading + turn * self.alive)

        direction = torch.stack((torch.cos(self.heading), torch.sin(self.heading)), dim=-1)
        self.head_xy = self.head_xy + direction * (speed * dt)[..., None]
        self._extend_trail(direction, speed * dt)

    def _extend_trail(self, direction: torch.Tensor, distance: torch.Tensor) -> None:
        spacing = self.game.segment_spacing
        self.distance_since_point = self.distance_since_point + distance
        max_new_points = math.ceil(self.mechanics.boost_speed * self.config.physics_dt / spacing)
        for _ in range(max_new_points):
            needs_point = self.distance_since_point >= spacing
            overshoot = self.distance_since_point - spacing
            new_point = self.head_xy - direction * overshoot[..., None]
            next_index = torch.remainder(self.newest_point + 1, self.num_segments)
            index = next_index[..., None, None].expand(-1, -1, 1, 2)
            current = torch.gather(self.trail, 2, index).squeeze(2)
            written = torch.where(needs_point[..., None], new_point, current)
            self.trail = self.trail.scatter(2, index, written[:, :, None, :])
            self.newest_point = torch.where(needs_point, next_index, self.newest_point)
            self.distance_since_point = self.distance_since_point - spacing * needs_point
            self._tighten_bodies(needs_point)

    def _tighten_bodies(self, mask: torch.Tensor) -> None:
        """The game's body tightening, run whenever a snake gains a new body point.

        Walking from the head toward the tail, each point (from the fourth newest on) moves
        toward its already-moved newer neighbour by a fraction w: p'[a] = (1-w) p[a] + w p'[a-1].
        This sequential recurrence is evaluated as a parallel prefix scan of affine maps.
        """
        if self.game.body_tightening == 0:
            return
        points, _ = self.body_points()
        weight = (self.game.body_tightening * self._tightening_ramp)[:, None]  # (L, 1)
        # Point a's map is p'[a] = factor[a] * p'[a-1] + offset[a]; composing maps along the
        # body leaves offset[a] = p'[a] because the newest point's factor is 0.
        factor = torch.broadcast_to(weight, points.shape).clone()
        offset = (1.0 - weight) * points
        shift = 1
        while shift < self.num_segments:
            earlier_factor = F.pad(factor[:, :, :-shift], (0, 0, shift, 0), value=1.0)
            earlier_offset = F.pad(offset[:, :, :-shift], (0, 0, shift, 0), value=0.0)
            offset = factor * earlier_offset + offset
            factor = factor * earlier_factor
            shift *= 2
        tightened = torch.where(mask[..., None, None], offset, points)
        ring_index = torch.remainder(self.newest_point[..., None] - self._segment_ids, self.num_segments)
        self.trail = self.trail.scatter(2, ring_index[..., None].expand(-1, -1, -1, 2), tightened)

    def _pay_boost_cost(self, body_xy: torch.Tensor) -> None:
        dt = self.config.physics_dt
        rate = self.config.boost_cost_per_second + self.config.boost_cost_per_second_per_score * self.score
        cost = rate * dt * self.boosting
        self.score = self.score - cost
        self.boost_food_debt = self.boost_food_debt + cost
        dropping = self.boost_food_debt >= self.config.boost_drop_unit
        tail_index = (self.segment_count - 1)[..., None, None].expand(-1, -1, 1, 2)
        tail_xy = torch.gather(body_xy, 2, tail_index).squeeze(2)
        self._spawn_dynamic_food(tail_xy, self.boost_food_debt, dropping)
        self.boost_food_debt = self.boost_food_debt.masked_fill(dropping, 0.0)

    def _eat_food(self) -> None:
        reach = self.radius + self.config.eat_radius_margin
        distance_sq = _pairwise_distance_sq(self.head_xy, self.food_xy)  # (B, S, F)
        in_reach = (distance_sq < reach[..., None] ** 2) & self.alive[..., None] & self.food_alive[:, None, :]
        distance_sq = distance_sq.masked_fill(~in_reach, float("inf"))
        nearest_distance, eater = distance_sq.min(dim=1)  # (B, F)
        eaten = torch.isfinite(nearest_distance)
        gained = torch.zeros_like(self.score).scatter_add(1, eater, self.food_value * eaten)
        from_corpse = torch.zeros_like(self.score).scatter_add(1, eater, self.food_value * (eaten & self.food_from_corpse))
        self.score = self.score + gained
        self.corpse_eaten = self.corpse_eaten + from_corpse
        snakes = self.num_snakes
        pair = eater * snakes + self.food_owner.clamp_min(0)
        eaten_by_owner = torch.zeros(self.num_worlds, snakes * snakes, device=self.device).scatter_add(
            1, pair, self.food_value * (eaten & self.food_from_corpse)
        )
        self.corpse_eaten_from = self.corpse_eaten_from + eaten_by_owner.view(self.num_worlds, snakes, snakes)
        self.food_alive = self.food_alive & ~eaten

    def _detect_collisions(self, body_xy: torch.Tensor, body_valid: torch.Tensor):
        """Return (died, killer) where killer is the snake slot hit, or BORDER."""
        worlds = self.num_worlds
        obstacle_xy = torch.cat((body_xy.reshape(worlds, -1, 2), self.head_xy), dim=1)
        obstacle_valid = torch.cat((body_valid.reshape(worlds, -1), self.alive), dim=1)
        owner = self._obstacle_owner
        radius = self.radius
        reach = (radius[:, :, None] + radius[:, owner][:, None, :]) * self.config.collision_tolerance

        penetration = _pairwise_distance_sq(self.head_xy, obstacle_xy) - reach**2
        ignored = ~obstacle_valid[:, None, :] | (owner[None, None, :] == self._snake_ids[None, :, None])
        penetration = penetration.masked_fill(ignored, float("inf"))
        deepest, deepest_index = penetration.min(dim=-1)
        hit_snake = (deepest < 0) & self.alive

        outside = self.head_xy.norm(dim=-1) > self.arena_radius[:, None]
        died = (hit_snake | outside) & self.alive
        killer = torch.where(hit_snake, owner[deepest_index], BORDER)
        return died, killer

    # Kept out of the compiled graph: Inductor (torch 2.11) crashes generating this fused kernel.
    @torch.compiler.disable
    def _turn_into_food(self, died: torch.Tensor, body_xy: torch.Tensor, body_valid: torch.Tensor) -> None:
        dropping = body_valid & died[..., None]
        value_per_point = self.config.death_food_fraction * self.score / self.segment_count
        jitter = self.radius[..., None, None] * _uniform_disk(*dropping.shape, device=self.device)
        worlds = self.num_worlds
        dropping_flat = dropping.reshape(worlds, -1)
        slot = self._spawn_dynamic_food(
            (body_xy + jitter).reshape(worlds, -1, 2),
            (value_per_point[..., None] * dropping).reshape(worlds, -1),
            dropping_flat,
        )
        self.food_from_corpse = self.food_from_corpse.scatter(1, slot, dropping_flat)
        self.food_from_corpse[:, self.trash_slot] = False
        owner = self._snake_ids.repeat_interleave(dropping.shape[-1]).expand(worlds, -1)
        self.food_owner = self.food_owner.scatter(1, slot, owner)
        self.food_owner[:, self.trash_slot] = -1

    def _spawn_dynamic_food(self, xy: torch.Tensor, value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Write masked items (B, K) into each world's dynamic food ring buffer; return their slots."""
        natural, dynamic = self.config.natural_food_slots, self.config.dynamic_food_slots
        rank = torch.cumsum(mask.long(), dim=1) - 1
        slot = natural + torch.remainder(self.dynamic_food_cursor[:, None] + rank, dynamic)
        slot = torch.where(mask, slot, self.trash_slot)
        self.food_xy = self.food_xy.scatter(1, slot[..., None].expand(-1, -1, 2), xy)
        self.food_value = self.food_value.scatter(1, slot, value)
        self.food_alive = self.food_alive.scatter(1, slot, mask)
        lifetime = torch.full_like(value, self.config.dynamic_food_lifetime_s)
        self.food_lifetime = self.food_lifetime.scatter(1, slot, lifetime)
        self.food_from_corpse = self.food_from_corpse.scatter(1, slot, torch.zeros_like(mask))
        self.food_owner = self.food_owner.scatter(1, slot, torch.full_like(slot, -1))
        self.food_alive[:, self.trash_slot] = False
        self.dynamic_food_cursor = torch.remainder(self.dynamic_food_cursor + mask.sum(dim=1), dynamic)
        return slot

    def _age_food(self) -> None:
        natural = self.config.natural_food_slots
        decision_seconds = self.config.physics_dt * self.config.substeps_per_decision
        is_dynamic = torch.zeros_like(self.food_alive)
        is_dynamic[:, natural:] = True
        self.food_lifetime = self.food_lifetime - decision_seconds * is_dynamic
        self.food_alive = self.food_alive & ~(is_dynamic & (self.food_lifetime <= 0))
        respawning = ~self.food_alive & ~is_dynamic
        respawning &= self._uniform(*respawning.shape) < self.config.natural_food_respawn_prob
        self._place_natural_food(respawning)

    def _place_natural_food(self, mask: torch.Tensor) -> None:
        low, high = self.config.natural_food_value_range
        xy = _uniform_disk(*mask.shape, device=self.device) * self.arena_radius[:, None, None]
        value = low + (high - low) * self._uniform(*mask.shape)
        self.food_xy = torch.where(mask[..., None], xy, self.food_xy)
        self.food_value = torch.where(mask, value, self.food_value)
        self.food_alive = self.food_alive | mask

    def _uniform(self, *shape: int) -> torch.Tensor:
        return torch.rand(shape, device=self.device)


def _tightening_ramp(segments: int, device) -> torch.Tensor:
    """Share of the full tightening pull by body point age (0 = newest): none for the three
    newest points, then ramping up over the next four."""
    age = torch.arange(segments, device=device, dtype=torch.float32)
    return ((age - 2.0) / 4.0).clamp(0.0, 1.0)


def _count_kills(killer: torch.Tensor, died: torch.Tensor) -> torch.Tensor:
    credited = died & (killer >= 0)
    return torch.zeros_like(killer, dtype=torch.float32).scatter_add(1, killer.clamp_min(0), credited.float())


def _pairwise_distance_sq(points_a: torch.Tensor, points_b: torch.Tensor) -> torch.Tensor:
    """(B, N, 2) x (B, M, 2) -> (B, N, M) squared distances, computed exactly (no matmul trick)."""
    delta_x = points_a[..., :, None, 0] - points_b[..., None, :, 0]
    delta_y = points_a[..., :, None, 1] - points_b[..., None, :, 1]
    return delta_x * delta_x + delta_y * delta_y


def _uniform_disk(*shape: int, device) -> torch.Tensor:
    radius = torch.sqrt(torch.rand(shape, device=device))
    angle = 2 * math.pi * torch.rand(shape, device=device)
    return torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=-1)


def _rotate(points: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(angle), torch.sin(angle)
    x, y = points[..., 0], points[..., 1]
    return torch.stack((x * cos - y * sin, x * sin + y * cos), dim=-1)
