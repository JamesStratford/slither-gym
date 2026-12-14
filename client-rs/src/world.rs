//! The game as the server has described it so far: snakes, food, leaderboard.

use std::collections::{HashMap, VecDeque};
use std::f32::consts::TAU;
use std::time::Instant;

use crate::protocol::{
    BodyPoint, BodyStep, DecodeError, Decoder, Food, HeadingChange, InitPacket, LeaderboardEntry, NewSnake,
    ServerPacket, SnakeRef, DIRECTION_UNITS_PER_TURN,
};

/// The client moves a snake `speed / 4` units per 8 ms frame.
const UNITS_PER_SECOND_PER_SPEED: f32 = 125.0 / 4.0;
const MAX_SCALE: f32 = 6.0;
pub const BODY_RADIUS_PER_SCALE: f32 = 14.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// No game socket yet, or the server has not sent its constants.
    Waiting,
    Playing,
    Dead,
}

#[derive(Debug, Clone)]
pub struct Snake {
    pub id: u16,
    pub name: String,
    pub color: u8,
    pub angle: f32,
    pub wanted_angle: f32,
    pub speed: f32,
    pub fullness: f32,
    /// Oldest (tail) first; the last point is where the head was at the latest step.
    pub body: VecDeque<BodyPoint>,
    last_step_at: Instant,
}

impl Snake {
    fn from_packet(packet: NewSnake, now: Instant) -> Self {
        let mut body: VecDeque<BodyPoint> = packet.body.into();
        if body.is_empty() {
            body.push_back(BodyPoint { x: packet.head.0, y: packet.head.1, direction: None });
        }
        Self {
            id: packet.id,
            name: packet.name,
            color: packet.color,
            angle: packet.angle,
            wanted_angle: packet.wanted_angle,
            speed: packet.speed,
            fullness: packet.fullness,
            body,
            last_step_at: now,
        }
    }

    pub fn segment_count(&self) -> usize {
        self.body.len()
    }

    pub fn scale(&self) -> f32 {
        (1.0 + (self.segment_count() as f32 - 2.0) / 106.0).min(MAX_SCALE)
    }

    pub fn body_radius(&self) -> f32 {
        BODY_RADIUS_PER_SCALE * self.scale()
    }

    fn newest_point(&self) -> BodyPoint {
        *self.body.back().expect("a snake always has at least one body point")
    }

    /// Where the head is now: the server only reports a point each time the head has moved one
    /// segment spacing, so in between it is carried forward along its heading.
    pub fn head_at(&self, now: Instant, segment_spacing: f32) -> (f32, f32) {
        let point = self.newest_point();
        let elapsed = now.saturating_duration_since(self.last_step_at).as_secs_f32();
        let travelled = (self.speed * UNITS_PER_SECOND_PER_SPEED * elapsed).min(segment_spacing);
        (point.x + self.angle.cos() * travelled, point.y + self.angle.sin() * travelled)
    }

    /// Body points, newest (nearest the head) first.
    pub fn points_from_head(&self) -> impl Iterator<Item = &BodyPoint> {
        self.body.iter().rev()
    }

    fn turn(&mut self, change: HeadingChange) {
        if let Some(angle) = change.angle {
            self.angle = angle;
        }
        if let Some(wanted_angle) = change.wanted_angle {
            self.wanted_angle = wanted_angle;
        }
        if let Some(speed) = change.speed {
            self.speed = speed;
        }
    }

    fn step(&mut self, step: BodyStep, grew: Option<f32>, constants: &InitPacket, now: Instant) {
        let previous = self.newest_point();
        let point = match step {
            BodyStep::Absolute { x, y, direction } => BodyPoint { x, y, direction },
            BodyStep::Offset { dx, dy } => BodyPoint { x: previous.x + dx, y: previous.y + dy, direction: None },
            BodyStep::Along { direction } => {
                let units = direction.or(previous.direction).unwrap_or(0);
                let angle = f32::from(units) * TAU / DIRECTION_UNITS_PER_TURN;
                BodyPoint {
                    x: previous.x + angle.cos() * constants.segment_spacing,
                    y: previous.y + angle.sin() * constants.segment_spacing,
                    direction: Some(units),
                }
            }
        };
        self.body.push_back(point);
        match grew {
            Some(fullness) => self.fullness = fullness,
            None => self.drop_tail(),
        }
        self.last_step_at = now;
        self.tighten(constants.body_tightening);
    }

    fn drop_tail(&mut self) {
        if self.body.len() > 1 {
            self.body.pop_front();
        }
    }

    /// The server pulls each older point part of the way towards the next newer one after
    /// every step, ramping up over the first four, so bodies straighten as they trail.
    fn tighten(&mut self, body_tightening: f32) {
        let Some(anchor_index) = self.body.len().checked_sub(3).filter(|&index| index >= 1) else { return };
        let mut anchor = self.body[anchor_index];
        let mut pull = 0.0;
        for (distance, index) in (0..anchor_index).rev().enumerate() {
            if distance < 4 {
                pull = body_tightening * (distance + 1) as f32 / 4.0;
            }
            let point = &mut self.body[index];
            point.x += (anchor.x - point.x) * pull;
            point.y += (anchor.y - point.y) * pull;
            anchor = *point;
        }
    }
}

/// Converts a snake's segment count and fullness into the score the game shows.
#[derive(Debug, Clone, Default)]
struct ScoreTable {
    fullness_per_segment: Vec<f32>,
    cumulative_length: Vec<f32>,
}

impl ScoreTable {
    fn new(growth_table_segments: u16) -> Self {
        let segments = usize::from(growth_table_segments);
        let mut fullness_per_segment = Vec::with_capacity(segments + 1);
        let mut cumulative_length = Vec::with_capacity(segments + 1);
        for index in 0..=segments {
            let fullness = if index < segments {
                (1.0 - index as f32 / segments as f32).powf(2.25)
            } else {
                fullness_per_segment[index - 1]
            };
            let length = if index == 0 { 0.0 } else { cumulative_length[index - 1] + 1.0 / fullness_per_segment[index - 1] };
            fullness_per_segment.push(fullness);
            cumulative_length.push(length);
        }
        Self { fullness_per_segment, cumulative_length }
    }

    fn score(&self, segments: usize, fullness: f32) -> i32 {
        if self.cumulative_length.is_empty() {
            return 0;
        }
        let index = segments.min(self.cumulative_length.len() - 1);
        let length = self.cumulative_length[index] + fullness / self.fullness_per_segment[index];
        ((length - 1.0) * 15.0 - 5.0).floor() as i32
    }
}

#[derive(Debug, Default, Clone)]
pub struct Standings {
    pub rank: u16,
    pub player_count: u16,
    pub my_position: u8,
    pub entries: Vec<LeaderboardEntry>,
}

pub struct World {
    pub phase: Phase,
    pub constants: Option<InitPacket>,
    pub snakes: HashMap<u16, Snake>,
    pub my_id: Option<u16>,
    /// Segments the server counts towards our length that are not in the body yet.
    pub my_extra_segments: u8,
    pub foods: HashMap<u32, Food>,
    pub standings: Standings,
    /// Counts the games joined, so observers can tell a new life from the old one.
    pub joins: u64,
    pub last_decode_error: Option<DecodeError>,
    pub decode_error_count: u64,
    decoder: Decoder,
    scores: ScoreTable,
}

impl Default for World {
    fn default() -> Self {
        Self {
            phase: Phase::Waiting,
            constants: None,
            snakes: HashMap::new(),
            my_id: None,
            my_extra_segments: 0,
            foods: HashMap::new(),
            standings: Standings::default(),
            joins: 0,
            last_decode_error: None,
            decode_error_count: 0,
            decoder: Decoder::default(),
            scores: ScoreTable::default(),
        }
    }
}

impl World {
    /// Forget the previous game: the browser opened a new socket to a game server.
    pub fn start_new_connection(&mut self) {
        let joins = self.joins;
        *self = Self { joins, ..Self::default() };
    }

    pub fn apply_message(&mut self, message: &[u8], now: Instant) {
        for packet in self.decoder.decode_message(message) {
            match packet {
                Ok(packet) => self.apply_packet(packet, now),
                // Before the server's constants arrive (joined mid-game) the layout is a guess.
                Err(error) if self.constants.is_none() && !matches!(error, DecodeError::UnsupportedProtocol(_)) => {}
                Err(error) => {
                    self.decode_error_count += 1;
                    self.last_decode_error = Some(error);
                }
            }
        }
    }

    pub fn me(&self) -> Option<&Snake> {
        self.my_id.and_then(|id| self.snakes.get(&id))
    }

    pub fn segment_spacing(&self) -> f32 {
        self.constants.as_ref().map_or(42.0, |constants| constants.segment_spacing)
    }

    pub fn score_of(&self, snake: &Snake) -> i32 {
        let extra = if Some(snake.id) == self.my_id { usize::from(self.my_extra_segments) } else { 0 };
        self.scores.score(snake.segment_count() + extra, snake.fullness)
    }

    pub fn leaderboard_score(&self, entry: &LeaderboardEntry) -> i32 {
        self.scores.score(usize::from(entry.segments), entry.fullness)
    }

    fn resolve(&self, snake: SnakeRef) -> Option<u16> {
        match snake {
            SnakeRef::Me => self.my_id,
            SnakeRef::Other(id) => Some(id),
        }
    }

    pub(crate) fn apply_packet(&mut self, packet: ServerPacket, now: Instant) {
        match packet {
            ServerPacket::Init(init) => {
                self.scores = ScoreTable::new(init.growth_table_segments);
                self.constants = Some(init);
                self.snakes.clear();
                self.foods.clear();
                self.my_id = None;
                self.my_extra_segments = 0;
                self.phase = Phase::Playing;
                self.joins += 1;
            }
            ServerPacket::SnakeTurned { snake, change } => {
                if let Some(snake) = self.resolve(snake).and_then(|id| self.snakes.get_mut(&id)) {
                    snake.turn(change);
                }
            }
            ServerPacket::SnakeStepped { snake, step, grew } => {
                let Some(constants) = &self.constants else { return };
                if let Some(snake) = self.resolve(snake).and_then(|id| self.snakes.get_mut(&id)) {
                    snake.step(step, grew, constants, now);
                }
            }
            ServerPacket::SnakeAdded(new_snake) => {
                // The first snake the server describes after we join is ours.
                if self.my_id.is_none() && self.phase == Phase::Playing {
                    self.my_id = Some(new_snake.id);
                }
                self.snakes.insert(new_snake.id, Snake::from_packet(new_snake, now));
            }
            ServerPacket::SnakeRemoved { id, .. } => {
                self.snakes.remove(&id);
            }
            ServerPacket::FullnessChanged { id, fullness } => {
                if let Some(snake) = self.snakes.get_mut(&id) {
                    snake.fullness = fullness;
                }
            }
            ServerPacket::SnakeShrank { id, fullness } => {
                if let Some(snake) = self.snakes.get_mut(&id) {
                    snake.drop_tail();
                    if let Some(fullness) = fullness {
                        snake.fullness = fullness;
                    }
                }
            }
            ServerPacket::ExtraSegments(count) => self.my_extra_segments = count,
            ServerPacket::FoodsAdded(foods) => {
                self.foods.extend(foods.into_iter().map(|food| (food.id, food)));
            }
            ServerPacket::FoodEaten { id, .. } => {
                self.foods.remove(&id);
            }
            ServerPacket::SectorCleared { sector } => self.foods.retain(|_, food| food.sector != sector),
            ServerPacket::Leaderboard { my_position, rank, player_count, entries } => {
                self.standings = Standings { rank, player_count, my_position, entries };
            }
            ServerPacket::Died { .. } | ServerPacket::Disconnected => self.phase = Phase::Dead,
            ServerPacket::Pong | ServerPacket::Ignored(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constants() -> InitPacket {
        InitPacket {
            arena_radius: 21_600.0,
            growth_table_segments: 411,
            sector_size: 300,
            sector_count_along_edge: 144,
            turn_speed_divisor: 4.8,
            base_speed: 4.5,
            speed_per_scale: 1.4,
            boost_speed: 14.0,
            turn_per_frame: 0.033,
            turn_per_frame_secondary: 0.028,
            body_tightening: 0.0,
            protocol_version: 15,
            segment_spacing: 42.0,
            border_radius: 21_000.0,
        }
    }

    fn straight_snake(id: u16, length: usize) -> NewSnake {
        let body = (0..length).map(|index| BodyPoint { x: index as f32 * 42.0, y: 0.0, direction: Some(0) }).collect();
        NewSnake {
            id,
            name: format!("snake{id}"),
            color: 1,
            angle: 0.0,
            wanted_angle: 0.0,
            speed: 5.0,
            fullness: 0.5,
            head: ((length - 1) as f32 * 42.0, 0.0),
            body,
        }
    }

    fn joined_world(now: Instant) -> World {
        let mut world = World::default();
        world.apply_packet(ServerPacket::Init(constants()), now);
        world
    }

    #[test]
    fn first_snake_after_joining_is_mine() {
        let now = Instant::now();
        let mut world = joined_world(now);
        world.apply_packet(ServerPacket::SnakeAdded(straight_snake(7, 3)), now);
        world.apply_packet(ServerPacket::SnakeAdded(straight_snake(8, 3)), now);
        assert_eq!(world.my_id, Some(7));
        assert_eq!(world.joins, 1);
    }

    #[test]
    fn moving_keeps_length_and_growing_adds_a_segment() {
        let now = Instant::now();
        let mut world = joined_world(now);
        world.apply_packet(ServerPacket::SnakeAdded(straight_snake(7, 4)), now);
        let step = BodyStep::Along { direction: None };
        world.apply_packet(ServerPacket::SnakeStepped { snake: SnakeRef::Me, step, grew: None }, now);
        let me = world.me().unwrap();
        assert_eq!(me.segment_count(), 4);
        assert_eq!(me.body.back().unwrap().x, 4.0 * 42.0);
        assert_eq!(me.body.front().unwrap().x, 42.0);

        world.apply_packet(ServerPacket::SnakeStepped { snake: SnakeRef::Me, step, grew: Some(0.1) }, now);
        let me = world.me().unwrap();
        assert_eq!(me.segment_count(), 5);
        assert_eq!(me.fullness, 0.1);
    }

    #[test]
    fn tightening_pulls_older_points_towards_newer_ones() {
        let now = Instant::now();
        let mut snake = Snake::from_packet(straight_snake(1, 3), now);
        snake.body[0].y = 100.0;
        let mut tight = constants();
        tight.body_tightening = 0.5;
        snake.step(BodyStep::Absolute { x: 126.0, y: 0.0, direction: None }, Some(0.0), &tight, now);
        // Anchor is the third-newest point (index 1, at y = 0); index 0 moves 0.5/4 of the way.
        assert!((snake.body[0].y - 100.0 * (1.0 - 0.125)).abs() < 1e-4);
    }

    #[test]
    fn head_is_carried_forward_between_steps_up_to_one_spacing() {
        let start = Instant::now();
        let snake = Snake::from_packet(straight_snake(1, 2), start);
        let (x, _) = snake.head_at(start + std::time::Duration::from_millis(100), 42.0);
        assert!((x - (42.0 + 5.0 * UNITS_PER_SECOND_PER_SPEED * 0.1)).abs() < 1e-3);
        let (x, _) = snake.head_at(start + std::time::Duration::from_secs(5), 42.0);
        assert_eq!(x, 84.0);
    }

    #[test]
    fn eaten_and_cleared_food_disappears() {
        let now = Instant::now();
        let mut world = joined_world(now);
        let food = |id, sector| Food { id, sector, x: 0.0, y: 0.0, radius: 5.0, color: 0 };
        world.apply_packet(ServerPacket::FoodsAdded(vec![food(1, (0, 0)), food(2, (0, 0)), food(3, (1, 0))]), now);
        world.apply_packet(ServerPacket::FoodEaten { id: 3, eater: None }, now);
        world.apply_packet(ServerPacket::SectorCleared { sector: (0, 0) }, now);
        assert!(world.foods.is_empty());
    }

    #[test]
    fn score_matches_the_game_formula_for_a_new_snake() {
        let table = ScoreTable::new(411);
        // Two segments, empty: (1 + 1/f0 + 0 - 1) * 15 - 5 = 10.
        assert_eq!(table.score(2, 0.0), 10);
    }

    #[test]
    fn new_connection_keeps_only_the_join_count() {
        let now = Instant::now();
        let mut world = joined_world(now);
        world.apply_packet(ServerPacket::SnakeAdded(straight_snake(7, 3)), now);
        world.start_new_connection();
        assert_eq!(world.phase, Phase::Waiting);
        assert!(world.snakes.is_empty());
        assert_eq!(world.joins, 1);
    }
}
