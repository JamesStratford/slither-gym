use std::f32::consts::TAU;

use super::reader::PacketReader;
use super::{Carryover, DecodeError};

const U24_MAX: f32 = 16_777_215.0;
/// Snake directions in body-step packets are sixteen-bit fractions of a turn.
pub const DIRECTION_UNITS_PER_TURN: f32 = 65_536.0;

/// Constants the server sends when we join. Field names follow `GameConstants` in the gym.
#[derive(Debug, Clone, PartialEq)]
pub struct InitPacket {
    pub arena_radius: f32,
    pub growth_table_segments: u16,
    pub sector_size: u16,
    pub sector_count_along_edge: u16,
    pub turn_speed_divisor: f32,
    pub base_speed: f32,
    pub speed_per_scale: f32,
    pub boost_speed: f32,
    pub turn_per_frame: f32,
    pub turn_per_frame_secondary: f32,
    pub body_tightening: f32,
    pub protocol_version: u8,
    pub segment_spacing: f32,
    pub border_radius: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnakeRef {
    Me,
    Other(u16),
}

/// Whichever of a snake's heading, steering target and speed a movement packet carries.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HeadingChange {
    pub angle: Option<f32>,
    pub wanted_angle: Option<f32>,
    pub speed: Option<f32>,
}

/// Where a snake's new head point is, in one of the encodings the server picks between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BodyStep {
    Absolute { x: f32, y: f32, direction: Option<u16> },
    Offset { dx: f32, dy: f32 },
    /// One segment spacing from the previous head point, along `direction`, or along the
    /// previous point's direction when the packet leaves it out.
    Along { direction: Option<u16> },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyPoint {
    pub x: f32,
    pub y: f32,
    pub direction: Option<u16>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewSnake {
    pub id: u16,
    pub name: String,
    pub color: u8,
    pub angle: f32,
    pub wanted_angle: f32,
    pub speed: f32,
    pub fullness: f32,
    pub head: (f32, f32),
    /// Oldest (tail) first.
    pub body: Vec<BodyPoint>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Food {
    pub id: u32,
    pub sector: (u8, u8),
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub color: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LeaderboardEntry {
    pub name: String,
    pub segments: u16,
    pub fullness: f32,
    pub color: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ServerPacket {
    Init(InitPacket),
    SnakeTurned { snake: SnakeRef, change: HeadingChange },
    /// The snake's head reached a new body point; unless it `grew`, its tail lost one.
    SnakeStepped { snake: SnakeRef, step: BodyStep, grew: Option<f32> },
    SnakeAdded(NewSnake),
    SnakeRemoved { id: u16, killed: bool },
    FullnessChanged { id: u16, fullness: f32 },
    SnakeShrank { id: u16, fullness: Option<f32> },
    ExtraSegments(u8),
    FoodsAdded(Vec<Food>),
    FoodEaten { id: u32, eater: Option<u16> },
    SectorCleared { sector: (u8, u8) },
    Leaderboard { my_position: u8, rank: u16, player_count: u16, entries: Vec<LeaderboardEntry> },
    Died { longest_today: bool },
    Disconnected,
    Pong,
    /// A packet this client has no use for (minimap, victory message, server checks...).
    Ignored(char),
}

/// What the decoder knows about the connection, from the init packet.
#[derive(Debug, Clone, Copy)]
pub struct Context {
    pub protocol_version: u8,
    pub sector_size: f32,
    pub segment_spacing: f32,
}

pub fn decode_packet(packet: &[u8], context: Context, carryover: &mut Carryover) -> Result<ServerPacket, DecodeError> {
    let (&command, payload) = packet.split_first().ok_or(DecodeError::Empty)?;
    let mut reader = PacketReader::new(command, payload);
    let reader = &mut reader;
    let length = payload.len();
    Ok(match command {
        b'a' => ServerPacket::Init(decode_init(reader)?),
        b'e' | b'E' | b'3' | b'4' | b'5' | b'd' | b'7' => decode_turn(reader, command, length)?,
        b'g' | b'n' | b'G' | b'N' | b'+' | b'=' => decode_step(reader, command, length, context)?,
        b's' if length > 6 => ServerPacket::SnakeAdded(decode_new_snake(reader, context)?),
        b's' => ServerPacket::SnakeRemoved { id: reader.u16()?, killed: reader.u8()? == 1 },
        b'h' => ServerPacket::FullnessChanged { id: reader.u16()?, fullness: fraction(reader.u24()?) },
        b'r' => {
            let id = reader.u16()?;
            let fullness = if length >= 4 { Some(fraction(reader.u24()?)) } else { None };
            ServerPacket::SnakeShrank { id, fullness }
        }
        b'R' => ServerPacket::ExtraSegments(reader.u8()?),
        b'F' => ServerPacket::FoodsAdded(decode_sector_foods(reader, context)?),
        b'b' | b'f' => ServerPacket::FoodsAdded(vec![decode_single_food(reader, length, context, carryover)?]),
        b'c' | b'C' | b'<' => decode_food_eaten(reader, command, length, carryover)?,
        b'w' => ServerPacket::SectorCleared { sector: (reader.u8()?, reader.u8()?) },
        b'l' => decode_leaderboard(reader)?,
        b'v' => match reader.u8()? {
            2 => ServerPacket::Disconnected,
            kind => ServerPacket::Died { longest_today: kind == 1 },
        },
        b'p' => ServerPacket::Pong,
        other => ServerPacket::Ignored(other as char),
    })
}

fn fraction(value: u32) -> f32 {
    value as f32 / U24_MAX
}

fn byte_angle(value: u8) -> f32 {
    f32::from(value) * TAU / 256.0
}

fn byte_speed(value: u8) -> f32 {
    f32::from(value) / 18.0
}

fn decode_init(reader: &mut PacketReader) -> Result<InitPacket, DecodeError> {
    let arena_radius = reader.u24()? as f32;
    let growth_table_segments = reader.u16()?;
    let sector_size = reader.u16()?;
    let sector_count_along_edge = reader.u16()?;
    let turn_speed_divisor = f32::from(reader.u8()?) / 10.0;
    let base_speed = f32::from(reader.u16()?) / 100.0;
    let speed_per_scale = f32::from(reader.u16()?) / 100.0;
    let boost_speed = f32::from(reader.u16()?) / 100.0;
    let turn_per_frame = f32::from(reader.u16()?) / 1000.0;
    let turn_per_frame_secondary = f32::from(reader.u16()?) / 1000.0;
    let body_tightening = f32::from(reader.u16()?) / 1000.0;
    // Older servers stop here; the client then assumes these defaults.
    let protocol_version = if reader.has_more() { reader.u8()? } else { 2 };
    let segment_spacing = if reader.has_more() { f32::from(reader.u8()?) } else { 42.0 };
    if reader.remaining() >= 2 {
        reader.u16()?; // server id
    }
    let border_radius = if reader.remaining() >= 3 { reader.u24()? as f32 } else { arena_radius * 0.98 };
    Ok(InitPacket {
        arena_radius,
        growth_table_segments,
        sector_size,
        sector_count_along_edge,
        turn_speed_divisor,
        base_speed,
        speed_per_scale,
        boost_speed,
        turn_per_frame,
        turn_per_frame_secondary,
        body_tightening,
        protocol_version,
        segment_spacing,
        border_radius,
    })
}

/// Movement packets name the snake unless it is ours; the packet's length then says which of
/// angle, target angle and speed follow.
fn decode_turn(reader: &mut PacketReader, command: u8, length: usize) -> Result<ServerPacket, DecodeError> {
    let always_mine = matches!(command, b'd' | b'7');
    let snake = if always_mine || length <= 2 { SnakeRef::Me } else { SnakeRef::Other(reader.u16()?) };
    let fields_length = reader.remaining();
    let mut change = HeadingChange::default();
    match (command, fields_length) {
        (_, 3) => {
            change.angle = Some(byte_angle(reader.u8()?));
            change.wanted_angle = Some(byte_angle(reader.u8()?));
            change.speed = Some(byte_speed(reader.u8()?));
        }
        (b'e', 2) => {
            change.angle = Some(byte_angle(reader.u8()?));
            change.speed = Some(byte_speed(reader.u8()?));
        }
        (b'E' | b'4', 2) => {
            change.wanted_angle = Some(byte_angle(reader.u8()?));
            change.speed = Some(byte_speed(reader.u8()?));
        }
        (b'3' | b'5', 2) => {
            change.angle = Some(byte_angle(reader.u8()?));
            change.wanted_angle = Some(byte_angle(reader.u8()?));
        }
        (b'e', 1) => change.angle = Some(byte_angle(reader.u8()?)),
        (b'E' | b'4', 1) => change.wanted_angle = Some(byte_angle(reader.u8()?)),
        (b'3', 1) => change.speed = Some(byte_speed(reader.u8()?)),
        _ => return Ok(ServerPacket::Ignored(command as char)),
    }
    Ok(ServerPacket::SnakeTurned { snake, change })
}

fn decode_step(reader: &mut PacketReader, command: u8, length: usize, context: Context) -> Result<ServerPacket, DecodeError> {
    let grows = matches!(command, b'n' | b'N' | b'+');
    let (snake, step) = if context.protocol_version >= 15 {
        let mine = match command {
            b'G' | b'N' => true,
            b'=' => length == 6,
            b'+' => length == 9,
            _ => false,
        };
        let snake = if mine { SnakeRef::Me } else { SnakeRef::Other(reader.u16()?) };
        let step = if matches!(command, b'+' | b'=') {
            let direction = reader.u16()?;
            BodyStep::Absolute { x: f32::from(reader.u16()?), y: f32::from(reader.u16()?), direction: Some(direction) }
        } else {
            let explicit_direction = matches!((command, length), (b'G', 2) | (b'N', 5) | (b'g', 4) | (b'n', 7));
            BodyStep::Along { direction: if explicit_direction { Some(reader.u16()?) } else { None } }
        };
        (snake, step)
    } else {
        if matches!(command, b'+' | b'=') {
            return Ok(ServerPacket::Ignored(command as char));
        }
        let mine = matches!((command, length), (b'g', 4) | (b'G', 2) | (b'n', 7) | (b'N', 5));
        let snake = if mine { SnakeRef::Me } else { SnakeRef::Other(reader.u16()?) };
        let step = if matches!(command, b'g' | b'n') {
            BodyStep::Absolute { x: f32::from(reader.u16()?), y: f32::from(reader.u16()?), direction: None }
        } else {
            BodyStep::Offset { dx: f32::from(reader.u8()?) - 128.0, dy: f32::from(reader.u8()?) - 128.0 }
        };
        (snake, step)
    };
    let grew = if grows { Some(fraction(reader.u24()?)) } else { None };
    Ok(ServerPacket::SnakeStepped { snake, step, grew })
}

fn decode_new_snake(reader: &mut PacketReader, context: Context) -> Result<NewSnake, DecodeError> {
    let id = reader.u16()?;
    let angle = fraction(reader.u24()?) * TAU;
    reader.u8()?; // turning direction
    let wanted_angle = fraction(reader.u24()?) * TAU;
    let speed = f32::from(reader.u16()?) / 1000.0;
    let fullness = fraction(reader.u24()?);
    let color = reader.u8()?;
    let head = (reader.u24()? as f32 / 5.0, reader.u24()? as f32 / 5.0);
    let name = reader.short_string()?;
    reader.skip_short_bytes()?; // custom skin
    reader.u8()?; // cosmetic
    let body = decode_body(reader, context)?;
    Ok(NewSnake { id, name, color, angle, wanted_angle, speed, fullness, head, body })
}

/// The first point is absolute; each later one is a half-unit offset from the one before,
/// except that a final two-byte field is a direction one segment spacing on.
fn decode_body(reader: &mut PacketReader, context: Context) -> Result<Vec<BodyPoint>, DecodeError> {
    let mut body = Vec::new();
    if !reader.has_more() {
        return Ok(body);
    }
    let mut x = reader.u24()? as f32 / 5.0;
    let mut y = reader.u24()? as f32 / 5.0;
    body.push(BodyPoint { x, y, direction: None });
    while reader.has_more() {
        let mut direction = None;
        if reader.remaining() == 2 && context.protocol_version >= 15 {
            let units = reader.u16()?;
            let angle = f32::from(units) * TAU / DIRECTION_UNITS_PER_TURN;
            x += angle.cos() * context.segment_spacing;
            y += angle.sin() * context.segment_spacing;
            direction = Some(units);
        } else {
            x += (f32::from(reader.u8()?) - 127.0) / 2.0;
            y += (f32::from(reader.u8()?) - 127.0) / 2.0;
        }
        body.push(BodyPoint { x, y, direction });
    }
    Ok(body)
}

fn food_at(sector: (u8, u8), offset: (u8, u8), radius: f32, color: u8, context: Context) -> Food {
    let fine = context.sector_size / 256.0;
    Food {
        id: u32::from_be_bytes([sector.0, sector.1, offset.0, offset.1]),
        sector,
        x: f32::from(sector.0) * context.sector_size + f32::from(offset.0) * fine,
        y: f32::from(sector.1) * context.sector_size + f32::from(offset.1) * fine,
        radius,
        color,
    }
}

fn decode_sector_foods(reader: &mut PacketReader, context: Context) -> Result<Vec<Food>, DecodeError> {
    let sector = (reader.u8()?, reader.u8()?);
    let mut foods = Vec::with_capacity(reader.remaining() / 4);
    while reader.has_more() {
        let color = reader.u8()?;
        let offset = (reader.u8()?, reader.u8()?);
        let radius = f32::from(reader.u8()?) / 5.0;
        foods.push(food_at(sector, offset, radius, color, context));
    }
    Ok(foods)
}

fn decode_single_food(reader: &mut PacketReader, length: usize, context: Context, carryover: &mut Carryover) -> Result<Food, DecodeError> {
    if length >= 5 {
        carryover.food_sector = (reader.u8()?, reader.u8()?);
    }
    let offset = (reader.u8()?, reader.u8()?);
    if length == 4 || length == 6 {
        carryover.food_color = reader.u8()?;
    }
    let radius = f32::from(reader.u8()?) / 5.0;
    Ok(food_at(carryover.food_sector, offset, radius, carryover.food_color, context))
}

fn decode_food_eaten(reader: &mut PacketReader, command: u8, length: usize, carryover: &mut Carryover) -> Result<ServerPacket, DecodeError> {
    let reuses_sector = matches!((command, length), (b'c', 2) | (b'<', 4) | (b'C', 2));
    if !reuses_sector {
        carryover.eaten_sector = (reader.u8()?, reader.u8()?);
    }
    let (sector_x, sector_y) = carryover.eaten_sector;
    let (offset_x, offset_y) = (reader.u8()?, reader.u8()?);
    let eater = match command {
        b'<' => {
            carryover.eater_id = Some(reader.u16()?);
            carryover.eater_id
        }
        b'C' => carryover.eater_id,
        _ => None,
    };
    let id = u32::from_be_bytes([sector_x, sector_y, offset_x, offset_y]);
    Ok(ServerPacket::FoodEaten { id, eater })
}

fn decode_leaderboard(reader: &mut PacketReader) -> Result<ServerPacket, DecodeError> {
    let my_position = reader.u8()?;
    let rank = reader.u16()?;
    let player_count = reader.u16()?;
    let mut entries = Vec::new();
    while reader.has_more() {
        let segments = reader.u16()?;
        let fullness = fraction(reader.u24()?);
        let color = reader.u8()?;
        let name = reader.short_string()?;
        entries.push(LeaderboardEntry { name, segments, fullness, color });
    }
    Ok(ServerPacket::Leaderboard { my_position, rank, player_count, entries })
}
