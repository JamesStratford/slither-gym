//! Decoder for the binary packets the game server sends to its browser client.
//!
//! The browser keeps the WebSocket to the game server and forwards each received message to us
//! unchanged (see `userscript/relay.user.js`), so only the server-to-client direction is decoded
//! here. Only protocol versions 14 and later are supported: the live servers have used them for
//! years, and the older layouts differ in almost every packet.

mod packets;
mod reader;

pub use packets::{
    BodyPoint, BodyStep, Food, HeadingChange, InitPacket, LeaderboardEntry, NewSnake, ServerPacket, SnakeRef,
    DIRECTION_UNITS_PER_TURN,
};

use packets::{decode_packet, Context};
use thiserror::Error;

pub const MIN_PROTOCOL_VERSION: u8 = 14;

#[derive(Debug, Error, PartialEq)]
pub enum DecodeError {
    #[error("packet '{command}' ended early")]
    Truncated { command: char },
    #[error("empty packet")]
    Empty,
    #[error("server speaks protocol {0}; this client supports {MIN_PROTOCOL_VERSION} and later")]
    UnsupportedProtocol(u8),
}

/// Values a packet may leave out because the previous packet of its kind already sent them.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Carryover {
    food_sector: (u8, u8),
    food_color: u8,
    eaten_sector: (u8, u8),
    eater_id: Option<u16>,
}

/// Turns server messages into packets. Holds the per-connection state that later packets lean
/// on, so make a fresh one for each game connection.
#[derive(Debug)]
pub struct Decoder {
    context: Context,
    carryover: Carryover,
}

impl Default for Decoder {
    fn default() -> Self {
        let context = Context { protocol_version: MIN_PROTOCOL_VERSION, sector_size: 300.0, segment_spacing: 42.0 };
        Self { context, carryover: Carryover::default() }
    }
}

impl Decoder {
    /// Decode one WebSocket message, which may bundle several packets.
    pub fn decode_message(&mut self, message: &[u8]) -> Vec<Result<ServerPacket, DecodeError>> {
        split_message(message).into_iter().map(|packet| self.decode(packet)).collect()
    }

    fn decode(&mut self, packet: &[u8]) -> Result<ServerPacket, DecodeError> {
        let decoded = decode_packet(packet, self.context, &mut self.carryover)?;
        if let ServerPacket::Init(init) = &decoded {
            if init.protocol_version < MIN_PROTOCOL_VERSION {
                return Err(DecodeError::UnsupportedProtocol(init.protocol_version));
            }
            self.context = Context {
                protocol_version: init.protocol_version,
                sector_size: f32::from(init.sector_size),
                segment_spacing: init.segment_spacing,
            };
            self.carryover = Carryover::default();
        }
        Ok(decoded)
    }
}

/// A message whose first byte is below 32 is a bundle: each packet in it is preceded by its
/// length, in one byte (length + 32) when that byte would be 32 or more, otherwise in two.
fn split_message(message: &[u8]) -> Vec<&[u8]> {
    let Some(&first) = message.first() else { return Vec::new() };
    if first >= 32 {
        return vec![message];
    }
    let mut packets = Vec::new();
    let mut position = 0;
    while position < message.len() {
        let length;
        if message[position] < 32 {
            let Some(&low) = message.get(position + 1) else { break };
            length = usize::from(message[position]) << 8 | usize::from(low);
            position += 2;
        } else {
            length = usize::from(message[position] - 32);
            position += 1;
        }
        let end = (position + length).min(message.len());
        packets.push(&message[position..end]);
        position = end;
    }
    packets
}

#[cfg(test)]
mod tests;
