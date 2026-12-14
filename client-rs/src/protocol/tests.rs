use std::f32::consts::TAU;

use super::*;

fn u16_bytes(value: u16) -> [u8; 2] {
    value.to_be_bytes()
}

fn u24_bytes(value: u32) -> [u8; 3] {
    let [_, high, middle, low] = value.to_be_bytes();
    [high, middle, low]
}

fn init_packet(protocol_version: u8) -> Vec<u8> {
    let mut packet = vec![b'a'];
    packet.extend(u24_bytes(21_600)); // arena radius
    packet.extend(u16_bytes(411)); // growth table segments
    packet.extend(u16_bytes(300)); // sector size
    packet.extend(u16_bytes(144)); // sectors along edge
    packet.push(48); // turn speed divisor * 10
    packet.extend(u16_bytes(450)); // base speed * 100
    packet.extend(u16_bytes(140)); // speed per scale * 100
    packet.extend(u16_bytes(1400)); // boost speed * 100
    packet.extend(u16_bytes(33)); // turn per frame * 1000
    packet.extend(u16_bytes(28)); // secondary turn per frame * 1000
    packet.extend(u16_bytes(430)); // body tightening * 1000
    packet.push(protocol_version);
    packet.push(42); // segment spacing
    packet.extend(u16_bytes(7)); // server id
    packet.extend(u24_bytes(21_000)); // border radius
    packet
}

fn joined_decoder(protocol_version: u8) -> Decoder {
    let mut decoder = Decoder::default();
    decoder.decode_message(&init_packet(protocol_version)).pop().unwrap().unwrap();
    decoder
}

fn decode_one(decoder: &mut Decoder, packet: &[u8]) -> ServerPacket {
    let mut packets = decoder.decode_message(packet);
    assert_eq!(packets.len(), 1);
    packets.pop().unwrap().unwrap()
}

#[test]
fn init_reads_constants() {
    let ServerPacket::Init(init) = decode_one(&mut Decoder::default(), &init_packet(15)) else { panic!() };
    assert_eq!(init.arena_radius, 21_600.0);
    assert_eq!(init.growth_table_segments, 411);
    assert_eq!(init.sector_size, 300);
    assert!((init.base_speed - 4.5).abs() < 1e-6);
    assert!((init.body_tightening - 0.43).abs() < 1e-6);
    assert_eq!(init.protocol_version, 15);
    assert_eq!(init.segment_spacing, 42.0);
    assert_eq!(init.border_radius, 21_000.0);
}

#[test]
fn old_protocol_is_refused() {
    let result = Decoder::default().decode_message(&init_packet(11)).pop().unwrap();
    assert_eq!(result, Err(DecodeError::UnsupportedProtocol(11)));
}

#[test]
fn bundled_message_splits_into_packets() {
    let mut decoder = joined_decoder(15);
    let pong = b"p";
    let mut long_turn = vec![b'e'];
    long_turn.extend(u16_bytes(9));
    long_turn.extend([64, 128, 90]);
    // A leading byte below 32 marks a bundle, so it opens with a two-byte length.
    let mut message = u16_bytes(long_turn.len() as u16).to_vec();
    message.extend(&long_turn);
    message.push(32 + pong.len() as u8);
    message.extend(pong);
    let packets: Vec<_> = decoder.decode_message(&message).into_iter().map(Result::unwrap).collect();
    assert_eq!(packets.len(), 2);
    assert!(matches!(packets[0], ServerPacket::SnakeTurned { snake: SnakeRef::Other(9), .. }));
    assert_eq!(packets[1], ServerPacket::Pong);
}

#[test]
fn turn_packet_length_decides_owner_and_fields() {
    let mut decoder = joined_decoder(15);
    let ServerPacket::SnakeTurned { snake, change } = decode_one(&mut decoder, &[b'e', 64, 90]) else { panic!() };
    assert_eq!(snake, SnakeRef::Me);
    assert!((change.angle.unwrap() - TAU / 4.0).abs() < 1e-6);
    assert!((change.speed.unwrap() - 5.0).abs() < 1e-6);
    assert_eq!(change.wanted_angle, None);

    let ServerPacket::SnakeTurned { snake, change } = decode_one(&mut decoder, &[b'4', 0, 3, 128]) else { panic!() };
    assert_eq!(snake, SnakeRef::Other(3));
    assert!((change.wanted_angle.unwrap() - TAU / 2.0).abs() < 1e-6);
    assert_eq!(change.angle, None);
}

#[test]
fn step_packets_follow_protocol_fifteen_layout() {
    let mut decoder = joined_decoder(15);
    let mut own_step = vec![b'G'];
    own_step.extend(u16_bytes(16_384));
    let packet = decode_one(&mut decoder, &own_step);
    assert_eq!(packet, ServerPacket::SnakeStepped {
        snake: SnakeRef::Me,
        step: BodyStep::Along { direction: Some(16_384) },
        grew: None,
    });

    let mut other_growth = vec![b'+'];
    other_growth.extend(u16_bytes(5));
    other_growth.extend(u16_bytes(0));
    other_growth.extend(u16_bytes(1000));
    other_growth.extend(u16_bytes(2000));
    other_growth.extend(u24_bytes(16_777_215));
    let packet = decode_one(&mut decoder, &other_growth);
    assert_eq!(packet, ServerPacket::SnakeStepped {
        snake: SnakeRef::Other(5),
        step: BodyStep::Absolute { x: 1000.0, y: 2000.0, direction: Some(0) },
        grew: Some(1.0),
    });
}

#[test]
fn step_packets_follow_protocol_fourteen_layout() {
    let mut decoder = joined_decoder(14);
    let packet = decode_one(&mut decoder, &[b'G', 138, 118]);
    assert_eq!(packet, ServerPacket::SnakeStepped {
        snake: SnakeRef::Me,
        step: BodyStep::Offset { dx: 10.0, dy: -10.0 },
        grew: None,
    });
}

#[test]
fn new_snake_body_ends_with_a_direction_step() {
    let mut decoder = joined_decoder(15);
    let mut packet = vec![b's'];
    packet.extend(u16_bytes(12));
    packet.extend(u24_bytes(0)); // angle
    packet.push(48); // turning direction
    packet.extend(u24_bytes(0)); // wanted angle
    packet.extend(u16_bytes(5_000)); // speed * 1000
    packet.extend(u24_bytes(0)); // fullness
    packet.push(4); // color
    packet.extend(u24_bytes(5 * 1100)); // head x * 5
    packet.extend(u24_bytes(5 * 2000)); // head y * 5
    packet.push(3);
    packet.extend(b"bob");
    packet.push(0); // no custom skin
    packet.push(255); // no cosmetic
    packet.extend(u24_bytes(5 * 1000)); // tail x * 5
    packet.extend(u24_bytes(5 * 2000)); // tail y * 5
    packet.extend([127 + 20, 127]); // +10, 0
    packet.extend(u16_bytes(0)); // one spacing along +x
    let ServerPacket::SnakeAdded(snake) = decode_one(&mut decoder, &packet) else { panic!() };
    assert_eq!(snake.id, 12);
    assert_eq!(snake.name, "bob");
    assert_eq!(snake.head, (1100.0, 2000.0));
    assert!((snake.speed - 5.0).abs() < 1e-6);
    let points: Vec<_> = snake.body.iter().map(|point| (point.x, point.y)).collect();
    assert_eq!(points, vec![(1000.0, 2000.0), (1010.0, 2000.0), (1052.0, 2000.0)]);
}

#[test]
fn snake_removal_is_short_form() {
    let mut decoder = joined_decoder(15);
    assert_eq!(decode_one(&mut decoder, &[b's', 0, 12, 1]), ServerPacket::SnakeRemoved { id: 12, killed: true });
}

#[test]
fn foods_are_placed_within_their_sector() {
    let mut decoder = joined_decoder(15);
    let ServerPacket::FoodsAdded(foods) = decode_one(&mut decoder, &[b'F', 2, 3, 7, 128, 0, 50]) else { panic!() };
    assert_eq!(foods.len(), 1);
    assert_eq!((foods[0].x, foods[0].y), (750.0, 900.0));
    assert_eq!(foods[0].radius, 10.0);
    assert_eq!(foods[0].color, 7);
    assert_eq!(foods[0].id, u32::from_be_bytes([2, 3, 128, 0]));
}

#[test]
fn single_food_reuses_previous_sector_and_color() {
    let mut decoder = joined_decoder(15);
    decode_one(&mut decoder, &[b'b', 1, 1, 0, 0, 6, 25]);
    let ServerPacket::FoodsAdded(foods) = decode_one(&mut decoder, &[b'f', 64, 64, 25]) else { panic!() };
    assert_eq!(foods[0].sector, (1, 1));
    assert_eq!(foods[0].color, 6);
    assert_eq!((foods[0].x, foods[0].y), (375.0, 375.0));
}

#[test]
fn eaten_food_reuses_previous_sector_and_eater() {
    let mut decoder = joined_decoder(15);
    let first = decode_one(&mut decoder, &[b'<', 4, 5, 6, 7, 0, 33]);
    assert_eq!(first, ServerPacket::FoodEaten { id: u32::from_be_bytes([4, 5, 6, 7]), eater: Some(33) });
    let second = decode_one(&mut decoder, &[b'C', 8, 9]);
    assert_eq!(second, ServerPacket::FoodEaten { id: u32::from_be_bytes([4, 5, 8, 9]), eater: Some(33) });
}

#[test]
fn leaderboard_lists_entries() {
    let mut decoder = joined_decoder(15);
    let mut packet = vec![b'l', 1];
    packet.extend(u16_bytes(40));
    packet.extend(u16_bytes(500));
    packet.extend(u16_bytes(1200));
    packet.extend(u24_bytes(0));
    packet.push(2);
    packet.push(2);
    packet.extend(b"zz");
    let ServerPacket::Leaderboard { rank, player_count, entries, .. } = decode_one(&mut decoder, &packet) else { panic!() };
    assert_eq!((rank, player_count), (40, 500));
    assert_eq!(entries[0].name, "zz");
    assert_eq!(entries[0].segments, 1200);
}

#[test]
fn truncated_packet_is_an_error() {
    let mut decoder = joined_decoder(15);
    let result = decoder.decode_message(&[b'h', 0]).pop().unwrap();
    assert_eq!(result, Err(DecodeError::Truncated { command: 'h' }));
}
