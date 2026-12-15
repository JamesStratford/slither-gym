//! Direct connection to slither.io's game servers, with no browser in the loop.
//!
//! The relay path (`relay.rs`, `userscript/relay.user.js`) borrows the official browser client's
//! connection. This module instead talks to the game servers itself: it fetches the server list,
//! opens the WebSocket, answers the server's version packet the way the official client does, asks
//! for a snake, and from then on sends the steering this client decides. Inbound packets go through
//! the same decoder as the relay path (`world::apply_message`), so only the outbound side is new.
//!
//! The protocol constants below (client version, the `cpw` setup blob, the server-list file, and
//! the spawn and steering byte layouts) were read from the live slither.io client. A game update
//! can change the first three; `bootstrap` re-reads them from the live client at startup and falls
//! back to these when it cannot reach it.
//!
//! Caveat: as of this writing the live official servers complete the handshake up to the version
//! packet and then reset any client whose WebSocket upgrade is not byte-for-byte a browser's, even
//! when every game byte that follows matches the official client exactly. In other words they
//! fingerprint the handshake to keep non-browser clients out, so this path reaches the version
//! exchange against them but not an actual join. It is still a complete client for a server that
//! does not fingerprint the handshake (a private or self-hosted server, or the official servers if
//! they drop that check). Getting past the check on the official servers would mean impersonating a
//! browser to defeat their bot protection, which this client does not attempt.

use std::f32::consts::TAU;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{anyhow, bail, Context as _};
use futures_util::{SinkExt, StreamExt};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::{header::ORIGIN, HeaderValue};
use tokio_tungstenite::tungstenite::Message;

use crate::shared::{Shared, Steering};
use crate::world::Phase;

/// slither.io host, used both for the HTTP bootstrap and as the WebSocket `Origin` the game servers
/// require (they drop connections that arrive without it).
const HOST: &str = "slither.io";
const ORIGIN_URL: &str = "http://slither.io";
/// A desktop-browser User-Agent; the game's front end can drop clients that arrive without one.
const USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/// Fallbacks for the values `bootstrap` reads from the live client, as last seen in the shipped
/// client. Update these if slither.io changes and the bootstrap cannot reach the live client.
const FALLBACK_CLIENT_VERSION: u16 = 291;
const FALLBACK_SERVER_LIST_PATH: &str = "/i80124.txt";
const FALLBACK_CPW: [u8; 20] =
    [54, 206, 204, 169, 97, 178, 74, 136, 124, 117, 14, 210, 106, 236, 8, 208, 136, 213, 140, 111];

const PING_INTERVAL: Duration = Duration::from_millis(250);
const RECONNECT_DELAY: Duration = Duration::from_secs(2);
/// How long to wait for our snake to appear after the handshake before giving up and reconnecting.
const JOIN_TIMEOUT: Duration = Duration::from_secs(15);

const PING_BYTE: u8 = 251;
const BOOST_START_BYTE: u8 = 253;
const BOOST_STOP_BYTE: u8 = 254;
const VERSION_COMMAND: u8 = b'6';
const SPAWN_COMMAND: u8 = 115;
/// The two setup packets the official client sends on open: a mode request, then the "c"
/// cluster-setup packet that servers without a forced cluster-auth blob expect. Without the second
/// the server simply waits, then drops the connection, so both must go out before the join.
const SETUP_PACKETS: [&[u8]; 2] = [&[1], &[b'c', 0]];

/// How the player joins: the name over the snake and its colour.
#[derive(Debug, Clone)]
pub struct Join {
    pub nick: String,
    /// Snake colour, 0..=8, as the official client's skin picker sends it.
    pub color: u8,
    /// Force a single server instead of choosing from the live list.
    pub server: Option<SocketAddr>,
}

/// The volatile pieces of the join, read from the live client when possible.
#[derive(Debug, Clone)]
struct Protocol {
    client_version: u16,
    cpw: [u8; 20],
    server_list_path: String,
}

impl Default for Protocol {
    fn default() -> Self {
        Self {
            client_version: FALLBACK_CLIENT_VERSION,
            cpw: FALLBACK_CPW,
            server_list_path: FALLBACK_SERVER_LIST_PATH.to_owned(),
        }
    }
}

/// One game server from slither's live server list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Server {
    pub ip: String,
    pub port: u16,
    /// Whether the official client's own server choice considers it (it only picks active ones).
    pub active: bool,
    /// The number the official client weights its own pick by. Compared with in-game totals it
    /// behaves like spare room (higher means emptier); it is not a live player count.
    pub room: u16,
}

/// The live server list, as the official client sees it.
pub async fn live_servers() -> anyhow::Result<Vec<Server>> {
    let protocol = bootstrap().await.unwrap_or_default();
    let list = http_get(&protocol.server_list_path).await.context("fetching the server list")?;
    Ok(decode_server_list(&list))
}

/// Connect to the game, play until the snake dies or the connection drops, then reconnect, forever.
pub async fn run(join: Join, shared: Arc<Shared>, steering: watch::Receiver<Option<Steering>>) -> anyhow::Result<()> {
    let protocol = bootstrap().await.unwrap_or_else(|error| {
        eprintln!("direct: using built-in protocol constants ({error:#})");
        Protocol::default()
    });
    loop {
        if let Err(error) = play_once(&protocol, &join, &shared, steering.clone()).await {
            eprintln!("direct: {error:#}");
        }
        shared.links().browser_connected = false;
        tokio::time::sleep(RECONNECT_DELAY).await;
    }
}

async fn play_once(
    protocol: &Protocol,
    join: &Join,
    shared: &Shared,
    steering: watch::Receiver<Option<Steering>>,
) -> anyhow::Result<()> {
    let server = choose_server(join, protocol).await?;
    eprintln!("direct: connecting to {}:{}", server.ip, server.port);
    play(&server, protocol, join, shared, steering).await
}

/// Pick the forced server if given, otherwise an active one from the live list.
async fn choose_server(join: &Join, protocol: &Protocol) -> anyhow::Result<Server> {
    if let Some(forced) = join.server {
        return Ok(Server { ip: forced.ip().to_string(), port: forced.port(), active: true, room: 0 });
    }
    let list = http_get(&protocol.server_list_path).await.context("fetching the server list")?;
    let servers = decode_server_list(&list);
    let active: Vec<&Server> = servers.iter().filter(|server| server.active).collect();
    let pool = if active.is_empty() { servers.iter().collect() } else { active };
    let pick = pool.get(random_u32() as usize % pool.len().max(1)).copied();
    pick.cloned().ok_or_else(|| anyhow!("the server list was empty"))
}

async fn play(
    server: &Server,
    protocol: &Protocol,
    join: &Join,
    shared: &Shared,
    mut steering: watch::Receiver<Option<Steering>>,
) -> anyhow::Result<()> {
    let url = format!("ws://{}:{}/slither", server.ip, server.port);
    let mut request = url.into_client_request()?;
    let headers = request.headers_mut();
    // The game servers require the Origin they serve from, and expect a browser User-Agent.
    headers.insert(ORIGIN, HeaderValue::from_static(ORIGIN_URL));
    headers.insert("User-Agent", HeaderValue::from_static(USER_AGENT));
    let (socket, _) = connect_async(request).await.context("opening the game socket")?;
    let (mut to_server, mut from_server) = socket.split();

    shared.world().start_new_connection();
    {
        let mut links = shared.links();
        links.browser_connected = true;
        links.game_server = format!("{}:{}", server.ip, server.port).parse().ok();
    }
    for packet in SETUP_PACKETS {
        to_server.send(Message::binary(packet.to_vec())).await?;
    }

    let mut handshaken = false;
    let mut handshaken_at = None;
    let mut last_angle_byte = None;
    let mut last_boost = None;
    let mut steering_open = true;
    let mut ping = tokio::time::interval(PING_INTERVAL);
    ping.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            message = from_server.next() => {
                let Some(message) = message else { return Ok(()) };
                match message? {
                    Message::Binary(bytes) => {
                        if std::env::var_os("SLITHER_DEBUG").is_some() {
                            let head: Vec<u8> = bytes.iter().take(8).copied().collect();
                            eprintln!("direct: <- {} bytes, first='{}' ({:?})", bytes.len(), bytes.first().map_or(' ', |&b| b as char), head);
                        }
                        if !handshaken && bytes.first() == Some(&VERSION_COMMAND) {
                            answer_version(&bytes, protocol, join, &mut to_server).await?;
                            handshaken = true;
                            handshaken_at = Some(Instant::now());
                            if std::env::var_os("SLITHER_DEBUG").is_some() {
                                eprintln!("direct: -> answered version, sent client id + spawn");
                            }
                        }
                        shared.world().apply_message(&bytes, Instant::now());
                        if shared.world().phase == Phase::Dead {
                            return Ok(()); // reconnect for the next life, as the browser pressed Play
                        }
                    }
                    Message::Ping(payload) => to_server.send(Message::Pong(payload)).await?,
                    Message::Close(_) => return Ok(()),
                    _ => {}
                }
            }
            _ = ping.tick() => {
                if handshaken {
                    to_server.send(Message::binary(vec![PING_BYTE])).await?;
                }
                if let Some(at) = handshaken_at {
                    if shared.world().phase != Phase::Playing && at.elapsed() > JOIN_TIMEOUT {
                        bail!("no snake joined within {JOIN_TIMEOUT:?}");
                    }
                }
            }
            changed = steering.changed(), if steering_open => {
                if changed.is_err() {
                    steering_open = false;
                    continue;
                }
                let wanted = *steering.borrow_and_update();
                if handshaken {
                    send_steering(wanted, &mut last_angle_byte, &mut last_boost, &mut to_server).await?;
                }
            }
        }
    }
}

type Sink = futures_util::stream::SplitSink<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<TcpStream>>,
    Message,
>;

/// Reply to the server's version packet the way the official client does: a 24-char-plus client id
/// it generates, then the spawn request. The game does not check the id against the challenge; the
/// computed anti-bot secret the older protocol required is gone.
async fn answer_version(version_packet: &[u8], protocol: &Protocol, join: &Join, to_server: &mut Sink) -> anyhow::Result<()> {
    let version = &version_packet[1..];
    if !version.iter().all(|&byte| (65..=122).contains(&byte)) {
        bail!("server sent an implausible version string");
    }
    to_server.send(Message::binary(client_id().to_vec())).await?;
    to_server.send(Message::binary(spawn_packet(protocol, join))).await?;
    Ok(())
}

async fn send_steering(
    steering: Option<Steering>,
    last_angle_byte: &mut Option<u8>,
    last_boost: &mut Option<bool>,
    to_server: &mut Sink,
) -> anyhow::Result<()> {
    let Some(Steering { angle, boost }) = steering else { return Ok(()) };
    let byte = angle_byte(angle);
    if *last_angle_byte != Some(byte) {
        *last_angle_byte = Some(byte);
        to_server.send(Message::binary(vec![byte])).await?;
    }
    if *last_boost != Some(boost) {
        *last_boost = Some(boost);
        to_server.send(Message::binary(vec![if boost { BOOST_START_BYTE } else { BOOST_STOP_BYTE }])).await?;
    }
    Ok(())
}

/// The outbound steering byte: the turn as a 251st of a full turn, clamped to the byte the server
/// reads back (`floor(251 * angle / 2π)`, 0..=250).
fn angle_byte(angle: f32) -> u8 {
    let turns = angle.rem_euclid(TAU) / TAU;
    (((250.0 + 1.0) * turns).floor() as i64).clamp(0, 250) as u8
}

/// The 27-byte client id the live client sends after the version packet: each byte is a random
/// ASCII letter, upper or lower case. The client builds it from `65 + {0,32} + rand(0..26)`; the
/// alphabet term in its source resolves to zero on the live page, so only the case and jitter
/// remain. The server checks the bytes are letters but does not tie them to the version.
fn client_id() -> [u8; 27] {
    let mut id = [0u8; 27];
    for byte in &mut id {
        let lower_case = if random_u32() & 1 == 0 { 0 } else { 32 };
        let letter = (random_u32() % 26) as u8;
        *byte = b'A' + lower_case + letter;
    }
    id
}

/// The spawn request (`115`): protocol tag, client version, the `cpw` setup blob, colour, and the
/// UTF-8 nickname, matching the live client's `ws.onopen` byte layout.
fn spawn_packet(protocol: &Protocol, join: &Join) -> Vec<u8> {
    let nick: Vec<u8> = join.nick.bytes().take(24).collect();
    let mut packet = Vec::with_capacity(8 + 20 + nick.len());
    packet.push(SPAWN_COMMAND);
    packet.push(30);
    packet.push((protocol.client_version >> 8) as u8);
    packet.push((protocol.client_version & 0xff) as u8);
    packet.extend_from_slice(&protocol.cpw);
    packet.push(join.color);
    packet.push(nick.len() as u8);
    packet.extend_from_slice(&nick);
    packet.push(0);
    packet.push(255);
    packet
}

/// Read the volatile join constants from the live client: the game script names the server-list
/// file, the client version and the `cpw` blob.
async fn bootstrap() -> anyhow::Result<Protocol> {
    let index = http_get("/").await.context("fetching the landing page")?;
    let script = find_game_script(&index).context("finding the game script")?;
    let code = http_get(&format!("/s/{script}")).await.context("fetching the game script")?;
    Ok(Protocol {
        client_version: scan_number(&code, "var client_version=")
            .and_then(|value| u16::try_from(value).ok())
            .unwrap_or(FALLBACK_CLIENT_VERSION),
        cpw: scan_cpw(&code).unwrap_or(FALLBACK_CPW),
        server_list_path: scan_server_list_path(&code).unwrap_or_else(|| FALLBACK_SERVER_LIST_PATH.to_owned()),
    })
}

fn find_game_script(index: &str) -> Option<String> {
    let start = index.find("game")?;
    let rest = &index[start..];
    let end = rest.find(".js")? + 3;
    let candidate = &rest[..end];
    candidate.strip_prefix("game").map(|_| candidate.to_owned())
}

fn scan_number(code: &str, marker: &str) -> Option<u64> {
    let after = &code[code.find(marker)? + marker.len()..];
    let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

fn scan_cpw(code: &str) -> Option<[u8; 20]> {
    let after = &code[code.find("var cpw=[")? + "var cpw=[".len()..];
    let list = &after[..after.find(']')?];
    let values: Vec<u8> = list.split(',').filter_map(|value| value.trim().parse().ok()).collect();
    values.try_into().ok()
}

fn scan_server_list_path(code: &str) -> Option<String> {
    let marker = ".io/";
    let mut from = 0;
    while let Some(found) = code[from..].find(marker) {
        let after = &code[from + found + marker.len()..];
        if let Some(rest) = after.strip_prefix('i') {
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            if !digits.is_empty() && rest[digits.len()..].starts_with(".txt") {
                return Some(format!("/i{digits}.txt"));
            }
        }
        from += found + marker.len();
    }
    None
}

/// Minimal HTTP/1.1 GET over plain TCP (slither.io serves these over port 80), de-chunking the body
/// when the server uses chunked transfer encoding. Enough for the two text files the join needs.
async fn http_get(path: &str) -> anyhow::Result<String> {
    let mut stream = TcpStream::connect((HOST, 80)).await?;
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {HOST}\r\nUser-Agent: {USER_AGENT}\r\nOrigin: {ORIGIN_URL}\r\nAccept: */*\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await?;
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await?;
    let split = response.windows(4).position(|window| window == b"\r\n\r\n").context("no HTTP header terminator")?;
    let headers = String::from_utf8_lossy(&response[..split]).to_ascii_lowercase();
    let body = &response[split + 4..];
    let bytes = if headers.contains("transfer-encoding: chunked") { dechunk(body) } else { body.to_vec() };
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(line_end) = body.windows(2).position(|window| window == b"\r\n") else { break };
        let size = usize::from_str_radix(String::from_utf8_lossy(&body[..line_end]).trim(), 16).unwrap_or(0);
        if size == 0 {
            break;
        }
        let start = line_end + 2;
        let end = (start + size).min(body.len());
        out.extend_from_slice(&body[start..end]);
        body = &body[(end + 2).min(body.len())..];
    }
    out
}

/// Decode the packed server list (`loadSos` in the client): a cipher over the string yields bytes,
/// grouped into one entry per server. Only IPv4 entries are kept, which is all this client connects
/// to.
fn decode_server_list(packed: &str) -> Vec<Server> {
    let bytes = packed.as_bytes();
    if bytes.is_empty() {
        return Vec::new();
    }
    let mut decoded = Vec::with_capacity(bytes.len() / 2);
    let (mut value, mut cipher_advance, mut high_nibble) = (0u32, 0u32, false);
    for &char_byte in &bytes[1..] {
        let mut nibble = (i64::from(char_byte) - 97 - i64::from(cipher_advance)) % 26;
        if nibble < 0 {
            nibble += 26;
        }
        value = value * 16 + nibble as u32;
        cipher_advance += 7;
        if high_nibble {
            decoded.push(value as u8);
            value = 0;
            high_nibble = false;
        } else {
            high_nibble = true;
        }
    }
    group_servers(&decoded)
}

/// One server entry, in field order: active flag, four IPv4 octets, sixteen IPv6 bytes, two port
/// bytes, two player-count bytes, one cluster byte, two server-id bytes.
fn group_servers(decoded: &[u8]) -> Vec<Server> {
    const ENTRY_LEN: usize = 1 + 4 + 16 + 2 + 2 + 1 + 2;
    let mut servers = Vec::new();
    for entry in decoded.chunks_exact(ENTRY_LEN) {
        let active = entry[0] <= 26;
        let ip = format!("{}.{}.{}.{}", entry[1], entry[2], entry[3], entry[4]);
        let port = u16::from(entry[21]) << 8 | u16::from(entry[22]);
        let room = u16::from(entry[23]) << 8 | u16::from(entry[24]);
        servers.push(Server { ip, port, active, room });
    }
    servers
}

/// A small, dependency-free PRNG for the client id and server pick; neither needs real randomness.
fn random_u32() -> u32 {
    use std::cell::Cell;
    thread_local!(static STATE: Cell<u64> = Cell::new(seed()));
    STATE.with(|state| {
        let mut x = state.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state.set(x);
        (x >> 32) as u32
    })
}

fn seed() -> u64 {
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |since| since.as_nanos() as u64);
    nanos | 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_byte_spans_the_turn() {
        assert_eq!(angle_byte(0.0), 0);
        assert_eq!(angle_byte(TAU), 0);
        assert_eq!(angle_byte(TAU / 2.0), 125);
        assert_eq!(angle_byte(-TAU / 4.0), angle_byte(3.0 * TAU / 4.0));
        assert!((0..=250).contains(&angle_byte(TAU - 0.0001)));
    }

    #[test]
    fn spawn_packet_matches_the_client_layout() {
        let protocol = Protocol::default();
        let join = Join { nick: "bot".to_owned(), color: 4, server: None };
        let packet = spawn_packet(&protocol, &join);
        assert_eq!(packet[0], SPAWN_COMMAND);
        assert_eq!(packet[1], 30);
        assert_eq!(packet[2], (FALLBACK_CLIENT_VERSION >> 8) as u8);
        assert_eq!(packet[3], (FALLBACK_CLIENT_VERSION & 0xff) as u8);
        assert_eq!(&packet[4..24], &FALLBACK_CPW);
        assert_eq!(packet[24], 4);
        assert_eq!(packet[25], 3);
        assert_eq!(&packet[26..29], b"bot");
        assert_eq!(&packet[29..], &[0, 255]);
    }

    #[test]
    fn nickname_is_capped_at_24_bytes() {
        let join = Join { nick: "x".repeat(40), color: 0, server: None };
        let packet = spawn_packet(&Protocol::default(), &join);
        assert_eq!(packet[25], 24);
    }

    #[test]
    fn client_id_is_27_random_letters() {
        let id = client_id();
        assert_eq!(id.len(), 27);
        assert!(id.iter().all(|&byte| byte.is_ascii_uppercase() || byte.is_ascii_lowercase()));
    }

    /// Encode a byte the way the client's cipher reads it, so the decoder can be checked end to end.
    fn encode(bytes: &[u8]) -> String {
        let mut out = String::from("a");
        let mut cipher_advance = 0i64;
        for &byte in bytes {
            for nibble in [byte >> 4, byte & 0x0f] {
                let code = 97 + (i64::from(nibble) + cipher_advance).rem_euclid(26);
                out.push(code as u8 as char);
                cipher_advance += 7;
            }
        }
        out
    }

    #[test]
    fn decode_server_list_round_trips_an_entry() {
        let mut entry = vec![0]; // active flag (<= 26)
        entry.extend_from_slice(&[203, 0, 113, 7]); // IPv4
        entry.extend_from_slice(&[0; 16]); // IPv6 (absent)
        entry.extend_from_slice(&[1, 188]); // port 444
        entry.extend_from_slice(&[0, 50]); // player count
        entry.push(5); // cluster
        entry.extend_from_slice(&[0, 9]); // server id
        let servers = decode_server_list(&encode(&entry));
        assert_eq!(servers, vec![Server { ip: "203.0.113.7".to_owned(), port: 444, active: true, room: 50 }]);
    }

    #[test]
    fn scanners_read_the_live_client_shape() {
        let code = r#"...var client_version=291;var cpw=[54,206,204,169,97,178,74,136,124,117,14,210,106,236,8,208,136,213,140,111];...getData("https://slither.io/i80124.txt",o);"#;
        assert_eq!(scan_number(code, "var client_version="), Some(291));
        assert_eq!(scan_cpw(code), Some(FALLBACK_CPW));
        assert_eq!(scan_server_list_path(code).as_deref(), Some("/i80124.txt"));
    }

    #[test]
    fn find_game_script_pulls_the_versioned_name() {
        let index = r#"<script src="//slither.io/s/game1107249518.js" type="text/javascript"></script>"#;
        assert_eq!(find_game_script(index).as_deref(), Some("game1107249518.js"));
    }
}
