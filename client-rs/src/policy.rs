//! Drives our snake from the gym's policy bridge (`uv run slither-bridge`), speaking the JSON
//! protocol documented in `gym/slither_gym/bridge.py`: this client takes the place of the old
//! `gym/client/script.js` userscript on the bridge's side.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

use crate::shared::{Shared, Steering};
use crate::world::{Phase, Snake, World};

/// Covers the policy's view at its widest zoom (1700 radius, corners).
const VIEW_DISTANCE: f32 = 2500.0;
/// Long bodies reach into view from heads further away than the view itself.
const SNAKE_HEAD_DISTANCE: f32 = VIEW_DISTANCE * 2.0;
const DEFAULT_DECISION_INTERVAL: Duration = Duration::from_millis(133);
const REPLY_TIMEOUT: Duration = Duration::from_secs(2);
const RECONNECT_DELAY: Duration = Duration::from_secs(2);
const IDLE_POLL: Duration = Duration::from_millis(50);

#[derive(Debug, Serialize, PartialEq)]
pub struct SnakeState {
    /// The game's id for the snake: the bridge's `--team` mode recognises teammates by it.
    pub id: u16,
    pub x: f32,
    pub y: f32,
    pub ang: f32,
    pub sc: f32,
    pub sp: f32,
    pub score: i32,
    /// Flattened `[x0, y0, x1, y1, ...]`, newest (nearest the head) first.
    pub parts: Vec<f32>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct Arena {
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct GameState {
    pub arena: Arena,
    pub me: SnakeState,
    pub snakes: Vec<SnakeState>,
    /// Flattened `[x0, y0, radius0, ...]`.
    pub foods: Vec<f32>,
    /// The game server we're on: with `--team`, the bridge only pairs clients on the same one.
    pub server: Option<ServerAddress>,
}

#[derive(Debug, Serialize, PartialEq, Clone)]
pub struct ServerAddress {
    pub ip: String,
    pub po: u16,
}

impl From<std::net::SocketAddr> for ServerAddress {
    fn from(address: std::net::SocketAddr) -> Self {
        Self { ip: address.ip().to_string(), po: address.port() }
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ServerConstants {
    nsp1: f32,
    nsp2: f32,
    nsp3: f32,
    mamu: f32,
    spangdv: f32,
    cst: f32,
    default_msl: f32,
    mscps: u16,
    grd: f32,
    flux_grd: f32,
    protocol_version: u8,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
enum BridgeRequest {
    Constants(ServerConstants),
    State(GameState),
}

#[derive(Debug, Deserialize)]
struct BridgeReply {
    #[serde(rename = "type")]
    kind: String,
    payload: Option<ActionPayload>,
}

#[derive(Debug, Deserialize)]
struct ActionPayload {
    angle: f32,
    boost: u8,
    decision_ms: Option<f64>,
}

fn distance_squared(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)
}

fn describe_snake(world: &World, snake: &Snake, now: Instant) -> SnakeState {
    let (x, y) = snake.head_at(now, world.segment_spacing());
    SnakeState {
        id: snake.id,
        x,
        y,
        ang: snake.angle,
        sc: snake.scale(),
        sp: snake.speed,
        score: world.score_of(snake),
        parts: snake.points_from_head().flat_map(|point| [point.x, point.y]).collect(),
    }
}

/// What the policy sees this tick, or `None` while we have no live snake.
pub fn game_state(world: &World, now: Instant) -> Option<GameState> {
    if world.phase != Phase::Playing {
        return None;
    }
    let constants = world.constants.as_ref()?;
    let me = world.me()?;
    let me_state = describe_snake(world, me, now);
    let head = (me_state.x, me_state.y);
    let snakes = world
        .snakes
        .values()
        .filter(|snake| snake.id != me.id)
        .map(|snake| describe_snake(world, snake, now))
        .filter(|snake| distance_squared((snake.x, snake.y), head) < SNAKE_HEAD_DISTANCE.powi(2))
        .collect();
    let foods = world
        .foods
        .values()
        .filter(|food| distance_squared((food.x, food.y), head) < VIEW_DISTANCE.powi(2))
        .flat_map(|food| [food.x, food.y, food.radius])
        .collect();
    let center = constants.arena_radius;
    Some(GameState {
        arena: Arena { x: center, y: center, radius: constants.border_radius },
        me: me_state,
        snakes,
        foods,
        server: None,
    })
}

pub fn server_constants(world: &World) -> Option<ServerConstants> {
    let constants = world.constants.as_ref()?;
    Some(ServerConstants {
        nsp1: constants.base_speed,
        nsp2: constants.speed_per_scale,
        nsp3: constants.boost_speed,
        mamu: constants.turn_per_frame,
        spangdv: constants.turn_speed_divisor,
        cst: constants.body_tightening,
        default_msl: constants.segment_spacing,
        mscps: constants.growth_table_segments,
        grd: constants.arena_radius,
        flux_grd: constants.border_radius,
        protocol_version: constants.protocol_version,
    })
}

/// Keep a connection to the bridge, reconnecting forever, and steer by its replies.
pub async fn drive_from_bridge(url: String, shared: Arc<Shared>, steering: watch::Sender<Option<Steering>>) {
    let mut reported_failure = false;
    loop {
        match connect_async(url.as_str()).await {
            Ok((socket, _)) => {
                eprintln!("policy: connected to the bridge at {url}");
                reported_failure = false;
                shared.links().policy_connected = true;
                if let Err(error) = run_session(socket, &shared, &steering).await {
                    eprintln!("policy: bridge connection ended: {error:#}");
                }
                shared.links().policy_connected = false;
                shared.links().policy_round_trip_ms = None;
            }
            Err(error) if !reported_failure => {
                eprintln!("policy: cannot reach the bridge at {url} ({error}); retrying every {RECONNECT_DELAY:?}");
                reported_failure = true;
            }
            Err(_) => {}
        }
        steering.send_replace(None);
        tokio::time::sleep(RECONNECT_DELAY).await;
    }
}

async fn run_session(
    socket: WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>,
    shared: &Shared,
    steering: &watch::Sender<Option<Steering>>,
) -> anyhow::Result<()> {
    let (mut to_bridge, mut from_bridge) = socket.split();
    let mut decision_interval = DEFAULT_DECISION_INTERVAL;
    let mut constants_sent_for_join = None;
    loop {
        let (state, constants, join) = {
            let world = shared.world();
            let now = Instant::now();
            (game_state(&world, now), server_constants(&world), world.joins)
        };
        let Some(mut state) = state else {
            if steering.borrow().is_some() {
                steering.send_replace(None);
            }
            tokio::time::sleep(IDLE_POLL).await;
            continue;
        };
        if constants_sent_for_join != Some(join) {
            if let Some(constants) = constants {
                send(&mut to_bridge, &BridgeRequest::Constants(constants)).await?;
            }
            constants_sent_for_join = Some(join);
        }
        state.server = shared.links().game_server.map(ServerAddress::from);
        let sent_at = Instant::now();
        send(&mut to_bridge, &BridgeRequest::State(state)).await?;
        let action = tokio::time::timeout(REPLY_TIMEOUT, next_action(&mut from_bridge))
            .await
            .map_err(|_| anyhow::anyhow!("no reply from the bridge within {REPLY_TIMEOUT:?}"))??;
        shared.links().policy_round_trip_ms = Some(sent_at.elapsed().as_secs_f32() * 1000.0);
        steering.send_replace(Some(Steering { angle: action.angle, boost: action.boost == 1 }));
        if let Some(milliseconds) = action.decision_ms.filter(|value| *value > 0.0) {
            decision_interval = Duration::from_secs_f64(milliseconds / 1000.0);
        }
        tokio::time::sleep_until((sent_at + decision_interval).into()).await;
    }
}

async fn send<S>(sink: &mut S, request: &BridgeRequest) -> anyhow::Result<()>
where
    S: SinkExt<Message> + Unpin,
    S::Error: std::error::Error + Send + Sync + 'static,
{
    sink.send(Message::text(serde_json::to_string(request)?)).await?;
    Ok(())
}

async fn next_action<S>(source: &mut S) -> anyhow::Result<ActionPayload>
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    while let Some(message) = source.next().await {
        let Message::Text(text) = message? else { continue };
        let reply: BridgeReply = serde_json::from_str(&text)?;
        if reply.kind == "action" {
            return reply.payload.ok_or_else(|| anyhow::anyhow!("action reply without a payload"));
        }
    }
    anyhow::bail!("the bridge closed the connection")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{BodyPoint, Food, InitPacket, NewSnake, ServerPacket};

    fn world_with_me_and_neighbours(now: Instant) -> World {
        let mut world = World::default();
        let init = InitPacket {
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
            body_tightening: 0.43,
            protocol_version: 15,
            segment_spacing: 42.0,
            border_radius: 21_000.0,
        };
        world.apply_packet(ServerPacket::Init(init), now);
        for (id, x) in [(1, 10_000.0), (2, 10_500.0), (3, 20_000.0)] {
            let body = vec![BodyPoint { x: x - 42.0, y: 10_000.0, direction: None }, BodyPoint { x, y: 10_000.0, direction: None }];
            let snake = NewSnake {
                id,
                name: String::new(),
                color: 0,
                angle: 0.0,
                wanted_angle: 0.0,
                speed: 0.0,
                fullness: 0.0,
                head: (x, 10_000.0),
                body,
            };
            world.apply_packet(ServerPacket::SnakeAdded(snake), now);
        }
        let food = |id, x| Food { id, sector: (0, 0), x, y: 10_000.0, radius: 5.0, color: 0 };
        world.apply_packet(ServerPacket::FoodsAdded(vec![food(1, 10_100.0), food(2, 14_000.0)]), now);
        world
    }

    #[test]
    fn state_matches_the_bridge_payload() {
        let now = Instant::now();
        let world = world_with_me_and_neighbours(now);
        let state = game_state(&world, now).unwrap();
        assert_eq!(state.arena, Arena { x: 21_600.0, y: 21_600.0, radius: 21_000.0 });
        assert_eq!((state.me.x, state.me.y), (10_000.0, 10_000.0));
        assert_eq!(state.me.parts, vec![10_000.0, 10_000.0, 9_958.0, 10_000.0]);
        assert_eq!(state.snakes.len(), 1, "the far snake is out of view");
        assert_eq!(state.foods, vec![10_100.0, 10_000.0, 5.0]);

        let json = serde_json::to_value(BridgeRequest::State(state)).unwrap();
        assert_eq!(json["type"], "state");
        assert!(json["payload"]["me"]["parts"].is_array());
        assert!(json["payload"]["me"]["id"].is_u64());
        assert!(json["payload"].as_object().unwrap().contains_key("server"));
    }

    #[test]
    fn constants_use_the_server_names() {
        let world = world_with_me_and_neighbours(Instant::now());
        let json = serde_json::to_value(BridgeRequest::Constants(server_constants(&world).unwrap())).unwrap();
        assert_eq!(json["type"], "constants");
        assert_eq!(json["payload"]["mscps"], 411);
        assert_eq!(json["payload"]["protocol_version"], 15);
    }

    #[test]
    fn no_state_before_joining() {
        assert!(game_state(&World::default(), Instant::now()).is_none());
    }
}
