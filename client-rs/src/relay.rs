//! The WebSocket server the browser userscript connects to.
//!
//! Browser -> client: each binary message the game server sent, unchanged, and a text
//!   `{"type": "socket_opened", "server": "ws://ip:port/slither"}` whenever the page opens a new
//!   game connection (older scripts leave `server` out).
//! Client -> browser: `{"type": "steer", "angle": radians, "boost": bool}` or
//!   `{"type": "release"}` to hand the snake back to the mouse in the browser, and
//!   `{"type": "join_server", "ip": ..., "port": ...}` to move the page to another game server.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;

use crate::shared::{Shared, Steering};

/// What this client tells the browser: how to steer, and (with `--join-on-pid`) which game server
/// to be on.
#[derive(Debug, Clone)]
pub struct ToBrowser {
    pub steering: watch::Receiver<Option<Steering>>,
    pub server: watch::Receiver<Option<SocketAddr>>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BrowserEvent {
    SocketOpened {
        #[serde(default)]
        server: Option<String>,
    },
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BrowserCommand {
    Steer { angle: f32, boost: bool },
    Release,
    JoinServer { ip: String, port: u16 },
}

impl BrowserCommand {
    fn join_server(server: SocketAddr) -> Self {
        // The game builds its socket URL as "ws://" + ip + ":" + port, so IPv6 needs brackets.
        let ip = match server {
            SocketAddr::V4(v4) => v4.ip().to_string(),
            SocketAddr::V6(v6) => format!("[{}]", v6.ip()),
        };
        Self::JoinServer { ip, port: server.port() }
    }
}

impl From<Option<Steering>> for BrowserCommand {
    fn from(steering: Option<Steering>) -> Self {
        match steering {
            Some(Steering { angle, boost }) => Self::Steer { angle, boost },
            None => Self::Release,
        }
    }
}

/// Open the relay's listening socket. Port 0 takes any free port; the listener's address says which.
pub async fn listen(address: SocketAddr) -> anyhow::Result<TcpListener> {
    TcpListener::bind(address).await.with_context(|| {
        format!("listening for the browser on {address} (is another client using that port? pass --relay with another one)")
    })
}

/// Serve one browser at a time, forever.
pub async fn serve_browser(listener: TcpListener, shared: Arc<Shared>, to_browser: ToBrowser) -> anyhow::Result<()> {
    let address = listener.local_addr()?;
    eprintln!("relay: waiting for the browser on ws://{address}");
    loop {
        let (stream, peer) = listener.accept().await?;
        eprintln!("relay: browser connected from {peer}");
        shared.links().browser_connected = true;
        if let Err(error) = relay_browser(stream, &shared, to_browser.clone()).await {
            eprintln!("relay: browser connection ended: {error:#}");
        } else {
            eprintln!("relay: browser disconnected");
        }
        shared.links().browser_connected = false;
    }
}

async fn relay_browser(stream: TcpStream, shared: &Shared, to_browser: ToBrowser) -> anyhow::Result<()> {
    let ToBrowser { mut steering, mut server } = to_browser;
    let socket = tokio_tungstenite::accept_async(stream).await?;
    let (mut sink, mut from_browser) = socket.split();
    // Tell a freshly connected browser the current steering and server.
    steering.mark_changed();
    server.mark_changed();
    // Nothing steers when watching headless without a policy, and nothing picks the server unless
    // following another client; keep relaying regardless.
    let mut steering_open = true;
    let mut server_open = true;
    loop {
        tokio::select! {
            message = from_browser.next() => {
                let Some(message) = message else { return Ok(()) };
                match message? {
                    Message::Binary(bytes) => shared.world().apply_message(&bytes, Instant::now()),
                    Message::Text(text) => {
                        // A page that joined somewhere other than the server it should be on (it
                        // was already connecting when the target moved) is sent on again.
                        let joined = handle_event(&text, shared);
                        let target = *server.borrow();
                        if let (Some(joined), Some(target)) = (joined, target) {
                            if joined != target {
                                let command = BrowserCommand::join_server(target);
                                sink.send(Message::text(serde_json::to_string(&command)?)).await?;
                            }
                        }
                    }
                    Message::Close(_) => return Ok(()),
                    _ => {}
                }
            }
            changed = steering.changed(), if steering_open => {
                if changed.is_err() {
                    steering_open = false;
                    continue;
                }
                let command = BrowserCommand::from(*steering.borrow_and_update());
                sink.send(Message::text(serde_json::to_string(&command)?)).await?;
            }
            changed = server.changed(), if server_open => {
                if changed.is_err() {
                    server_open = false;
                    continue;
                }
                let Some(target) = *server.borrow_and_update() else { continue };
                let command = BrowserCommand::join_server(target);
                sink.send(Message::text(serde_json::to_string(&command)?)).await?;
            }
        }
    }
}

/// Apply a text event from the browser, returning the game server the page just joined, if it said.
fn handle_event(text: &str, shared: &Shared) -> Option<SocketAddr> {
    match serde_json::from_str::<BrowserEvent>(text) {
        Ok(BrowserEvent::SocketOpened { server }) => {
            shared.world().start_new_connection();
            let joined = server.as_deref().and_then(server_from_socket_url);
            if joined.is_some() {
                shared.links().game_server = joined;
            }
            joined
        }
        Err(error) => {
            eprintln!("relay: ignoring unexpected message from the browser ({error}): {text}");
            None
        }
    }
}

/// The game server a game socket URL (`ws://ip:port/slither`) points at.
fn server_from_socket_url(url: &str) -> Option<SocketAddr> {
    let host_and_port = url.strip_prefix("ws://")?.split('/').next()?;
    host_and_port.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::Phase;
    use tokio_tungstenite::connect_async;

    #[test]
    fn commands_match_the_userscript_format() {
        let steer = BrowserCommand::from(Some(Steering { angle: 1.5, boost: true }));
        assert_eq!(serde_json::to_string(&steer).unwrap(), r#"{"type":"steer","angle":1.5,"boost":true}"#);
        assert_eq!(serde_json::to_string(&BrowserCommand::from(None)).unwrap(), r#"{"type":"release"}"#);
        let join = BrowserCommand::join_server("94.20.222.150:444".parse().unwrap());
        assert_eq!(serde_json::to_string(&join).unwrap(), r#"{"type":"join_server","ip":"94.20.222.150","port":444}"#);
        let join_v6 = BrowserCommand::join_server("[2001:db8::1]:444".parse().unwrap());
        assert_eq!(serde_json::to_string(&join_v6).unwrap(), r#"{"type":"join_server","ip":"[2001:db8::1]","port":444}"#);
    }

    #[test]
    fn socket_opened_records_the_game_server() {
        let shared = Shared::default();
        handle_event(r#"{"type":"socket_opened","server":"ws://94.20.222.150:444/slither"}"#, &shared);
        assert_eq!(shared.links().game_server, Some("94.20.222.150:444".parse().unwrap()));
        // An older script that does not report the server leaves the last one in place.
        handle_event(r#"{"type":"socket_opened"}"#, &shared);
        assert_eq!(shared.links().game_server, Some("94.20.222.150:444".parse().unwrap()));
    }

    #[test]
    fn socket_urls_parse_to_servers() {
        assert_eq!(server_from_socket_url("ws://94.20.222.150:444/slither"), Some("94.20.222.150:444".parse().unwrap()));
        assert_eq!(server_from_socket_url("ws://[2001:db8::1]:475/slither"), Some("[2001:db8::1]:475".parse().unwrap()));
        assert_eq!(server_from_socket_url("http://example.com/"), None);
    }

    fn to_browser(steering: watch::Receiver<Option<Steering>>, server: watch::Receiver<Option<SocketAddr>>) -> ToBrowser {
        ToBrowser { steering, server }
    }

    #[tokio::test]
    async fn browser_packets_reach_the_world_and_steering_reaches_the_browser() {
        let listener = listen("127.0.0.1:0".parse().unwrap()).await.unwrap();
        let address = listener.local_addr().unwrap();
        let shared = Arc::new(Shared::default());
        let (steer, steering) = watch::channel(None);
        let (_no_server, server) = watch::channel(None);
        tokio::spawn(serve_browser(listener, shared.clone(), to_browser(steering, server)));

        let (mut browser, _) = loop {
            match connect_async(format!("ws://{address}")).await {
                Ok(connected) => break connected,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(20)).await,
            }
        };
        let initial = browser.next().await.unwrap().unwrap();
        assert_eq!(initial.into_text().unwrap().as_str(), r#"{"type":"release"}"#);

        browser.send(Message::text(r#"{"type":"socket_opened"}"#)).await.unwrap();
        let mut init = vec![b'a', 0, 0x54, 0x60, 1, 0x9b, 1, 44, 0, 144, 48];
        init.extend([1, 194, 0, 140, 5, 120, 0, 33, 0, 28, 1, 174, 15, 42]);
        browser.send(Message::binary(init)).await.unwrap();
        let joined = async {
            while shared.world().phase != Phase::Playing {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), joined).await.expect("init packet applied");
        assert_eq!(shared.world().constants.as_ref().unwrap().protocol_version, 15);

        steer.send_replace(Some(Steering { angle: 0.5, boost: false }));
        let command = browser.next().await.unwrap().unwrap();
        assert_eq!(command.into_text().unwrap().as_str(), r#"{"type":"steer","angle":0.5,"boost":false}"#);
    }

    #[tokio::test]
    async fn a_server_to_follow_reaches_the_browser_on_connect_and_on_change() {
        let listener = listen("127.0.0.1:0".parse().unwrap()).await.unwrap();
        let address = listener.local_addr().unwrap();
        let (_steer, steering) = watch::channel(None);
        let (follow, server) = watch::channel(Some("94.20.222.150:444".parse().unwrap()));
        tokio::spawn(serve_browser(listener, Arc::new(Shared::default()), to_browser(steering, server)));

        let (mut browser, _) = loop {
            match connect_async(format!("ws://{address}")).await {
                Ok(connected) => break connected,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(20)).await,
            }
        };
        let mut texts = Vec::new();
        for _ in 0..2 {
            texts.push(browser.next().await.unwrap().unwrap().into_text().unwrap().to_string());
        }
        assert!(texts.contains(&r#"{"type":"join_server","ip":"94.20.222.150","port":444}"#.to_owned()));

        follow.send_replace(Some("107.155.83.170:475".parse().unwrap()));
        let moved = browser.next().await.unwrap().unwrap();
        assert_eq!(moved.into_text().unwrap().as_str(), r#"{"type":"join_server","ip":"107.155.83.170","port":475}"#);
    }
}
