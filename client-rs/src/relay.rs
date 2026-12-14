//! The WebSocket server the browser userscript connects to.
//!
//! Browser -> client: each binary message the game server sent, unchanged, and a text
//!   `{"type": "socket_opened"}` whenever the page opens a new game connection.
//! Client -> browser: `{"type": "steer", "angle": radians, "boost": bool}` or
//!   `{"type": "release"}` to hand the snake back to the mouse in the browser.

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

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BrowserEvent {
    SocketOpened,
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BrowserCommand {
    Steer { angle: f32, boost: bool },
    Release,
}

impl From<Option<Steering>> for BrowserCommand {
    fn from(steering: Option<Steering>) -> Self {
        match steering {
            Some(Steering { angle, boost }) => Self::Steer { angle, boost },
            None => Self::Release,
        }
    }
}

/// Serve one browser at a time, forever.
pub async fn serve_browser(address: SocketAddr, shared: Arc<Shared>, steering: watch::Receiver<Option<Steering>>) -> anyhow::Result<()> {
    let listener = TcpListener::bind(address).await.with_context(|| format!("listening for the browser on {address}"))?;
    eprintln!("relay: waiting for the browser on ws://{address}");
    loop {
        let (stream, peer) = listener.accept().await?;
        eprintln!("relay: browser connected from {peer}");
        shared.links().browser_connected = true;
        if let Err(error) = relay_browser(stream, &shared, steering.clone()).await {
            eprintln!("relay: browser connection ended: {error:#}");
        } else {
            eprintln!("relay: browser disconnected");
        }
        shared.links().browser_connected = false;
    }
}

async fn relay_browser(stream: TcpStream, shared: &Shared, mut steering: watch::Receiver<Option<Steering>>) -> anyhow::Result<()> {
    let socket = tokio_tungstenite::accept_async(stream).await?;
    let (mut to_browser, mut from_browser) = socket.split();
    steering.mark_changed(); // tell a freshly connected browser the current steering
    // Nothing steers when watching headless without a policy; keep relaying regardless.
    let mut steering_open = true;
    loop {
        tokio::select! {
            message = from_browser.next() => {
                let Some(message) = message else { return Ok(()) };
                match message? {
                    Message::Binary(bytes) => shared.world().apply_message(&bytes, Instant::now()),
                    Message::Text(text) => handle_event(&text, shared),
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
                to_browser.send(Message::text(serde_json::to_string(&command)?)).await?;
            }
        }
    }
}

fn handle_event(text: &str, shared: &Shared) {
    match serde_json::from_str::<BrowserEvent>(text) {
        Ok(BrowserEvent::SocketOpened) => shared.world().start_new_connection(),
        Err(error) => eprintln!("relay: ignoring unexpected message from the browser ({error}): {text}"),
    }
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
    }

    #[tokio::test]
    async fn browser_packets_reach_the_world_and_steering_reaches_the_browser() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let shared = Arc::new(Shared::default());
        let (steer, steering) = watch::channel(None);
        tokio::spawn(serve_browser(address, shared.clone(), steering));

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
}
