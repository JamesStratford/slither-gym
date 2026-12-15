use std::net::SocketAddr;
use std::sync::{Mutex, MutexGuard};

use crate::world::World;

/// Where to steer our snake. `None` hands control back to whoever is at the browser.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Steering {
    /// World-space heading in radians.
    pub angle: f32,
    pub boost: bool,
}

#[derive(Debug, Default, Clone)]
pub struct LinkStatus {
    pub browser_connected: bool,
    pub policy_connected: bool,
    pub policy_round_trip_ms: Option<f32>,
    /// The game server this client is on, or was on most recently.
    pub game_server: Option<SocketAddr>,
}

/// State the network tasks write and the renderer or status printer reads.
#[derive(Default)]
pub struct Shared {
    world: Mutex<World>,
    links: Mutex<LinkStatus>,
}

impl Shared {
    pub fn world(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn links(&self) -> MutexGuard<'_, LinkStatus> {
        self.links.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}
