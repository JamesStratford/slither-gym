mod policy;
mod protocol;
mod relay;
mod render;
mod shared;
mod world;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use tokio::sync::watch;

use render::Control;
use shared::{Shared, Steering};

/// Rust client for slither.io. The browser keeps the connection to the game (run
/// `userscript/relay.user.js` there); this client decodes what the server sends, draws it, and
/// steers the snake by mouse or by the slither-gym policy bridge.
#[derive(Debug, Parser)]
#[command(version)]
struct Arguments {
    /// Run without a window, printing a status line every few seconds.
    #[arg(long)]
    headless: bool,
    /// Where the browser userscript connects.
    #[arg(long, default_value = "127.0.0.1:10044")]
    relay: SocketAddr,
    /// Steer by the policy bridge at this URL (`uv run slither-bridge`), e.g. ws://127.0.0.1:10043.
    /// Without it the window steers by mouse, and headless mode only watches.
    #[arg(long)]
    policy: Option<String>,
    /// Seconds between headless status lines.
    #[arg(long, default_value_t = 5)]
    status_interval: u64,
}

fn main() -> anyhow::Result<()> {
    let arguments = Arguments::parse();
    let shared = Arc::new(Shared::default());
    let (steering, steering_updates) = watch::channel(None::<Steering>);
    let network = run_network(arguments.relay, arguments.policy.clone(), shared.clone(), steering.clone(), steering_updates);

    if arguments.headless {
        let runtime = tokio::runtime::Runtime::new()?;
        return runtime.block_on(async {
            tokio::spawn(print_status(shared, Duration::from_secs(arguments.status_interval.max(1))));
            network.await
        });
    }

    let control = if arguments.policy.is_some() { Control::Policy } else { Control::Mouse };
    std::thread::Builder::new().name("network".into()).spawn(move || {
        let runtime = tokio::runtime::Runtime::new().expect("starting the network runtime");
        if let Err(error) = runtime.block_on(network) {
            eprintln!("network stopped: {error:#}");
            std::process::exit(1);
        }
    })?;
    macroquad::Window::from_config(render::window_config(), render::run(shared, steering, control));
    Ok(())
}

async fn run_network(
    relay_address: SocketAddr,
    policy_url: Option<String>,
    shared: Arc<Shared>,
    steering: watch::Sender<Option<Steering>>,
    steering_updates: watch::Receiver<Option<Steering>>,
) -> anyhow::Result<()> {
    if let Some(url) = policy_url {
        tokio::spawn(policy::drive_from_bridge(url, shared.clone(), steering));
    }
    relay::serve_browser(relay_address, shared, steering_updates).await
}

async fn print_status(shared: Arc<Shared>, interval: Duration) {
    let mut ticker = tokio::time::interval(interval);
    loop {
        ticker.tick().await;
        let links = shared.links().clone();
        let world = shared.world();
        let me = world.me().map_or_else(
            || "no snake".to_owned(),
            |me| format!("length {} ({} segments)", world.score_of(me), me.segment_count()),
        );
        let round_trip = links.policy_round_trip_ms.map_or_else(String::new, |ms| format!(" {ms:.0} ms"));
        println!(
            "browser {} | policy {}{} | {:?} | {} | {} snakes, {} food | rank {}/{} | decode errors {}",
            if links.browser_connected { "connected" } else { "waiting" },
            if links.policy_connected { "connected" } else { "off" },
            round_trip,
            world.phase,
            me,
            world.snakes.len(),
            world.foods.len(),
            world.standings.rank,
            world.standings.player_count,
            world.decode_error_count,
        );
    }
}
