mod browser;
mod direct;
mod policy;
mod protocol;
mod relay;
mod render;
mod shared;
mod world;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use clap::{ArgGroup, Parser};
use tokio::sync::watch;

use render::Control;
use shared::{Shared, Steering};

/// Rust client for slither.io. The browser keeps the connection to the game (run
/// `userscript/relay.user.js` there); this client decodes what the server sends, draws it, and
/// steers the snake by mouse or by the slither-gym policy bridge.
#[derive(Debug, Parser)]
#[command(version, group(ArgGroup::new("game_connection").args(["browser", "direct"])))]
struct Arguments {
    /// Print the live game servers and how much room each has, busiest first, and exit.
    #[arg(long, exclusive = true)]
    list_servers: bool,
    /// Run without a window, printing a status line every few seconds.
    #[arg(long)]
    headless: bool,
    /// Launch Chrome, point it at slither.io and inject the relay automatically, so no userscript
    /// has to be installed. Chrome holds the game connection; this client reads it over the relay.
    #[arg(long, conflicts_with = "direct")]
    browser: bool,
    /// Show Chrome's window with `--browser` (it runs headless by default).
    #[arg(long)]
    show_browser: bool,
    /// Chrome/Chromium/Edge binary for `--browser`; found automatically when omitted.
    #[arg(long)]
    chrome: Option<String>,
    /// Connect straight to slither.io's servers instead of waiting for the browser relay. No
    /// browser or userscript is needed; this client holds the game connection itself.
    #[arg(long)]
    direct: bool,
    /// Name over the snake in `--direct` or `--browser` mode (max 24 bytes; empty for none).
    #[arg(long, default_value = "")]
    nick: String,
    /// Snake colour in `--direct` mode, 0..=8; omitted picks one at random.
    #[arg(long)]
    color: Option<u8>,
    /// Join this game server `ip:port` every time, with `--browser` or `--direct`, instead of
    /// letting the game pick (see `--list-servers`).
    #[arg(long, requires = "game_connection")]
    server: Option<SocketAddr>,
    /// Where the browser userscript connects (ignored with `--direct`).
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
    if arguments.list_servers {
        return print_server_list();
    }
    let shared = Arc::new(Shared::default());
    let (steering, steering_updates) = watch::channel(None::<Steering>);
    let direct_join = arguments.direct.then(|| direct::Join {
        nick: arguments.nick.clone(),
        color: arguments.color.unwrap_or_else(random_color).min(8),
        server: arguments.server,
    });
    let browser = arguments.browser.then(|| browser::Options {
        chrome_path: arguments.chrome.clone(),
        headless: !arguments.show_browser,
        nick: arguments.nick.clone(),
        relay: arguments.relay,
        server: arguments.server,
    });
    let network = run_network(
        arguments.relay,
        arguments.policy.clone(),
        direct_join,
        browser,
        shared.clone(),
        steering.clone(),
        steering_updates,
    );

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
            browser::close_launched();
            std::process::exit(1);
        }
    })?;
    macroquad::Window::from_config(render::window_config(), async move {
        render::run(shared, steering, control).await;
        browser::close_launched();
    });
    Ok(())
}

/// Print slither's live servers, busiest first, so one can be picked for `--server`.
fn print_server_list() -> anyhow::Result<()> {
    let runtime = tokio::runtime::Runtime::new()?;
    let mut servers = runtime.block_on(direct::live_servers())?;
    servers.sort_by_key(|server| server.room);
    println!("{:<22} {:>5}", "server", "room");
    for server in &servers {
        let address = format!("{}:{}", server.ip, server.port);
        let note = if server.active { "" } else { "  (the game never picks this one itself)" };
        println!("{address:<22} {:>5}{note}", server.room);
    }
    println!("{} servers. Room is spare capacity from the server list (higher is emptier), not a live", servers.len());
    println!("player count. Join one with: --browser --server <ip:port>");
    Ok(())
}

/// On Ctrl-C (or the console window closing, on Windows), close the browsers `--browser` launched
/// before exiting; the exit itself would leave them running.
async fn close_browsers_on_interrupt() {
    wait_for_interrupt().await;
    browser::close_launched();
    std::process::exit(130);
}

async fn wait_for_interrupt() {
    let ctrl_c = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(windows)]
    {
        let console_closed = async {
            match tokio::signal::windows::ctrl_close() {
                Ok(mut closed) => {
                    closed.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            _ = ctrl_c => {}
            _ = console_closed => {}
        }
    }
    #[cfg(not(windows))]
    ctrl_c.await;
}

async fn run_network(
    relay_address: SocketAddr,
    policy_url: Option<String>,
    direct_join: Option<direct::Join>,
    browser: Option<browser::Options>,
    shared: Arc<Shared>,
    steering: watch::Sender<Option<Steering>>,
    steering_updates: watch::Receiver<Option<Steering>>,
) -> anyhow::Result<()> {
    if let Some(url) = policy_url {
        tokio::spawn(policy::drive_from_bridge(url, shared.clone(), steering));
    }
    if let Some(join) = direct_join {
        return direct::run(join, shared, steering_updates).await;
    }
    if let Some(options) = browser {
        tokio::spawn(close_browsers_on_interrupt());
        tokio::spawn(browser::run(options));
    }
    relay::serve_browser(relay_address, shared, steering_updates).await
}

/// A snake colour 0..=8, as the official client picks when the player has not chosen one.
fn random_color() -> u8 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos() as u64);
    (nanos % 9) as u8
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
