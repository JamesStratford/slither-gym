mod browser;
mod direct;
mod policy;
mod presence;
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
    /// With `--browser`, join the same game server as the running client with this process id
    /// (each client prints its pid at startup), and keep following it when it moves.
    #[arg(long, value_name = "PID", requires = "browser", conflicts_with_all = ["server", "direct"])]
    join_on_pid: Option<u32>,
    /// Where the relay listens for the browser (ignored with `--direct`). Defaults to 127.0.0.1:10044,
    /// where a hand-installed userscript connects; with `--browser` a free port is picked instead,
    /// since the launched browser is told where, so several clients can run side by side.
    #[arg(long)]
    relay: Option<SocketAddr>,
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
    let own_pid = std::process::id();
    if arguments.join_on_pid == Some(own_pid) {
        anyhow::bail!("--join-on-pid {own_pid} is this client's own process id");
    }
    eprintln!("client: pid {own_pid} (another client can join this one's server with --join-on-pid {own_pid})");

    let shared = Arc::new(Shared::default());
    let (steering, _) = watch::channel(None::<Steering>);
    let relay = arguments.relay.unwrap_or(if arguments.browser { ANY_FREE_RELAY_PORT } else { USERSCRIPT_RELAY });
    let connection = Connection {
        relay,
        policy: arguments.policy.clone(),
        direct: arguments.direct.then(|| direct::Join {
            nick: arguments.nick.clone(),
            color: arguments.color.unwrap_or_else(random_color).min(8),
            server: arguments.server,
        }),
        browser: arguments.browser.then(|| browser::Options {
            chrome_path: arguments.chrome.clone(),
            headless: !arguments.show_browser,
            nick: arguments.nick.clone(),
            relay, // replaced by the address actually bound, once the relay is listening
            server: arguments.server,
        }),
        join_on_pid: arguments.join_on_pid,
    };
    let network = run_network(connection, shared.clone(), steering.clone());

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
            shut_down();
            std::process::exit(1);
        }
    })?;
    macroquad::Window::from_config(render::window_config(), async move {
        render::run(shared, steering, control).await;
        shut_down();
    });
    Ok(())
}

/// Tidy up before the process exits: close the browsers `--browser` launched (the exit itself would
/// leave them running) and withdraw this client's server from `--join-on-pid`.
fn shut_down() {
    browser::close_launched();
    presence::remove_own();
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

/// On Ctrl-C (or the console window closing, on Windows), tidy up and exit.
async fn shut_down_on_interrupt() {
    wait_for_interrupt().await;
    shut_down();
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

/// Where a hand-installed `userscript/relay.user.js` connects.
const USERSCRIPT_RELAY: SocketAddr = SocketAddr::new(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), 10044);
/// Any free local port; a browser launched by `--browser` is told the one picked.
const ANY_FREE_RELAY_PORT: SocketAddr = SocketAddr::new(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), 0);

/// How this client reaches the game: through the relay (fed by a browser it launches or one driven
/// by hand), or directly; who steers; and whose server to follow.
struct Connection {
    relay: SocketAddr,
    policy: Option<String>,
    direct: Option<direct::Join>,
    browser: Option<browser::Options>,
    join_on_pid: Option<u32>,
}

async fn run_network(connection: Connection, shared: Arc<Shared>, steering: watch::Sender<Option<Steering>>) -> anyhow::Result<()> {
    tokio::spawn(shut_down_on_interrupt());
    tokio::spawn(presence::publish(shared.clone()));
    let steering_updates = steering.subscribe();
    if let Some(url) = connection.policy {
        tokio::spawn(policy::drive_from_bridge(url, shared.clone(), steering));
    }
    if let Some(join) = connection.direct {
        return direct::run(join, shared, steering_updates).await;
    }
    let listener = relay::listen(connection.relay).await?;
    let (server_to_follow, server) = watch::channel(None);
    if let Some(mut options) = connection.browser {
        options.relay = listener.local_addr()?;
        if let Some(pid) = connection.join_on_pid {
            let initial = presence::wait_for(pid).await;
            eprintln!("join-on-pid: joining client {pid}'s server {initial}");
            options.server = Some(initial);
            server_to_follow.send_replace(Some(initial));
            tokio::spawn(presence::follow(pid, server_to_follow));
        }
        tokio::spawn(browser::run(options));
    }
    relay::serve_browser(listener, shared, relay::ToBrowser { steering: steering_updates, server }).await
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
        let server = links.game_server.map_or_else(|| "none yet".to_owned(), |server| server.to_string());
        println!(
            "browser {} | server {} | policy {}{} | {:?} | {} | {} snakes, {} food | rank {}/{} | decode errors {}",
            if links.browser_connected { "connected" } else { "waiting" },
            server,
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
