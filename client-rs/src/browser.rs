//! Launches a Chrome/Chromium the machine already has, points it at slither.io, and injects the
//! relay script through the DevTools protocol, so the page bridges the game to this client the way
//! the userscript does but with nothing to install. Chrome runs slither's official client and holds
//! the real connection, so the game's checks are a real browser's; this client only consumes the
//! forwarded game and sends steering back, exactly as in `relay.rs`.
//!
//! The injected script is `userscript/relay.user.js` verbatim (its userscript header is inert as
//! plain JavaScript, and `unsafeWindow` falls back to `window` when injected into the page's own
//! world), so the relay logic has a single source whether it is installed by hand or injected here.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{anyhow, bail, Context as _};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

/// Where the injected userscript expects the relay, so a custom `--relay` is rewritten to match.
const DEFAULT_RELAY_IN_SCRIPT: &str = "ws://127.0.0.1:10044";
const SLITHER_URL: &str = "http://slither.io/";
const DEBUGGER_POLL: Duration = Duration::from_millis(200);
const DEBUGGER_ATTEMPTS: u32 = 50;
const RESTART_DELAY: Duration = Duration::from_secs(3);

#[derive(Debug, Clone)]
pub struct Options {
    /// Chrome/Chromium/Edge binary; discovered from the usual locations when absent.
    pub chrome_path: Option<String>,
    /// Run Chrome without a window. A visible window is only useful for watching or debugging.
    pub headless: bool,
    /// Name to play under; left blank for none.
    pub nick: String,
    /// The relay this client serves, which the injected script connects back to.
    pub relay: SocketAddr,
}

/// Keep a Chrome attached and playing, relaunching it if it exits or the DevTools link drops.
pub async fn run(options: Options) -> anyhow::Result<()> {
    loop {
        if let Err(error) = launch_and_inject(&options).await {
            eprintln!("browser: {error:#}");
        }
        tokio::time::sleep(RESTART_DELAY).await;
    }
}

async fn launch_and_inject(options: &Options) -> anyhow::Result<()> {
    let binary = resolve_chrome(options.chrome_path.as_deref())?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_millis());
    let data_dir = std::env::temp_dir().join(format!("slither-chrome-{}-{stamp}", std::process::id()));
    prepare_profile(&data_dir)?;
    let mut child = spawn_chrome(&binary, &data_dir, options)?;
    eprintln!("browser: launched {}", binary.display());

    let result = drive(options, &data_dir, &mut child).await;
    let _ = child.start_kill();
    result
}

/// Connect to the freshly launched Chrome, inject the relay, open slither, and stay attached.
async fn drive(options: &Options, data_dir: &PathBuf, child: &mut Child) -> anyhow::Result<()> {
    let debugger = debugger_url(data_dir).await?;
    let (mut devtools, _) = connect_async(&debugger).await.context("connecting to the DevTools endpoint")?;

    let target = call(&mut devtools, 1, "Target.createTarget", json!({ "url": "about:blank" }), None).await?;
    let target_id = target["targetId"].as_str().context("Chrome returned no target id")?.to_owned();
    let attached =
        call(&mut devtools, 2, "Target.attachToTarget", json!({ "targetId": target_id, "flatten": true }), None).await?;
    let session = attached["sessionId"].as_str().context("Chrome returned no session id")?.to_owned();
    let session = Some(session.as_str());

    call(&mut devtools, 3, "Page.enable", json!({}), session).await?;
    let script = relay_script(options.relay);
    call(&mut devtools, 4, "Page.addScriptToEvaluateOnNewDocument", json!({ "source": script }), session).await?;
    let navigated = call(&mut devtools, 5, "Page.navigate", json!({ "url": SLITHER_URL }), session).await?;
    if let Some(error) = navigated["errorText"].as_str() {
        bail!("Chrome could not open slither.io ({error})");
    }
    eprintln!("browser: opened slither.io and injected the relay ({})", if options.headless { "headless" } else { "windowed" });

    // The relay script only auto-plays after a first game; start that first game from here.
    press_play(&mut devtools, session, &options.nick).await?;

    // Stay attached: let Chrome run until it exits or the DevTools connection drops.
    loop {
        tokio::select! {
            status = child.wait() => bail!("Chrome exited ({status:?})"),
            message = devtools.next() => match message {
                None => bail!("the DevTools connection closed"),
                Some(Err(error)) => return Err(error.into()),
                Some(Ok(_)) => {} // events and command replies we do not need
            },
        }
    }
}

/// Wait for slither's menu to be ready, set the name, and click Play once. After this first game
/// the injected relay script presses Play itself on each death.
async fn press_play(devtools: &mut DevTools, session: Option<&str>, nick: &str) -> anyhow::Result<()> {
    let name = nick.replace('\\', "\\\\").replace('"', "\\\"");
    let expression = format!(
        r#"(function(){{
            if (typeof redraw !== 'function' || !window.play_btn || !play_btn.elem) return false;
            nick.value = "{name}";
            play_btn.elem.onclick();
            return want_play === true;
        }})()"#
    );
    for attempt in 6..46 {
        let evaluated = call(
            devtools,
            attempt,
            "Runtime.evaluate",
            json!({ "expression": expression, "returnByValue": true }),
            session,
        )
        .await?;
        if evaluated["result"]["value"].as_bool() == Some(true) {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    bail!("slither's menu never became ready to press Play")
}

/// The relay userscript, with its relay URL rewritten when `--relay` is not the default.
fn relay_script(relay: SocketAddr) -> String {
    const SCRIPT: &str = include_str!("../userscript/relay.user.js");
    SCRIPT.replace(DEFAULT_RELAY_IN_SCRIPT, &format!("ws://{relay}"))
}

/// Seed the throwaway profile with Safe Browsing turned off. Chrome's Safe Browsing blocklists the
/// ad-heavy slither.io domain (`ERR_BLOCKED_BY_CLIENT`), and the setting lives in a profile
/// preference, not a command-line flag, so it has to be written before Chrome starts.
fn prepare_profile(data_dir: &PathBuf) -> anyhow::Result<()> {
    let default = data_dir.join("Default");
    std::fs::create_dir_all(&default).with_context(|| format!("creating the Chrome profile at {}", default.display()))?;
    let preferences = r#"{"safebrowsing":{"enabled":false,"enhanced":false}}"#;
    std::fs::write(default.join("Preferences"), preferences).context("writing the Chrome profile preferences")?;
    Ok(())
}

fn spawn_chrome(binary: &PathBuf, data_dir: &PathBuf, options: &Options) -> anyhow::Result<Child> {
    let mut command = Command::new(binary);
    command
        // An ephemeral port, so concurrent clients never collide; Chrome writes the chosen one to
        // DevToolsActivePort in the profile.
        .arg("--remote-debugging-port=0")
        .arg(format!("--user-data-dir={}", data_dir.display()))
        // Chrome only opens the DevTools socket to callers it is told to trust.
        .arg("--remote-allow-origins=*")
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        // Keep the game's animation loop running when the window is hidden or in the background,
        // so the page keeps forwarding game state and applying steering.
        .arg("--disable-background-timer-throttling")
        .arg("--disable-backgrounding-occluded-windows")
        .arg("--disable-renderer-backgrounding")
        .arg("--mute-audio")
        // slither.io is ad-heavy; Chrome's "abusive ads" subresource filter blocks the page
        // (ERR_BLOCKED_BY_CLIENT). Its blocklist ruleset arrives through the component updater and
        // background networking, so stopping those keeps the filter from ever loading. Safe Browsing
        // (off in the profile preferences too) and tracking prevention are also turned off, for this
        // throwaway profile used only to play the game.
        .arg("--disable-component-update")
        .arg("--disable-background-networking")
        .arg("--disable-features=msEdgeTrackingPrevention,TrackingProtection,msSmartScreenProtection,SubresourceFilter,SafeBrowsingSubresourceFilter,AdTagging,SafeBrowsingEnhancedProtection,SafeBrowsingBetterTelemetryAcrossReports")
        .arg("--safebrowsing-disable-download-protection")
        .arg("--disable-client-side-phishing-detection")
        .arg("--disable-popup-blocking")
        .arg("about:blank")
        .kill_on_drop(true)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if options.headless {
        command.arg("--headless=new");
    }
    command.spawn().with_context(|| format!("launching {}", binary.display()))
}

/// Wait for Chrome to write its chosen DevTools port and browser path to `DevToolsActivePort` in
/// the profile, and build the browser WebSocket URL from them. (Reading the file sidesteps the
/// DevTools HTTP endpoint, which only speaks HTTP/1.1 and would otherwise need its own client.)
async fn debugger_url(data_dir: &PathBuf) -> anyhow::Result<String> {
    let active_port = data_dir.join("DevToolsActivePort");
    for _ in 0..DEBUGGER_ATTEMPTS {
        if let Ok(contents) = std::fs::read_to_string(&active_port) {
            let mut lines = contents.lines();
            if let (Some(port), Some(path)) = (lines.next(), lines.next()) {
                return Ok(format!("ws://127.0.0.1:{}{}", port.trim(), path.trim()));
            }
        }
        tokio::time::sleep(DEBUGGER_POLL).await;
    }
    bail!("Chrome did not report a DevTools endpoint")
}

type DevTools = tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<TcpStream>>;

/// Send one DevTools command and wait for its reply, ignoring the events that arrive meanwhile.
async fn call(devtools: &mut DevTools, id: u64, method: &str, params: Value, session: Option<&str>) -> anyhow::Result<Value> {
    let mut command = json!({ "id": id, "method": method, "params": params });
    if let Some(session) = session {
        command["sessionId"] = json!(session);
    }
    devtools.send(Message::text(command.to_string())).await?;
    loop {
        let Some(message) = devtools.next().await else { bail!("DevTools closed before replying to {method}") };
        let Message::Text(text) = message? else { continue };
        let value: Value = serde_json::from_str(&text)?;
        if value["id"].as_u64() == Some(id) {
            if !value["error"].is_null() {
                bail!("DevTools {method} failed: {}", value["error"]);
            }
            return Ok(value["result"].clone());
        }
    }
}

/// Find a Chrome/Chromium/Edge binary: the override first, then the usual install locations.
fn resolve_chrome(override_path: Option<&str>) -> anyhow::Result<PathBuf> {
    if let Some(path) = override_path {
        let path = PathBuf::from(path);
        if path.exists() {
            return Ok(path);
        }
        bail!("no Chrome at {} (from --chrome)", path.display());
    }
    candidate_paths()
        .into_iter()
        .find(|path| path.exists())
        .ok_or_else(|| anyhow!("could not find Chrome, Chromium or Edge; pass --chrome <path to the binary>"))
}

#[cfg(target_os = "windows")]
fn candidate_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let program_files = std::env::var("PROGRAMFILES").ok();
    let program_files_x86 = std::env::var("PROGRAMFILES(X86)").ok();
    let local_app_data = std::env::var("LOCALAPPDATA").ok();
    for base in [program_files.as_deref(), program_files_x86.as_deref(), local_app_data.as_deref()].into_iter().flatten() {
        paths.push(PathBuf::from(base).join(r"Google\Chrome\Application\chrome.exe"));
        paths.push(PathBuf::from(base).join(r"Chromium\Application\chrome.exe"));
    }
    for base in [program_files_x86.as_deref(), program_files.as_deref()].into_iter().flatten() {
        paths.push(PathBuf::from(base).join(r"Microsoft\Edge\Application\msedge.exe"));
    }
    paths
}

#[cfg(not(target_os = "windows"))]
fn candidate_paths() -> Vec<PathBuf> {
    ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"]
        .iter()
        .flat_map(|name| {
            [
                PathBuf::from("/usr/bin").join(name),
                PathBuf::from("/usr/local/bin").join(name),
                PathBuf::from("/snap/bin").join(name),
                PathBuf::from("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn injected_script_is_the_userscript_with_the_relay_rewritten() {
        let script = relay_script("127.0.0.1:20055".parse().unwrap());
        assert!(script.contains("ws://127.0.0.1:20055"));
        assert!(!script.contains(DEFAULT_RELAY_IN_SCRIPT));
        assert!(script.contains("slither-relay")); // the userscript body came through
    }

    #[test]
    fn default_relay_leaves_the_userscript_unchanged() {
        let script = relay_script("127.0.0.1:10044".parse().unwrap());
        assert!(script.contains(DEFAULT_RELAY_IN_SCRIPT));
    }
}
