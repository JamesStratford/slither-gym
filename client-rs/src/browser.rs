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
use std::process::Stdio;
use std::sync::Mutex;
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
/// The userscript's "let the game pick" server setting, replaced when `--server` is given.
const NO_FORCED_SERVER_IN_SCRIPT: &str = "const FORCED_SERVER = null;";
/// The game's own page, opened directly rather than through slither.io. slither.io answers HTTPS by
/// redirecting back to plain HTTP (the game needs insecure `ws://` sockets), and Chrome keeps
/// re-upgrading it to HTTPS because slither.io's DNS advertises HTTPS; after a few rounds it gives up
/// with `ERR_BLOCKED_BY_CLIENT`. slither.io ends that loop by sending browsers here anyway.
const SLITHER_URL: &str = "http://slither.com/io";
/// Chrome features that rewrite `http://` navigations to `https://`. slither only serves its game
/// over HTTP, so they are turned off for the throwaway profile. Chrome ignores names a given build
/// does not know, so the list covers several releases' names for the same behaviour.
const HTTPS_UPGRADE_FEATURES: &str = "HttpsUpgrades,HttpsFirstBalancedMode,HttpsFirstBalancedModeAutoEnable,\
HttpsFirstModeV2ForTypicallySecureUsers,HttpsFirstModeIncognito,HttpsFirstModeForAdvancedProtectionUsers,\
HttpsFirstModeV2,HttpsFirstModeDefault,UseDnsHttpsSvcb";
/// Chrome features that make a public page ask permission before it connects to the local machine.
/// The injected relay script, running on slither's public page, connects to this client on
/// localhost, and a headless browser has nobody to grant the prompt, so the check is turned off.
const LOCAL_NETWORK_ACCESS_FEATURES: &str = "LocalNetworkAccessChecks,LocalNetworkAccessChecksWebSockets,\
LocalNetworkAccessChecksWebRTC,PrivateNetworkAccessRestrictions,PrivateNetworkAccessForWorkers";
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
    /// The game server to join every time; `None` lets the game pick.
    pub server: Option<SocketAddr>,
}

/// Process ids of the browsers this client has launched and not yet closed.
static LAUNCHED: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Close every browser this client launched. Call it before the process exits: exiting skips the
/// drop that would otherwise kill them, and they would keep running headless in the background.
pub fn close_launched() {
    let launched = std::mem::take(&mut *LAUNCHED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
    for pid in launched {
        kill_process_tree(pid);
    }
}

/// Keep a Chrome attached and playing, relaunching it if it exits or the DevTools link drops.
pub async fn run(options: Options) -> anyhow::Result<()> {
    if let Err(error) = take_browsers_down_with_this_process() {
        eprintln!("browser: {error:#}; a browser may outlive this client if it is killed");
    }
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
    let mut child = spawn_chrome(&binary, &data_dir, options)?;
    let pid = child.id().context("the launched browser has no process id")?;
    LAUNCHED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(pid);
    eprintln!("browser: launched {}", binary.display());

    let result = drive(options, &data_dir, &mut child).await;
    LAUNCHED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).retain(|&launched| launched != pid);
    kill_process_tree(pid);
    result
}

/// Make Windows kill every browser this client launches as soon as the client ends, however it ends.
/// `close_launched` only runs on a tidy exit; closing the window, `taskkill /F` or a crash skip it.
/// So this process joins a job that kills its members when its last handle closes, and every Chrome
/// started afterwards (with its renderers) inherits the job. The handle is deliberately never closed:
/// the process exiting closes it.
#[cfg(target_os = "windows")]
fn take_browsers_down_with_this_process() -> anyhow::Result<()> {
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    // SAFETY: plain Win32 calls on a job handle this function owns and a zeroed, correctly sized
    // limit structure; the current-process pseudo handle needs no closing.
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            bail!("could not create a job object: {}", std::io::Error::last_os_error());
        }
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let limits_set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if limits_set == 0 {
            bail!("could not set the job to kill on close: {}", std::io::Error::last_os_error());
        }
        if AssignProcessToJobObject(job, GetCurrentProcess()) == 0 {
            bail!("could not join the job object: {}", std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Elsewhere `kill_on_drop` and `close_launched` are the only cleanup.
#[cfg(not(target_os = "windows"))]
fn take_browsers_down_with_this_process() -> anyhow::Result<()> {
    Ok(())
}

/// Kill a browser and the renderer processes it started. A browser that has already exited is fine,
/// so the outcome is not checked.
#[cfg(target_os = "windows")]
fn kill_process_tree(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(not(target_os = "windows"))]
fn kill_process_tree(pid: u32) {
    let _ = std::process::Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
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
    let script = relay_script(options.relay, options.server);
    call(&mut devtools, 4, "Page.addScriptToEvaluateOnNewDocument", json!({ "source": script }), session).await?;
    let navigated = call(&mut devtools, 5, "Page.navigate", json!({ "url": SLITHER_URL }), session).await?;
    if let Some(error) = navigated["errorText"].as_str() {
        bail!("Chrome could not open {SLITHER_URL} ({error})");
    }
    let server = options.server.map_or_else(|| "the game's choice of server".to_owned(), |server| format!("server {server}"));
    eprintln!(
        "browser: opened {SLITHER_URL} and injected the relay ({}), joining {server}",
        if options.headless { "headless" } else { "windowed" }
    );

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

/// Wait for slither's menu and the injected relay to be ready, set the name, and press Play once
/// through the relay (so `--server` applies to the first game too). After this first game the
/// relay script presses Play itself on each death.
async fn press_play(devtools: &mut DevTools, session: Option<&str>, nick: &str) -> anyhow::Result<()> {
    let name = nick.replace('\\', "\\\\").replace('"', "\\\"");
    let expression = format!(
        r#"(function(){{
            if (typeof redraw !== 'function' || !window.play_btn || !play_btn.elem) return false;
            if (typeof window.slitherRelayPressPlay !== 'function') return false;
            nick.value = "{name}";
            slitherRelayPressPlay();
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

/// The relay userscript, with its relay URL rewritten when `--relay` is not the default and the
/// server to join filled in from `--server`.
fn relay_script(relay: SocketAddr, server: Option<SocketAddr>) -> String {
    const SCRIPT: &str = include_str!("../userscript/relay.user.js");
    let script = SCRIPT.replace(DEFAULT_RELAY_IN_SCRIPT, &format!("ws://{relay}"));
    let Some(server) = server else { return script };
    // The game builds its socket URL as "ws://" + ip + ":" + port, so an IPv6 address needs brackets.
    let ip = match server {
        SocketAddr::V4(v4) => v4.ip().to_string(),
        SocketAddr::V6(v6) => format!("[{}]", v6.ip()),
    };
    script.replace(NO_FORCED_SERVER_IN_SCRIPT, &format!("const FORCED_SERVER = {{ ip: '{ip}', port: {} }};", server.port()))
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
        .arg(format!("--disable-features={HTTPS_UPGRADE_FEATURES},{LOCAL_NETWORK_ACCESS_FEATURES}"))
        // A throwaway profile needs no updates; without background traffic Chrome also cannot pull a
        // field-trial config that switches features (such as the HTTPS upgrades) back on.
        .arg("--disable-component-update")
        .arg("--disable-background-networking")
        .arg("about:blank")
        .kill_on_drop(true)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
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
        let script = relay_script("127.0.0.1:20055".parse().unwrap(), None);
        assert!(script.contains("ws://127.0.0.1:20055"));
        assert!(!script.contains(DEFAULT_RELAY_IN_SCRIPT));
        assert!(script.contains("slither-relay")); // the userscript body came through
    }

    #[test]
    fn default_relay_and_no_server_leave_the_userscript_unchanged() {
        let script = relay_script("127.0.0.1:10044".parse().unwrap(), None);
        assert_eq!(script, include_str!("../userscript/relay.user.js"));
    }

    #[test]
    fn the_userscript_has_exactly_one_server_setting_to_fill_in() {
        assert_eq!(include_str!("../userscript/relay.user.js").matches(NO_FORCED_SERVER_IN_SCRIPT).count(), 1);
    }

    #[test]
    fn server_is_written_into_the_script() {
        let script = relay_script("127.0.0.1:10044".parse().unwrap(), Some("15.204.212.200:444".parse().unwrap()));
        assert!(script.contains("const FORCED_SERVER = { ip: '15.204.212.200', port: 444 };"));
        assert!(!script.contains(NO_FORCED_SERVER_IN_SCRIPT));
    }

    #[test]
    fn ipv6_server_is_bracketed_for_the_game_socket_url() {
        let script = relay_script("127.0.0.1:10044".parse().unwrap(), Some("[2001:db8::1]:444".parse().unwrap()));
        assert!(script.contains("const FORCED_SERVER = { ip: '[2001:db8::1]', port: 444 };"));
    }
}
