//! Lets clients on one machine find each other's game server. Every client writes the server it is
//! on to a small file named after its process id, refreshed every couple of seconds;
//! `--join-on-pid` reads another client's file to join, and keep following, the same server.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use tokio::sync::watch;

use crate::shared::Shared;

const REFRESH: Duration = Duration::from_secs(2);
/// A file this old belongs to a client that has exited (or hung): its server is not trusted.
const STALE_AFTER: Duration = Duration::from_secs(10);
const FOLLOW_POLL: Duration = Duration::from_secs(1);
const WAITING_NOTICE_EVERY: u32 = 5;

fn directory() -> PathBuf {
    std::env::temp_dir().join("slither-client")
}

fn file_for(pid: u32) -> PathBuf {
    directory().join(format!("{pid}.server"))
}

/// Keep this client's file up to date with the server it is on, forever.
pub async fn publish(shared: Arc<Shared>) {
    let own_file = file_for(std::process::id());
    let mut reported_failure = false;
    loop {
        let server = shared.links().game_server;
        if let Some(server) = server {
            match write_server(&own_file, server) {
                Ok(()) => reported_failure = false,
                Err(error) if !reported_failure => {
                    eprintln!("presence: could not publish this client's server ({error}); --join-on-pid cannot follow it");
                    reported_failure = true;
                }
                Err(_) => {}
            }
        }
        tokio::time::sleep(REFRESH).await;
    }
}

/// Remove this client's file. Best effort on the way out: a file left behind goes stale anyway.
pub fn remove_own() {
    let _ = std::fs::remove_file(file_for(std::process::id()));
}

/// Wait until the client with `pid` reports a server, and return it.
pub async fn wait_for(pid: u32) -> SocketAddr {
    let mut polls = 0;
    loop {
        if let Some(server) = read_server(&file_for(pid), SystemTime::now()) {
            return server;
        }
        if polls % WAITING_NOTICE_EVERY == 0 {
            eprintln!("join-on-pid: waiting for client {pid} to join a server (is it running?)");
        }
        polls += 1;
        tokio::time::sleep(FOLLOW_POLL).await;
    }
}

/// Track the server of the client with `pid`, publishing each change through `server`, forever.
pub async fn follow(pid: u32, server: watch::Sender<Option<SocketAddr>>) {
    loop {
        if let Some(current) = read_server(&file_for(pid), SystemTime::now()) {
            server.send_if_modified(|followed| {
                if *followed == Some(current) {
                    return false;
                }
                eprintln!("join-on-pid: client {pid} is on {current}");
                *followed = Some(current);
                true
            });
        }
        tokio::time::sleep(FOLLOW_POLL).await;
    }
}

/// Write via a temporary file and a rename, so a reader never sees half a line.
fn write_server(path: &Path, server: SocketAddr) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let partial = path.with_extension("partial");
    std::fs::write(&partial, format!("{server}\n"))?;
    std::fs::rename(&partial, path)
}

/// The server in `path`, unless the file is missing, unreadable or older than `STALE_AFTER`.
fn read_server(path: &Path, now: SystemTime) -> Option<SocketAddr> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    if now.duration_since(modified).unwrap_or_default() > STALE_AFTER {
        return None;
    }
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_file(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join("slither-client-tests").join(format!("{}-{name}.server", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[test]
    fn a_written_server_reads_back() {
        let path = scratch_file("round-trip");
        let server: SocketAddr = "94.20.222.150:444".parse().unwrap();
        write_server(&path, server).unwrap();
        assert_eq!(read_server(&path, SystemTime::now()), Some(server));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_stale_file_is_ignored() {
        let path = scratch_file("stale");
        write_server(&path, "94.20.222.150:444".parse().unwrap()).unwrap();
        let later = SystemTime::now() + STALE_AFTER + Duration::from_secs(1);
        assert_eq!(read_server(&path, later), None);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_missing_file_has_no_server() {
        assert_eq!(read_server(&scratch_file("missing"), SystemTime::now()), None);
    }

    #[test]
    fn each_client_has_its_own_file() {
        assert_ne!(file_for(1234), file_for(5678));
        assert!(file_for(1234).ends_with("1234.server"));
    }
}
