# slither-client

A Rust client for slither.io that decodes the game's binary protocol, keeps its own model of
the world, and either draws it in a window or runs headless. It steers by mouse or by the
slither-gym policy bridge (`uv run slither-bridge`).

The browser stays in the loop. It holds the connection to the game server and runs the official
client, including the checks the server sends it. `userscript/relay.user.js` only listens to that
connection: it forwards every server message, unchanged, to this client and applies the steering
this client sends back through the game's normal mouse and boost inputs. This client never talks
to the game servers itself.

```
game server ──ws──▶ browser (official client + relay.user.js) ──ws :10044──▶ slither-client
                          ▲                                                      │
                          └──────────── {"type":"steer", angle, boost} ◀─────────┤
                                                                                 │ (optional)
                                              slither-bridge (policy) ◀──ws :10043┘
```

## Running it

The quickest path needs no browser setup: pass `--browser` and the client launches Chrome itself
(see [Without the userscript](#without-the-userscript-browser)). The manual route below instead uses
a browser you drive yourself.

1. Install `userscript/relay.user.js` in Tampermonkey or Violentmonkey, and **disable
   `gym/client/script.js`**: both scripts steer.
2. Start the client:

   ```sh
   cargo run --release                       # window, steer with the mouse
   cargo run --release -- --policy ws://127.0.0.1:10043             # window, policy steers
   cargo run --release -- --headless --policy ws://127.0.0.1:10043  # no window, policy steers
   cargo run --release -- --headless          # no window, only watch (status lines)
   ```

   For the policy, start the bridge first: `uv run slither-bridge --checkpoint runs/<run>/checkpoints/latest.pt`.
3. Open slither.io and press Play. The relay forwards the game from the moment the page connects,
   and after a death it presses Play again (once you have played a first game).

On Windows, `scripts\` wraps these commands (any extra arguments are passed on):

| Script | Runs |
| --- | --- |
| `play.cmd [checkpoint] [bridge args]` | the bridge in its own console, then the window it steers |
| `bridge.cmd [checkpoint] [bridge args]` | the bridge alone (`uv run --no-sync slither-bridge`); without a checkpoint, the most recently modified run's `checkpoints\latest.pt` |
| `window-policy.cmd` | the window, policy steering |
| `window.cmd` | the window, mouse steering |
| `headless.cmd` | no window, policy steering |

For example `scripts\play.cmd ..\gym\runs\predator-5\checkpoints\latest.pt --device cpu`. The bridge
scripts look for `gym\` next to `client-rs\`; set `SLITHER_GYM` to point them at another checkout's
`gym` folder (a worktree has no `runs\`, which is not in git).

## Without the userscript (`--browser`)

`--browser` removes the manual steps above: the client launches a Chrome/Chromium/Edge it finds on
the machine, injects `userscript/relay.user.js` through the DevTools protocol (so there is nothing
to install), opens slither.io, and presses Play. The browser holds the real game connection exactly
as a hand-installed userscript would; it runs in a throwaway profile and is closed when the client
exits.

```sh
cargo run --release -- --headless --browser --policy ws://127.0.0.1:10043   # headless training
cargo run --release -- --browser                                            # window, mouse steers
```

Options: `--show-browser` gives Chrome a visible window (it is headless otherwise), `--chrome <path>`
picks the binary when it is not found automatically, and `--nick <name>` sets the name over the
snake. A Chrome, Chromium or Edge install is required. Exiting the client (`Ctrl-C`, `Esc` in the
window) closes the browser it launched.

### Choosing the server

By default the game picks a server itself. To pick one:

```sh
cargo run --release -- --list-servers                                  # the live list, busiest first
cargo run --release -- --browser --server 94.20.222.150:444 --nick clyde  # always join that server
```

`--server` points the game at that server before every Play, so respawns after a death go back to
the same server. `--list-servers` shows each server's *room*: the number the game weights its own
pick by, which behaves like spare capacity (higher is emptier) but is not a live player count. Each
machine appears on ports 443, 444 and 475; the game's own pick uses only the entries it marks active
(mostly port 444), but the others accept a forced join too.

### Joining another client's server

Each client prints its process id at startup (`client: pid 1234 ...`). Another client can join the
same server, and keep following it when it moves (a respawn without `--server` usually lands on a
new server):

```sh
cargo run --release -- --headless --browser --policy ws://127.0.0.1:10043                    # client A, prints its pid
cargo run --release -- --headless --browser --policy ws://127.0.0.1:10043 --join-on-pid 1234 # client B follows A
```

With `--browser` each client picks its own free relay port, so any number can run side by side and
share one bridge. Clients find each other through small files in the temp folder
(`slither-client/<pid>.server`), refreshed every 2 s; the follower notices a move within a second
or two and rejoins, about 6 s end to end, leaving its current game to do so. `--join-on-pid` works
with `--browser` and cannot be combined with `--server`.

The throwaway profile turns off two Chrome behaviours that would otherwise stop the game:

- **HTTPS upgrades.** slither serves its game only over plain HTTP (it needs insecure `ws://`
  sockets) and redirects HTTPS back to HTTP; Chrome keeps re-upgrading, and the loop ends in
  `ERR_BLOCKED_BY_CLIENT`. The client also opens `http://slither.com/io` directly, which is where
  slither.io sends browsers anyway.
- **Local Network Access.** The injected script on slither's public page connects to this client on
  localhost, which Chrome otherwise holds behind a permission prompt that nobody can answer headless.

## Window controls

The mouse steers (left button or space boosts), `P` hands the snake back to the
browser's own mouse and takes it again, the mouse wheel zooms, `Esc` quits.

Options: `--relay <addr>` changes where the relay listens. Without `--browser` it defaults to
`127.0.0.1:10044`, where a hand-installed userscript connects (change `RELAY_URL` in the userscript
to match); with `--browser` a free port is picked unless you give one. `--status-interval <seconds>`
sets how often headless mode prints a status line.

## How it fits together

| Module | Role |
| --- | --- |
| `protocol` | Splits bundled server messages and decodes each packet (protocol 14 and later). |
| `world` | Applies packets: snakes and their bodies, food, leaderboard; head extrapolation between steps; scores. |
| `relay` | WebSocket server for the userscript: binary game messages in, steering out. |
| `browser` | Launches a Chrome/Chromium/Edge, injects the relay script, and opens slither.io, so `--browser` needs no userscript install. |
| `direct` | `--direct`: connects straight to the game servers with no browser (see the module's own note on the official servers' handshake fingerprinting). |
| `policy` | Speaks `bridge.py`'s JSON protocol: `constants` once per join, `state` every `decision_ms`, `action` back. The payload matches what `gym/client/script.js` sent. |
| `render` | macroquad (OpenGL) drawing with plain shapes: grid, arena border, food, snakes, HUD, leaderboard, minimap. |

## Notes

- Only the server-to-client direction is decoded. Steering goes back through the page, so this
  client has no packet encoder.
- If the client connects while a game is already running, it waits for the next join: the
  server's constants arrive only when a game starts.
- The world model follows the server's body-point stream and body tightening, as the official
  client does, but leaves out the official client's purely visual smoothing.

```sh
cargo test     # decoder, world model, relay round trip, bridge payload
```
