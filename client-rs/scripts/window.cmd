@echo off
rem Open the slither-client window and steer with the mouse (left button or space boosts).
rem Any arguments go to the client, e.g.  window.cmd --relay 127.0.0.1:10044
cargo run --release --manifest-path "%~dp0..\Cargo.toml" -- %*
