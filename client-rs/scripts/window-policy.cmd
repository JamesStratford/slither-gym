@echo off
rem Open the slither-client window with the policy bridge steering (start bridge.cmd too, or use play.cmd).
rem Any arguments go to the client.
cargo run --release --manifest-path "%~dp0..\Cargo.toml" -- --policy ws://127.0.0.1:10043 %*
