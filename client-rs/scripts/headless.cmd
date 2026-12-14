@echo off
rem Run slither-client without a window, the policy bridge steering; prints a status line every few seconds.
rem Any arguments go to the client, e.g.  headless.cmd --status-interval 10
cargo run --release --manifest-path "%~dp0..\Cargo.toml" -- --headless --policy ws://127.0.0.1:10043 %*
