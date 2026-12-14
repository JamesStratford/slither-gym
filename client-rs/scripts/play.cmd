@echo off
rem Start the policy bridge in its own console, then the window it steers.
rem Arguments go to bridge.cmd, e.g.  play.cmd   or   play.cmd ..\..\gym\runs\predator-5\checkpoints\latest.pt --device cpu
start "slither-bridge" cmd /k ""%~dp0bridge.cmd" %*"
call "%~dp0window-policy.cmd"
