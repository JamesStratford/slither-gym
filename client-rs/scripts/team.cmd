@echo off
rem Host the policy and play a team of slither-clients on one server: asks how many to spawn.
rem   team.cmd                     newest run's checkpoints\latest.pt, deciding on the CPU
rem   team.cmd -Gpu                decide on the GPU
rem   team.cmd -Checkpoint path\to\checkpoint.pt -Nick wolf -ShowBrowser
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0team.ps1" %*
