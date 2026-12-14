@echo off
rem Start the slither-gym policy bridge on ws://127.0.0.1:10043.
rem   bridge.cmd                          the most recently modified run's checkpoints\latest.pt
rem   bridge.cmd path\to\checkpoint.pt    that checkpoint
rem Any further arguments go to slither-bridge, e.g.  bridge.cmd --device cpu --deterministic
rem Set SLITHER_GYM to use another checkout's gym folder (runs\ is not in git, so a worktree has none).
setlocal EnableDelayedExpansion
set "GYM=%~dp0..\..\gym"
if defined SLITHER_GYM set "GYM=%SLITHER_GYM%"
set "CHECKPOINT="
set "FIRST=%~1"
if defined FIRST if not "!FIRST:~0,2!"=="--" (
    set "CHECKPOINT=%~f1"
    shift
)
if not defined CHECKPOINT call :find_newest_checkpoint
if not defined CHECKPOINT (
    echo No checkpoint found under "%GYM%\runs". Pass one: bridge.cmd path\to\latest.pt
    exit /b 1
)
if not exist "!CHECKPOINT!" (
    echo Checkpoint not found: !CHECKPOINT!
    exit /b 1
)

set "BRIDGE_ARGUMENTS="
:collect_arguments
if "%~1"=="" goto run_bridge
set "BRIDGE_ARGUMENTS=!BRIDGE_ARGUMENTS! %1"
shift
goto collect_arguments

:run_bridge
echo Checkpoint: !CHECKPOINT!
pushd "%GYM%" || exit /b 1
uv run --no-sync slither-bridge --checkpoint "!CHECKPOINT!" !BRIDGE_ARGUMENTS!
set "EXIT_CODE=!ERRORLEVEL!"
popd
exit /b !EXIT_CODE!

:find_newest_checkpoint
for /f "delims=" %%R in ('dir /b /ad /o-d "%GYM%\runs" 2^>nul') do (
    if exist "%GYM%\runs\%%R\checkpoints\latest.pt" (
        set "CHECKPOINT=%GYM%\runs\%%R\checkpoints\latest.pt"
        goto :eof
    )
)
goto :eof
