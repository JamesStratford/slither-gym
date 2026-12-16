<#
.SYNOPSIS
    Host the policy and play a team of slither-clients on one server.

.DESCRIPTION
    Asks how many team members to spawn, starts the policy bridge in team mode (CPU by default),
    then starts that many slither-clients: the first picks a server and the rest join it with
    --join-on-pid. Each runs in its own window. Press Enter in this window to stop them all.

.EXAMPLE
    team.cmd                                   newest run's latest.pt on the CPU
    team.cmd -Gpu                              decide on the GPU (compiles for about a minute first)
    team.cmd -Checkpoint ..\gym\runs\predator-14\checkpoints\update_013500.pt -Nick wolf
#>
param(
    [switch]$Gpu,
    [string]$Checkpoint,
    [string]$Nick = "team",
    [int]$Port = 10043,
    [switch]$ShowBrowser
)

$ErrorActionPreference = "Stop"
$ClientRoot = Split-Path -Parent $PSScriptRoot
$Gym = if ($env:SLITHER_GYM) { $env:SLITHER_GYM } else { Join-Path (Split-Path -Parent $ClientRoot) "gym" }
$Client = Join-Path $ClientRoot "target\release\slither-client.exe"
$MaxTeamSize = 8
$BridgeStartTimeoutSeconds = 240  # compiling on the GPU takes about a minute
$FirstJoinSeconds = 15            # time for the first client to reach a server before the rest follow it
$BetweenClientsSeconds = 3

function Read-TeamSize {
    Add-Type -AssemblyName Microsoft.VisualBasic
    while ($true) {
        $answer = [Microsoft.VisualBasic.Interaction]::InputBox(
            "How many team members should spawn? (1-$MaxTeamSize)", "Slither team", "3")
        if ([string]::IsNullOrWhiteSpace($answer)) { return $null }  # cancelled
        $size = 0
        if ([int]::TryParse($answer, [ref]$size) -and $size -ge 1 -and $size -le $MaxTeamSize) { return $size }
        [Microsoft.VisualBasic.Interaction]::MsgBox("Enter a whole number from 1 to $MaxTeamSize.", "Exclamation", "Slither team") | Out-Null
    }
}

function Find-NewestCheckpoint {
    Get-ChildItem (Join-Path $Gym "runs") -Directory -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        ForEach-Object { Join-Path $_.FullName "checkpoints\latest.pt" } |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
}

function Test-PortListening([int]$PortNumber) {
    [bool](Get-NetTCPConnection -LocalPort $PortNumber -State Listen -ErrorAction SilentlyContinue)
}

function Wait-ForBridge([System.Diagnostics.Process]$Bridge) {
    $deadline = (Get-Date).AddSeconds($BridgeStartTimeoutSeconds)
    while (-not (Test-PortListening $Port)) {
        if ($Bridge.HasExited) { throw "The bridge exited before it started listening; see its window." }
        if ((Get-Date) -gt $deadline) { throw "The bridge didn't start listening within $BridgeStartTimeoutSeconds s." }
        Start-Sleep -Seconds 1
    }
}

function Start-Client([string[]]$ExtraArguments) {
    $arguments = @("--browser", "--nick", $Nick, "--policy", "ws://127.0.0.1:$Port") + $ExtraArguments
    if ($ShowBrowser) { $arguments += "--show-browser" }
    Start-Process -FilePath $Client -ArgumentList $arguments -WorkingDirectory $ClientRoot -PassThru
}

function Stop-Tree([System.Diagnostics.Process]$Process) {
    if ($Process -and -not $Process.HasExited) { taskkill /PID $Process.Id /T /F 2>$null | Out-Null }
}

# --- choose what to run -------------------------------------------------------------------
$teamSize = Read-TeamSize
if (-not $teamSize) { Write-Host "Cancelled."; exit 0 }

if (-not $Checkpoint) { $Checkpoint = Find-NewestCheckpoint }
if (-not $Checkpoint -or -not (Test-Path $Checkpoint)) {
    throw "No checkpoint found. Pass one with -Checkpoint path\to\latest.pt"
}
$Checkpoint = (Resolve-Path $Checkpoint).Path

if (Test-PortListening $Port) {
    throw "Port $Port is already in use, probably by a bridge that's still running. Close it first."
}

Write-Host "Building slither-client..."
cargo build --release --quiet --manifest-path (Join-Path $ClientRoot "Cargo.toml")
if ($LASTEXITCODE -ne 0) { throw "cargo build failed." }

# --- start the bridge and the team --------------------------------------------------------
$device = if ($Gpu) { "cuda" } else { "cpu" }
Write-Host "Starting the bridge on the $($device.ToUpper()) with $Checkpoint"
$bridgeArguments = @("run", "--no-sync", "slither-bridge", "--checkpoint", "`"$Checkpoint`"", "--team", "--device", $device, "--port", $Port)
$bridge = Start-Process -FilePath "uv" -ArgumentList $bridgeArguments -WorkingDirectory $Gym -PassThru
$clients = @()
try {
    Wait-ForBridge $bridge
    Write-Host "Bridge listening on ws://127.0.0.1:$Port"

    $leader = Start-Client @()
    $clients += $leader
    Write-Host "Team member 1 (pid $($leader.Id)) is finding a server..."
    if ($teamSize -gt 1) { Start-Sleep -Seconds $FirstJoinSeconds }
    for ($member = 2; $member -le $teamSize; $member++) {
        $follower = Start-Client @("--join-on-pid", $leader.Id)
        $clients += $follower
        Write-Host "Team member $member (pid $($follower.Id)) is joining member 1's server"
        Start-Sleep -Seconds $BetweenClientsSeconds
    }

    Write-Host ""
    Write-Host "$teamSize team member(s) running. The bridge window prints which snakes it teams every 10 s."
    Read-Host "Press Enter to stop the team and the bridge"
}
finally {
    $clients | ForEach-Object { Stop-Tree $_ }
    Stop-Tree $bridge
    Write-Host "Stopped."
}
