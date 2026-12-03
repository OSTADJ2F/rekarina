# Frame replays of the game with Nsight Graphics: capture one gameplay frame once, then time or trace that frame as
# often as needed without starting the game.
#
#   tools\nsight_replay.ps1 capture -Game <game folder>     # boot the latest save, capture present 5000, quit
#   tools\nsight_replay.ps1 capture -Game <folder> -Env REKARINA_X=1 -Tag x   # the same with a runtime knob (an A/B)
#   tools\nsight_replay.ps1 bench [-Capture <file>]         # replay a capture N times, timing per loop
#   tools\nsight_replay.ps1 trace [-Capture <file>]         # GPU Trace of one replay pass, shader profiler on
#   tools\nsight_replay.ps1 trace -Metrics throughput       # the multi-pass throughput metrics instead
# bench and trace take the newest capture under -Out when -Capture is not given.
#
# Everything goes under -Out (default build\nsight\replays of this checkout): <stamp>\*.ngfx-capture, bench-<stamp>\,
# trace-<stamp>\ (the .ngfx-gputrace and its exported tables in BASE\).
#
# What a replay can and cannot test: it plays back the Vulkan calls the capture recorded, so our barriers, copies,
# uploads and the translated SPIR-V are baked in. Clocks, driver settings and shader swaps (Nsight's shader editor) show
# up in a replay; a change to the runtime or the translator needs a new capture (`capture`, about a minute, no input).
#
# Capture settings: DLSS, frame generation and Reflex off. Nsight cannot record VK_NV_low_latency2 version 3, which
# Streamline and our Reflex enable, and the game dies under the capture layer; DLSS's NGX calls do not replay either.
# Streamline is kept out by the game's own crash-guard marker (logs\framegen-stopped-dlss.txt, runtime/report.c
# fg_guard_load), written for the run and removed after it. --hvvm-cpu-hash keeps our host-visible VRAM buffers in VRAM
# (Nsight's default moves them to system memory, which made the replay's copies 10 times slower than the game's).
# REKARINA_REALTIME=0: under the capture layer a frame takes far longer than in play, and with the real-time step the
# captured frame carried two to five times the draws of a frame in play; with the fixed step it carries about as many.
param(
    [Parameter(Position = 0, Mandatory = $true)][ValidateSet("capture", "bench", "trace")][string]$Mode,
    [string]$Game = "",                 # capture: the game folder (Rekarina.exe, rekarina.ini, profile\ with a save)
    [string]$Exe = "Rekarina.exe",      # capture: the exe in that folder (a test build beside it)
    [int]$Frame = 5000,                 # capture: present to capture (the save has loaded by ~2150)
    [string]$Capture = "",              # bench / trace: the capture file; default the newest under -Out
    [int]$Loops = 200,                  # bench: replay loops
    [ValidateSet("triage", "throughput")][string]$Metrics = "triage",
    [string]$Arch = "Ada",              # trace: the GPU's metric architecture (Ada: RTX 40, Blackwell GB20x: RTX 50)
    [string[]]$Env = @(),               # capture: more NAME=value settings for the run (an A/B of a runtime knob)
    [string]$Tag = "",                  # appended to the output folder's name
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$ng = (Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Graphics *\host\windows-desktop-nomad-x64" |
       Sort-Object FullName | Select-Object -Last 1).FullName
if (-not $ng) { throw "Nsight Graphics is not installed" }
if (-not $Out) { $Out = Join-Path (Split-Path $PSScriptRoot) "build\nsight\replays" }
New-Item -ItemType Directory -Force $Out | Out-Null
$stamp = (Get-Date -Format "yyyyMMdd-HHmmss") + $(if ($Tag) { "-$Tag" } else { "" })

function Get-NewestCapture {
    if ($Capture) { return (Resolve-Path $Capture).Path }
    $c = Get-ChildItem $Out -Recurse -Filter *.ngfx-capture | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $c) { throw "no capture under ${Out}: run capture first" }
    return $c.FullName
}

if ($Mode -eq "capture") {
    if (-not $Game) { throw "capture needs -Game <game folder>" }
    $dir = Join-Path $Out $stamp
    $prof = Join-Path $dir "profile"
    New-Item -ItemType Directory -Force $prof | Out-Null
    Copy-Item -Recurse "$Game\profile\*" $prof          # the run never writes the player's saves
    $marker = Join-Path $Game "logs\framegen-stopped-dlss.txt"
    $exeVersion = (Get-Item (Join-Path $Game $Exe)).VersionInfo.ProductVersion
    $logVersion = Select-String -Path (Join-Path $Game "logs\rekarina.log") -Pattern "version: \S+ (\S+)," -ErrorAction SilentlyContinue |
                  Select-Object -First 1
    $version = if ($logVersion) { $logVersion.Matches[0].Groups[1].Value } else { $exeVersion }
    $hadMarker = Test-Path $marker
    if (-not $hadMarker) { Set-Content -NoNewline -Path $marker -Value "$version dlss`n" }
    try {
        & "$ng\ngfx-capture.exe" -e (Join-Path $Game $Exe) --wd $Game "--args=--load-save latest --seconds 400" `
            --env "REKARINA_PROFILE_DIR=$prof" "REKARINA_VK_PRESENT=immediate" "REKARINA_FPS_LIMIT=240" `
                  "REKARINA_REFLEX=-" "REKARINA_FRAMEGEN=off" "REKARINA_REALTIME=0" "REKARINA_DLAA=0" "REKARINA_TAA=off" `
                  "REKARINA_UPDATE_CHECK=0" "REKARINA_FULLSCREEN=0" @Env `
            --capture-frame $Frame -n 1 --no-hud --terminate-after-capture --output-dir $dir --hvvm-cpu-hash --no-uncached-memory-demotion `
            --no-block-on-first-incompatibility --no-block-on-interfering-application --ignore-incompatible `
            --vulkan-hide-unsupported-extensions --disable-hang-detection 2>&1 |
            Where-Object { "$_" -notmatch '^\s*\[host\]' } | Tee-Object (Join-Path $dir "capture.log") | Select-Object -Last 8
    } finally {
        if (-not $hadMarker -and (Test-Path $marker)) { Remove-Item $marker }
    }
    Get-ChildItem $dir -Filter *.ngfx-capture | Select-Object FullName, Length
}
elseif ($Mode -eq "bench") {
    $cap = Get-NewestCapture
    $dir = Join-Path $Out "bench-$stamp"
    New-Item -ItemType Directory -Force $dir | Out-Null
    & "$ng\ngfx-replay.exe" $cap -n $Loops --no-present-blit --vsync-off --no-block-on-incompatibility `
        --perf-report-dir $dir 2>&1 | Tee-Object (Join-Path $dir "replay.log") | Select-Object -Last 15
    Get-ChildItem $dir
}
else {
    $cap = Get-NewestCapture
    $dir = Join-Path $Out "trace-$stamp"
    New-Item -ItemType Directory -Force $dir | Out-Null
    # The per-architecture JSON file's "real-time-shader-profiler" key is ignored (Nsight 2026.4.1): flags instead.
    $metricArgs = if ($Metrics -eq "throughput") {
        @("--architecture", $Arch, "--metric-set-name", "Throughput Metrics", "--multi-pass-metrics")
    } else {
        @("--architecture", $Arch, "--metric-set-name", "Top-Level Triage", "--real-time-shader-profiler")
    }
    & "$ng\ngfx.exe" --activity "GPU Trace Profiler" --replay $cap --args "--no-block-on-incompatibility" `
        --replay-warmup-passes 3 --start-on-replay-begin --stop-on-replay-end --max-duration-ms 5000 `
        @metricArgs --auto-export --output-dir $dir --no-timeout 2>&1 |
        Tee-Object (Join-Path $dir "ngfx.log") | Select-Object -Last 5
    Get-Content (Join-Path $dir "BASE\FRAME.xls") -ErrorAction SilentlyContinue
}
