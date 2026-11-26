<#
.SYNOPSIS
    Starts the UVH-26 Autonomous Traffic Intelligence Center dashboard cleanly.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [string]$PythonExe = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

# 1. Verify Python interpreter
$pyCmd = Get-Command $PythonExe -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    Write-Error "Python interpreter '$PythonExe' not found. Activate your virtual environment or pass -PythonExe."
    exit 1
}

# 2. Verify required external video & ONNX model assets
$required = @(
    "uploads/road1.mp4",
    "uploads/road2.mp4",
    "uploads/road3.mp4",
    "uploads/road4.mp4",
    "weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.onnx",
    "weights/emergency/best.onnx"
)
foreach ($rel in $required) {
    if (-not (Test-Path (Join-Path $RepoRoot $rel))) {
        Write-Error "Missing required asset: $rel. See ASSET_SETUP.md and run '$PythonExe scripts/verify_assets.py'."
        exit 1
    }
}

# 3. Check port availability
$portInUse = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient
    $iar = $tcp.BeginConnect($BindHost, $Port, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(200)) {
        $tcp.EndConnect($iar)
        $portInUse = $true
    }
    $tcp.Close()
} catch {
    $portInUse = $false
}
if ($portInUse) {
    Write-Error "Port $Port on $BindHost is already in use. Stop the existing server or pass -Port <other>."
    exit 1
}

# 4. Configure required runtime environment flags
$env:UVH26_IMMEDIATE_EMERGENCY_PUBLICATION = "true"
$env:UVH26_EMERGENCY_CANDIDATE_BURST = "true"
if (-not $env:UVH_APP_MODE) {
    $env:UVH_APP_MODE = "PROTOTYPE"
}

Write-Host "Starting UVH-26 Dashboard on http://${BindHost}:${Port} (click START ANALYSIS in browser)..."
& $PythonExe -m uvicorn dashboard.server:app --host $BindHost --port $Port
