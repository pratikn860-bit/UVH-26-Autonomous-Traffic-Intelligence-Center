<#
.SYNOPSIS
    Starts the UVH-26 Autonomous Traffic Intelligence Center dashboard cleanly.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

# 1. Locate and verify configured Python interpreter
if (-not $PythonExe) {
    $DefaultVenvPy = Join-Path $env:LOCALAPPDATA "UVH26\venv314\Scripts\python.exe"
    if (Test-Path $DefaultVenvPy) {
        $PythonExe = $DefaultVenvPy
    } else {
        $PythonExe = "python"
    }
}

$pyCmd = Get-Command $PythonExe -ErrorAction SilentlyContinue
if (-not $pyCmd -and -not (Test-Path $PythonExe)) {
    Write-Error "Python interpreter '$PythonExe' not found. Install venv314 or pass -PythonExe <path>."
    exit 1
}

Write-Host "Using Python: $PythonExe"
& $PythonExe --version
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to execute Python interpreter '$PythonExe'."
    exit 1
}

# 2. Verify dependency availability
& $PythonExe -m pip check
if ($LASTEXITCODE -ne 0) {
    Write-Error "Dependency check failed. Run '$PythonExe -m pip install -r requirements-lock.txt'."
    exit 1
}

# 3. Verify required external video & ONNX model assets + SHA-256 manifest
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

& $PythonExe scripts/verify_assets.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "External asset verification failed (scripts/verify_assets.py). See ASSET_SETUP.md."
    exit 1
}

# 4. Check port availability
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

# 5. Configure required runtime environment flags
$env:UVH26_IMMEDIATE_EMERGENCY_PUBLICATION = "true"
$env:UVH26_EMERGENCY_CANDIDATE_BURST = "true"
if (-not $env:UVH_TRAFFIC_CADENCE) {
    $env:UVH_TRAFFIC_CADENCE = "4"
}
if (-not $env:UVH_APP_MODE) {
    $env:UVH_APP_MODE = "PROTOTYPE"
}

Write-Host "============================================================"
Write-Host "UVH-26 Dashboard URL: http://${BindHost}:${Port}"
Write-Host "1. Open http://${BindHost}:${Port} in your browser."
Write-Host "2. Click 'START ANALYSIS' to launch all 4 roads."
Write-Host "3. Click 'STOP ANALYSIS' to stop processing, or press Ctrl+C to shut down."
Write-Host "============================================================"
& $PythonExe -m uvicorn dashboard.server:app --host $BindHost --port $Port
