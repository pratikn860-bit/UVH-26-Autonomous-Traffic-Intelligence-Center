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

if ($Port -lt 1 -or $Port -gt 65535) {
    Write-Error "Invalid -Port '$Port'. Port must be between 1 and 65535."
    exit 1
}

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
    Write-Error "Python interpreter '$PythonExe' not found. Create virtual environment or pass -PythonExe <path>."
    exit 1
}

Write-Host "Using Python: $PythonExe"
& $PythonExe --version
if ($LASTEXITCODE -ne 0) {
    Write-Error "Failed to execute Python interpreter '$PythonExe'."
    exit 1
}

# 2. Verify dependency availability and core runtime imports
& $PythonExe -m pip check
if ($LASTEXITCODE -ne 0) {
    Write-Error "Dependency check failed. Run '$PythonExe -m pip install -r requirements-lock.txt'."
    exit 1
}
& $PythonExe -c "import fastapi, uvicorn, sse_starlette, multipart, cv2, onnxruntime, numpy, yaml, shapely, psutil"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Required runtime Python imports failed. Install dependencies with '$PythonExe -m pip install -r requirements-lock.txt'."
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

# 3b. Ensure writable runtime directories (data, uploads/custom)
foreach ($relDir in @("data", "uploads/custom")) {
    $targetDir = Join-Path $RepoRoot $relDir
    if (-not (Test-Path $targetDir)) {
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
    }
    $probeFile = Join-Path $targetDir ".uvh_write_probe.tmp"
    try {
        [System.IO.File]::WriteAllText($probeFile, "ok")
        Remove-Item -Path $probeFile -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Error "Directory '$targetDir' is not writable. Check filesystem permissions."
        exit 1
    }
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

# 5. Validate authentication configuration (reject test-only bypass and fail closed)
if (-not [string]::IsNullOrEmpty($env:UVH_DISABLE_AUTH)) {
    Write-Host ""
    Write-Host "ERROR: UVH_DISABLE_AUTH is strictly forbidden outside automated pytest runs." -ForegroundColor Red
    Write-Host "Remove UVH_DISABLE_AUTH before starting the dashboard server."
    Write-Host ""
    exit 1
}
$missingAuth = @()
if ([string]::IsNullOrWhiteSpace($env:UVH_ADMIN_USER)) { $missingAuth += "UVH_ADMIN_USER" }
if ([string]::IsNullOrEmpty($env:UVH_ADMIN_PASSWORD)) { $missingAuth += "UVH_ADMIN_PASSWORD" }
if ([string]::IsNullOrWhiteSpace($env:UVH_SESSION_SECRET)) { $missingAuth += "UVH_SESSION_SECRET" }
if ($missingAuth.Count -gt 0) {
    Write-Host ""
    Write-Host "ERROR: Missing required authentication environment variable(s): $($missingAuth -join ', ')" -ForegroundColor Red
    Write-Host "Set them before launching (never use default credentials):"
    Write-Host '  $env:UVH_ADMIN_USER = "<your-admin-username>"'
    Write-Host '  $env:UVH_ADMIN_PASSWORD = "<your-strong-password>"'
    Write-Host '  $env:UVH_SESSION_SECRET = [Convert]::ToBase64String([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32))'
    Write-Host ""
    exit 1
}
if ($env:UVH_ADMIN_USER.Trim() -eq "change_me" -or $env:UVH_ADMIN_PASSWORD -eq "change_me" -or $env:UVH_SESSION_SECRET.Trim() -eq "replace_with_generated_random_secret") {
    Write-Host ""
    Write-Host "ERROR: Placeholder values from .env.example ('change_me' / 'replace_with_generated_random_secret') are rejected." -ForegroundColor Red
    Write-Host "Replace them with unique administrator credentials and a generated high-entropy UVH_SESSION_SECRET."
    Write-Host ""
    exit 1
}
if ($env:UVH_SESSION_SECRET.Trim().Length -lt 16) {
    Write-Host ""
    Write-Host "ERROR: UVH_SESSION_SECRET is too short (minimum 16 characters required)." -ForegroundColor Red
    Write-Host 'Generate one via: [Convert]::ToBase64String([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(32))'
    Write-Host ""
    exit 1
}

# 6. Configure and validate runtime environment flags
$env:UVH26_IMMEDIATE_EMERGENCY_PUBLICATION = "true"
$env:UVH26_EMERGENCY_CANDIDATE_BURST = "true"
if (-not $env:UVH_TRAFFIC_CADENCE) {
    $env:UVH_TRAFFIC_CADENCE = "4"
}
$cadenceInt = 0
if (-not [int]::TryParse($env:UVH_TRAFFIC_CADENCE, [ref]$cadenceInt) -or $cadenceInt -lt 1) {
    Write-Error "Invalid UVH_TRAFFIC_CADENCE='$($env:UVH_TRAFFIC_CADENCE)'. Must be a positive integer >= 1."
    exit 1
}
if (-not $env:UVH_APP_MODE) {
    $env:UVH_APP_MODE = "PROTOTYPE"
}
if ($BindHost -notin @("127.0.0.1", "localhost", "::1")) {
    Write-Warning "Binding to non-loopback address '$BindHost'. Terminate HTTPS at a reverse proxy before exposing on a network (see docs/DEPLOYMENT.md)."
}

Write-Host "============================================================"
Write-Host "UVH-26 Dashboard URL: http://${BindHost}:${Port}"
Write-Host "1. Open http://${BindHost}:${Port} in your browser and sign in with Admin Login."
Write-Host "2. Click 'START ANALYSIS' to launch all 4 roads."
Write-Host "3. Click 'STOP ANALYSIS' to stop processing, or press Ctrl+C for graceful server shutdown."
Write-Host "============================================================"
& $PythonExe -m uvicorn dashboard.server:app --host $BindHost --port $Port --workers 1
