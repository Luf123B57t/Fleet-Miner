[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$OutputRoot,

    [Parameter(Mandatory)]
    [string]$OpenClipCheckpoint,

    [string]$PythonExe = "python",

    [string]$DotnetExe,

    [string]$PythonPortableDirectory,

    [switch]$ProtectedBytecode
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Grant-ReleaseRuntimeWriteAccess {
    param([Parameter(Mandatory)][string]$RuntimePath)

    $currentUserSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    & icacls.exe $RuntimePath /inheritance:d | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to preserve inherited runtime permissions: $RuntimePath"
    }
    & icacls.exe $RuntimePath /remove:g "*S-1-5-11" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to remove inherited broad runtime write access: $RuntimePath"
    }
    & icacls.exe $RuntimePath /grant "*${currentUserSid}:(OI)(CI)M" /T /C | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to grant current-user Modify access to release runtime: $RuntimePath"
    }
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$outputRootPath = [System.IO.Path]::GetFullPath($OutputRoot)
$checkpointPath = [System.IO.Path]::GetFullPath($OpenClipCheckpoint)
if (-not (Test-Path -LiteralPath $checkpointPath -PathType Leaf)) {
    throw "OpenCLIP checkpoint was not found: $OpenClipCheckpoint"
}
$canonicalOpenClipCheckpointName = "ViT-B-32-openclip-state-dict.pth"
if ((Split-Path -Leaf $checkpointPath) -ne $canonicalOpenClipCheckpointName) {
    throw "OpenCLIP checkpoint must be the canonical $canonicalOpenClipCheckpointName asset."
}

New-Item -ItemType Directory -Force -Path $outputRootPath | Out-Null
$cacheRoot = Join-Path $outputRootPath ".build-cache"
New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
$releaseRoot = Join-Path $outputRootPath "FleetMiner_Release"
if ((Split-Path -Leaf $releaseRoot) -ne "FleetMiner_Release") {
    throw "Refusing to remove an unexpected release staging path: $releaseRoot"
}
if (Test-Path -LiteralPath $releaseRoot) {
    $releasePrefix = $releaseRoot.TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
    if ($checkpointPath.StartsWith($releasePrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        $recoveredCheckpoint = Join-Path $cacheRoot "source-openclip-checkpoint.pth"
        Copy-Item -LiteralPath $checkpointPath -Destination $recoveredCheckpoint -Force
        $checkpointPath = $recoveredCheckpoint
    }
    Remove-Item -LiteralPath $releaseRoot -Recurse -Force
}

$env:TEMP = Join-Path $cacheRoot "tmp"
$env:TMP = $env:TEMP
$env:NPM_CONFIG_CACHE = Join-Path $cacheRoot "npm"
$env:PIP_CACHE_DIR = Join-Path $cacheRoot "pip"
$env:NUGET_PACKAGES = Join-Path $cacheRoot "nuget"
$env:DOTNET_CLI_HOME = Join-Path $cacheRoot "dotnet-home"
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:NPM_CONFIG_CACHE, $env:PIP_CACHE_DIR, $env:NUGET_PACKAGES, $env:DOTNET_CLI_HOME | Out-Null

$systemCore = Join-Path $releaseRoot "System_Core"
$runtimeRoot = Join-Path $systemCore "runtime"
$releaseCalibrationRoot = Join-Path $runtimeRoot "calibration"
$releaseModelRiskCalibrationDirectory = Join-Path $releaseCalibrationRoot "model-risk"
$releaseSelectionNormalizerDirectory = Join-Path $releaseCalibrationRoot "selection-normalizers"
New-Item -ItemType Directory -Force -Path @(
    (Join-Path $systemCore "frontend_dist"),
    (Join-Path $systemCore "src"),
    (Join-Path $runtimeRoot "db"),
    (Join-Path $runtimeRoot "data"),
    (Join-Path $runtimeRoot "artifacts"),
    (Join-Path $runtimeRoot "cache\hf"),
    (Join-Path $runtimeRoot "cache\torch"),
    (Join-Path $runtimeRoot "models\openclip"),
    (Join-Path $runtimeRoot "logs"),
    $releaseModelRiskCalibrationDirectory,
    $releaseSelectionNormalizerDirectory
) | Out-Null

# The build may be elevated while customer acceptance is not.  Runtime state
# is intentionally the sole application-mutable subtree.
Grant-ReleaseRuntimeWriteAccess -RuntimePath $runtimeRoot

Push-Location (Join-Path $repoRoot "frontend")
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed with exit code $LASTEXITCODE" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}

$frontendDist = Join-Path $repoRoot "frontend\dist"
if (-not (Test-Path -LiteralPath (Join-Path $frontendDist "index.html") -PathType Leaf)) {
    throw "Frontend build did not create frontend/dist/index.html"
}
Copy-Item -Path (Join-Path $frontendDist "*") -Destination (Join-Path $systemCore "frontend_dist") -Recurse -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "src\fleet_miner") -Destination (Join-Path $systemCore "src") -Recurse -Force
Get-ChildItem -LiteralPath (Join-Path $systemCore "src\fleet_miner") -Directory -Recurse -Force -Filter "__pycache__" | Remove-Item -Recurse -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "packaging\LAUNCH_APP.bat") -Destination $systemCore -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "packaging\Start-FleetMinerBackend.ps1") -Destination $systemCore -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "packaging\Stop-FleetMinerBackend.ps1") -Destination $systemCore -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "packaging\Start-FleetMinerEdge.ps1") -Destination $systemCore -Force
Copy-Item -LiteralPath (Join-Path $repoRoot "packaging\Wait-ForFleetMinerReady.ps1") -Destination $systemCore -Force

$checkpointName = Split-Path -Leaf $checkpointPath
$bundledCheckpoint = Join-Path $runtimeRoot "models\openclip\$checkpointName"
Copy-Item -LiteralPath $checkpointPath -Destination $bundledCheckpoint -Force
$relativeCheckpoint = "./runtime/models/openclip/$checkpointName"
$productionEnv = @"
CVAT_URL=
CVAT_TOKEN=
LABEL_STUDIO_URL=
LABEL_STUDIO_TOKEN=
DATA_DIR=./runtime/data
ARTIFACT_DIR=./runtime/artifacts
DATABASE_URL=sqlite:///./runtime/db/fleet_miner.db
CALIBRATION_DIR=./runtime/calibration
DEVICE=auto
HF_HOME=./runtime/cache/hf
TORCH_HOME=./runtime/cache/torch
EMBEDDING_BATCH_SIZE=32
EMBEDDING_CHECKPOINT_REF=$relativeCheckpoint
"@
$utf8NoBom = New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false
[System.IO.File]::WriteAllText((Join-Path $systemCore ".env"), $productionEnv, $utf8NoBom)

$validationCode = @'
import os
from pathlib import Path
from fleet_miner.inference.embedding import (
    OpenCLIPCheckpointFormat,
    classify_openclip_checkpoint,
    openclip_checkpoint_identity,
    openclip_encoder_config_hash,
)

root = Path.cwd()
checkpoint = root / "runtime" / "models" / "openclip" / os.environ["FLEET_CHECKPOINT_NAME"]
checkpoint_format = classify_openclip_checkpoint(checkpoint)
if checkpoint_format is not OpenCLIPCheckpointFormat.SUPPORTED_STATE_DICT:
    raise SystemExit(f"unsupported canonical OpenCLIP checkpoint format: {checkpoint_format.value}")
checkpoint_identity = openclip_checkpoint_identity(checkpoint)
actual = openclip_encoder_config_hash(
    encoder_name="OpenCLIP-ViT-B-32",
    encoder_version="v1",
    checkpoint_identity=checkpoint_identity,
    pretrained_tag="local-checkpoint",
)
print(f"CHECKPOINT_IDENTITY={checkpoint_identity}")
print(f"ENCODER_CONFIG_HASH={actual}")
print(f"CHECKPOINT_FORMAT={checkpoint_format.value}")
'@
$env:PYTHONPATH = Join-Path $systemCore "src"
$env:FLEET_CHECKPOINT_NAME = $checkpointName
$validationScript = Join-Path $env:TEMP ("fleet-miner-openclip-validation-" + [Guid]::NewGuid().ToString("N") + ".py")
[System.IO.File]::WriteAllText($validationScript, $validationCode, [System.Text.UTF8Encoding]::new($false))
Push-Location $systemCore
try {
    $validationOutput = @(& $PythonExe $validationScript)
    if ($LASTEXITCODE -ne 0) { throw "OpenCLIP calibration identity validation failed." }
    $checkpointIdentity = ([string]($validationOutput | Where-Object { $_ -like "CHECKPOINT_IDENTITY=*" } | Select-Object -Last 1)).Replace("CHECKPOINT_IDENTITY=", "").Trim()
    $actual = ([string]($validationOutput | Where-Object { $_ -like "ENCODER_CONFIG_HASH=*" } | Select-Object -Last 1)).Replace("ENCODER_CONFIG_HASH=", "").Trim()
    $checkpointFormat = ([string]($validationOutput | Where-Object { $_ -like "CHECKPOINT_FORMAT=*" } | Select-Object -Last 1)).Replace("CHECKPOINT_FORMAT=", "").Trim()
    if (-not $checkpointIdentity) { throw "OpenCLIP calibration identity validation did not return a checkpoint identity." }
    if (-not $actual) { throw "OpenCLIP calibration identity validation did not return a config hash." }
    if ($checkpointFormat -ne "SUPPORTED_STATE_DICT") { throw "OpenCLIP checkpoint must be a canonical state-dict asset." }
}
finally {
    Pop-Location
    Remove-Item -LiteralPath $validationScript -Force -ErrorAction SilentlyContinue
    Remove-Item Env:FLEET_CHECKPOINT_NAME -ErrorAction SilentlyContinue
}

if ($ProtectedBytecode) {
    Push-Location $systemCore
    try {
        & $PythonExe -m compileall -b -q src\fleet_miner
        if ($LASTEXITCODE -ne 0) { throw "Bytecode compilation failed." }
        Get-ChildItem -LiteralPath (Join-Path $systemCore "src\fleet_miner") -File -Recurse -Filter "*.py" | Remove-Item -Force
        & $PythonExe -c "import fleet_miner.api.main"
        if ($LASTEXITCODE -ne 0) { throw "Bytecode-only release cannot import Fleet Miner." }
    }
    finally { Pop-Location }
}

if ($PythonPortableDirectory) {
    $portablePath = [System.IO.Path]::GetFullPath($PythonPortableDirectory)
    if (-not (Test-Path -LiteralPath (Join-Path $portablePath "python.exe") -PathType Leaf)) {
        throw "Python portable directory must contain python.exe: $PythonPortableDirectory"
    }
    Copy-Item -LiteralPath $portablePath -Destination (Join-Path $systemCore "python_portable") -Recurse -Force
}
else {
    New-Item -ItemType Directory -Force -Path (Join-Path $systemCore "python_portable") | Out-Null
    Write-Warning "Python portable was not bundled. This release is staging-only and will not launch until a portable runtime is supplied."
}

$resolvedDotnet = $null
if ($DotnetExe) {
    $resolvedDotnet = [System.IO.Path]::GetFullPath($DotnetExe)
    if (-not (Test-Path -LiteralPath $resolvedDotnet -PathType Leaf)) {
        throw "Dotnet executable was not found: $DotnetExe"
    }
}
else {
    $dotnetCommand = Get-Command dotnet -CommandType Application -ErrorAction SilentlyContinue
    if ($dotnetCommand) { $resolvedDotnet = $dotnetCommand.Source }
}
if (-not $resolvedDotnet) {
    throw "Build-time .NET SDK was not found. Install it outside this script or pass -DotnetExe <path-to-dotnet.exe>."
}
& $resolvedDotnet publish (Join-Path $repoRoot "packaging\FleetMinerLauncher.csproj") -c Release -o (Join-Path $cacheRoot "launcher")
if ($LASTEXITCODE -ne 0) { throw "Launcher build failed with exit code $LASTEXITCODE" }
$launcher = Join-Path $cacheRoot "launcher\Fleet Miner.exe"
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) { throw "Launcher build did not create Fleet Miner.exe" }
Copy-Item -LiteralPath $launcher -Destination (Join-Path $releaseRoot "Fleet Miner.exe") -Force

$checks = @(
    @{ Name = "Fleet Miner.exe"; Path = (Join-Path $releaseRoot "Fleet Miner.exe"); Type = "Leaf" },
    @{ Name = "System_Core/LAUNCH_APP.bat"; Path = (Join-Path $systemCore "LAUNCH_APP.bat"); Type = "Leaf" },
    @{ Name = "System_Core/Start-FleetMinerBackend.ps1"; Path = (Join-Path $systemCore "Start-FleetMinerBackend.ps1"); Type = "Leaf" },
    @{ Name = "System_Core/Stop-FleetMinerBackend.ps1"; Path = (Join-Path $systemCore "Stop-FleetMinerBackend.ps1"); Type = "Leaf" },
    @{ Name = "System_Core/Start-FleetMinerEdge.ps1"; Path = (Join-Path $systemCore "Start-FleetMinerEdge.ps1"); Type = "Leaf" },
    @{ Name = "System_Core/.env"; Path = (Join-Path $systemCore ".env"); Type = "Leaf" },
    @{ Name = "frontend_dist/index.html"; Path = (Join-Path $systemCore "frontend_dist\index.html"); Type = "Leaf" },
    @{ Name = "src/fleet_miner"; Path = (Join-Path $systemCore "src\fleet_miner"); Type = "Container" },
    @{ Name = "runtime/calibration"; Path = (Join-Path $runtimeRoot "calibration"); Type = "Container" },
    @{ Name = "runtime/calibration/model-risk"; Path = $releaseModelRiskCalibrationDirectory; Type = "Container" },
    @{ Name = "runtime/calibration/selection-normalizers"; Path = $releaseSelectionNormalizerDirectory; Type = "Container" },
    @{ Name = "System_Core/Wait-ForFleetMinerReady.ps1"; Path = (Join-Path $systemCore "Wait-ForFleetMinerReady.ps1"); Type = "Leaf" },
    @{ Name = "OpenCLIP checkpoint exists"; Path = $bundledCheckpoint; Type = "Leaf" }
)
foreach ($check in $checks) {
    if (-not (Test-Path -LiteralPath $check.Path -PathType $check.Type)) { throw "Release verification failed: $($check.Name)" }
    Write-Host "[PASS] $($check.Name)"
}
$envText = Get-Content -LiteralPath (Join-Path $systemCore ".env") -Raw
if ($envText -match '(?m)^(CVAT_URL|CVAT_TOKEN|LABEL_STUDIO_URL|LABEL_STUDIO_TOKEN)=[^\r\n]+$') { throw "Release verification failed: integration secret bundled" }
Write-Host "[PASS] no CVAT/LABEL_STUDIO secret bundled"
Write-Host "[PASS] canonical checkpoint identity can be calculated"
Write-Host "[PASS] canonical encoder config hash can be calculated"
Write-Host "[PASS] canonical OpenCLIP state-dict format verified"
Write-Host "[PASS] OpenCLIP production encoder identity resolved: $actual"
foreach ($calibrationDirectory in @($releaseModelRiskCalibrationDirectory, $releaseSelectionNormalizerDirectory)) {
    if (Get-ChildItem -LiteralPath $calibrationDirectory -File -Recurse) {
        throw "Release verification failed: calibration cache starts non-empty: $calibrationDirectory"
    }
}
Write-Host "[PASS] model-risk and selection-normalizer calibration caches start clean"
if (Get-ChildItem -LiteralPath $releaseCalibrationRoot -File -Recurse -Filter "*.legacy-backup") {
    throw "Release verification failed: legacy calibration backup bundled"
}
Write-Host "[PASS] no legacy calibration backup bundled"
if ($PythonPortableDirectory) {
    Write-Host "[PASS] python_portable included"
}
else {
    Write-Warning "[STAGED] python_portable not included; portable runtime bundling is a later gate."
}
Write-Host "Release created at: $releaseRoot"
